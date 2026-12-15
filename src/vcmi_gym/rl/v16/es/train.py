"""Fine-tune a pretrained v16 GNN policy head with paired Evolution Strategies."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
from itertools import count
from math import isfinite
from pathlib import Path
from queue import SimpleQueue
from random import Random
from threading import Event
from time import perf_counter, sleep
from typing import Literal, Protocol, TypedDict, cast

import torch
from torch import Tensor, nn

from ..gaz.evaluate import MatchOptions, run_arena
from ..gaz.inference import GNNInference, InferenceProfile
from ..gaz.model import load_config, load_model, load_model_state
from ..gaz.run_io import flatten_metrics, log_progress, open_wandb, utc_timestamp
from ..gaz.tree import SearchConfig
from .distributed import PairQueue, json_bytes, serve

# Native seeds are signed integers. Reserve the upper half for held-out battles.
EVAL_SEED_OFFSET = 1 << 30


class TrainerState(TypedDict):
    """Authoritative generation boundary and tracking identity."""

    version: int
    model: dict[str, Tensor]
    optimizer: dict[str, object]
    rng: tuple[int, tuple[int, ...], float | None]
    iteration: int
    options: dict[str, object]
    wandb_run_id: str | None
    wandb_entity: str | None


class _Args(Protocol):
    config: Path
    weights: Path
    resume: Path | None
    output_dir: Path
    opponent: Literal["checkpoint", "battleai"]
    opponent_weights: Path | None
    objective: Literal["win-rate", "efficiency"]
    iterations: int | None
    directions: int
    games: int
    eval_games: int
    eval_every: int | None
    eval_progress_interval: float
    workers: int
    pair_workers: int
    sigma: float
    learning_rate: float
    device: str
    torch_threads: int
    inference_batch: int
    batch_wait_ms: float
    profile_inference: bool
    max_moves: int
    env_index: int
    map: str | None
    seed: int
    listen: tuple[str, int] | None
    lease_seconds: float
    wandb: bool
    wandb_project: str
    wandb_group: str
    wandb_name: str | None


@dataclass(frozen=True)
class Fitness:
    """Arena measurements from the candidate's perspective."""

    win_rate: float
    mean_efficiency: float
    moves: int
    cutoffs: int

    @classmethod
    def from_arena(cls, stats: dict[str, object]) -> Fitness:
        """Select the metrics used by ES from an arena summary."""
        return cls(
            cast(float, stats["win_rate"]),
            cast(float, stats["mean_efficiency"]),
            cast(int, stats["moves"]),
            cast(int, stats["cutoffs"]),
        )


@dataclass(frozen=True)
class ForwardStats:
    """Device-normalized forward totals returned by an evaluator."""

    calls: int
    graphs: int
    seconds: float


@dataclass(frozen=True)
class PairResult:
    """Return only scalar outcomes and counters, not observations or weights."""

    plus: Fitness
    minus: Fitness
    forward: ForwardStats | None

    @classmethod
    def from_wire(cls, data: dict[str, object]) -> PairResult:
        """Decode the scalar report submitted by a remote evaluator."""

        def fitness(raw: object) -> Fitness:
            metrics = cast(dict[str, float], raw)
            win_rate, efficiency = metrics["win_rate"], metrics["mean_efficiency"]
            moves, cutoffs = metrics["moves"], metrics["cutoffs"]
            if not (0 <= win_rate <= 1 and -1 <= efficiency <= 1):
                raise ValueError("fitness out of range")
            if not (isinstance(moves, int) and isinstance(cutoffs, int) and min(moves, cutoffs) >= 0):
                raise ValueError("invalid battle counters")
            return Fitness(win_rate, efficiency, moves, cutoffs)

        raw = cast(dict[str, float] | None, data["forward"])
        profile = None
        if raw is not None:
            calls, graphs, seconds = raw["calls"], raw["graphs"], raw["seconds"]
            if not (isinstance(calls, int) and isinstance(graphs, int) and 0 <= calls <= graphs):
                raise ValueError("invalid forward counters")
            if not isfinite(seconds) or seconds < 0:
                raise ValueError("invalid forward time")
            profile = ForwardStats(calls, graphs, seconds)
        return cls(fitness(data["plus"]), fitness(data["minus"]), profile)


def direction_noise(center: Tensor, seed: int) -> Tensor:
    """Regenerate a CPU noise vector from a perturbation seed."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(center.shape, dtype=center.dtype, generator=generator, device="cpu")


def estimate_gradient(center: Tensor, differences: Sequence[tuple[int, float]], sigma: float) -> tuple[Tensor, int]:
    """Reduce mirrored scores in direction order, regenerating noise from the job seeds."""
    gradient = torch.zeros_like(center)
    changed = 0
    for seed, difference in differences:
        if difference != 0.0:
            changed += 1
            gradient.add_(direction_noise(center, seed), alpha=difference)
    return gradient.div_(2 * sigma * len(differences)), changed


@dataclass(frozen=True)
class Evaluator:
    """Model replicas owned by one pair at a time."""

    candidate: GNNInference
    baseline: GNNInference | None
    parameters: tuple[nn.Parameter, ...]


def make_evaluator(candidate: GNNInference, baseline: GNNInference | None) -> Evaluator:
    """Bind the writable policy head to an arena's models."""
    return Evaluator(candidate, baseline, tuple(candidate.model.policy_head.parameters()))


def start_profile(evaluator: Evaluator, enabled: bool) -> InferenceProfile | None:
    """Use one profile for both models in an arena, independent of other arenas."""
    profile = InferenceProfile() if enabled else None
    evaluator.candidate.profile = profile
    if evaluator.baseline is not None:
        evaluator.baseline.profile = profile
    return profile


@torch.no_grad()
def write_head(parameters: Sequence[nn.Parameter], vector: Tensor) -> None:
    """Copy flat policy weights into the model, leaving all other tensors untouched."""
    offset = 0
    for param in parameters:
        end = offset + param.numel()
        param.copy_(vector[offset:end].view_as(param))
        offset = end
    assert offset == vector.numel(), (offset, vector.numel())


def forward_stats(profile: InferenceProfile | None, device: str) -> ForwardStats | None:
    """Use each evaluator's own clock rather than the coordinator's device type."""
    if profile is None:
        return None
    seconds = profile.cuda_forward_seconds if torch.device(device).type == "cuda" else profile.forward_host_seconds
    return ForwardStats(profile.forward_calls, profile.forward_graphs, seconds)


def score_pair(
    evaluator: Evaluator,
    snapshot: Tensor,
    seed: int,
    sigma: float,
    measure: Callable[[], dict[str, object]],
    *,
    profile_inference: bool,
) -> PairResult:
    """Play both signs locally against the same fixed agenda."""
    profile = start_profile(evaluator, profile_inference)
    delta = sigma * direction_noise(snapshot, seed)
    device = evaluator.candidate.device
    write_head(evaluator.parameters, (snapshot + delta).to(device))
    plus = Fitness.from_arena(measure())
    write_head(evaluator.parameters, (snapshot - delta).to(device))
    minus = Fitness.from_arena(measure())
    return PairResult(plus, minus, forward_stats(profile, device))


def save_atomic(state: object, path: Path) -> None:
    """Replace a checkpoint only after its full contents are written."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def checkpoint_options(args: _Args) -> dict[str, object]:
    """Persist resolved options, excluding the resume flag and all environment secrets."""
    values = cast(dict[str, object], vars(args))
    return {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in values.items()
        if key != "resume"
    }


def config_metrics(settings: Mapping[str, object], prefix: str = "config/") -> dict[str, int | float | str | None]:
    """Keep numeric settings chartable and retain other settings in run history."""
    metrics: dict[str, int | float | str | None] = {}
    for key, value in settings.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            metrics.update(config_metrics(cast(Mapping[str, object], value), f"{name}/"))
        elif isinstance(value, bool):
            metrics[name] = int(value)
        elif value is None or isinstance(value, (int, float, str)):
            metrics[name] = value
        else:
            metrics[name] = json.dumps(value, sort_keys=True)
    return metrics


def train(args: _Args, resume: TrainerState | None = None) -> None:
    """Optimize the policy head against a fixed opponent and report held-out results."""
    token = os.environ["VCMI_ES_TOKEN"] if args.listen is not None else ""
    if args.listen is not None and not token.strip():
        raise ValueError("VCMI_ES_TOKEN must not be empty")
    torch.set_num_threads(args.torch_threads)
    model_config, env_kwargs = load_config(args.config, args.env_index, args.map)
    ignored_edges = cast(list[list[str]], env_kwargs["ignored_edges"])
    model = load_model(model_config, ignored_edges, args.device, args.weights if resume is None else None)
    if resume is not None:
        load_model_state(model, resume["model"])
    model.requires_grad_(False)
    candidate = GNNInference(model, args.device)
    opponent_weights = args.opponent_weights or args.weights
    baseline = None
    if args.opponent == "checkpoint":
        opponent = load_model(model_config, ignored_edges, args.device, opponent_weights)
        baseline = GNNInference(opponent, args.device)
    opponent_name = str(opponent_weights) if baseline is not None else "BattleAI"
    search = SearchConfig(1, 1, 1)  # Match runner requires a config; greedy mode does not search.
    options = MatchOptions(
        args.games, args.workers, args.max_moves, args.inference_batch, args.batch_wait_ms, 0, args.seed
    )
    heldout = replace(
        options, games=args.eval_games, seed=EVAL_SEED_OFFSET + args.seed, progress_interval=args.eval_progress_interval
    )

    primary = make_evaluator(candidate, baseline)
    pair_workers = min(args.pair_workers, args.directions)
    slots: SimpleQueue[Evaluator] = SimpleQueue()
    slots.put(primary)
    for _ in range(pair_workers - 1):
        slots.put(make_evaluator(deepcopy(candidate), deepcopy(baseline)))

    center = nn.Parameter(nn.utils.parameters_to_vector(primary.parameters).detach())
    optimizer = torch.optim.Adam([center], lr=args.learning_rate, maximize=True)
    rng = Random(args.seed)

    start_iteration = 0
    wandb_run_id = wandb_entity = None
    if resume is None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    else:
        optimizer.load_state_dict(resume["optimizer"])
        rng.setstate(resume["rng"])
        start_iteration = resume["iteration"]
        wandb_run_id, wandb_entity = resume["wandb_run_id"], resume["wandb_entity"]
    end_iteration = None if args.iterations is None else start_iteration + args.iterations
    eval_every = args.eval_every if args.eval_every is not None else (10 if end_iteration is None else 0)
    iteration_limit = end_iteration if end_iteration is not None else "unbounded"
    saved_options = checkpoint_options(args)
    trainer_path = args.output_dir / "trainer.pt"

    def save_trainer(iteration: int) -> None:
        state: TrainerState = {
            "version": 1,
            "model": cast(dict[str, Tensor], model.state_dict()),
            "optimizer": optimizer.state_dict(),
            "rng": rng.getstate(),
            "iteration": iteration,
            "options": saved_options,
            "wandb_run_id": wandb_run_id,
            "wandb_entity": wandb_entity,
        }
        save_atomic(state, trainer_path)

    def measure(match: MatchOptions, evaluator: Evaluator, *, prefix: str = "") -> dict[str, object]:
        return run_arena(match, env_kwargs, evaluator.candidate, evaluator.baseline, search, "greedy", prefix=prefix)

    def emit(phase: str, **metrics: object) -> None:
        print(json.dumps(dict(metrics, phase=phase, timestamp=utc_timestamp()), sort_keys=True), flush=True)
        if tracker is not None and phase in ("train", "before", "eval", "after"):
            iteration = cast(int, metrics.pop("iteration"))
            prefix = "train/" if phase == "train" else "eval/"
            tracker.log({"iteration": iteration, **flatten_metrics(metrics, prefix)})

    def forward_metrics(profiles: Iterable[ForwardStats | None]) -> dict[str, object]:
        if not args.profile_inference:
            return {}
        measured = [profile for profile in profiles if profile is not None]
        seconds = sum(p.seconds for p in measured)
        calls = sum(p.calls for p in measured)
        graphs = sum(p.graphs for p in measured)
        return {
            "forward_calls": calls,
            "forward_graphs": graphs,
            "forward_seconds": seconds,
            "mean_forward_ms": 1000 * seconds / calls if calls else None,
            "mean_forward_batch_size": graphs / calls if calls else None,
        }

    def evaluate_heldout(phase: str, iteration: int, *, queued_iteration: int | None = None) -> None:
        label = f"ES held-out evaluation ({phase}, iteration {iteration})"
        remote_status = "" if queued_iteration is None else f"; remote workers can train generation {queued_iteration}"
        log_progress(f"{label}: starting {heldout.games} games on coordinator{remote_status}")
        started = perf_counter()
        profile = start_profile(primary, args.profile_inference)
        stats = measure(heldout, primary, prefix=f"{label}: ")
        emit(
            phase=phase,
            iteration=iteration,
            opponent=opponent_name,
            seed=heldout.seed,
            **stats,
            **forward_metrics((forward_stats(profile, args.device),)),
        )
        log_progress(f"{label}: finished in {perf_counter() - started:.1f}s")

    queue: PairQueue[PairResult] | None = None
    server = nullcontext(None)
    if args.listen is not None:
        queue = PairQueue(args.lease_seconds)
        manifest = {
            "protocol": 1,
            "torch_version": str(torch.__version__).split("+", 1)[0],
            "match": asdict(options),
            "sigma": args.sigma,
            "env_index": args.env_index,
            "map": args.map,
            "profile_inference": args.profile_inference,
            "lease_seconds": args.lease_seconds,
            "opponent": "battleai"
            if baseline is None
            else ("initial" if resume is None and opponent_weights == args.weights else "separate"),
        }
        if resume is None:
            worker_weights = args.weights.read_bytes()
        else:
            buffer = BytesIO()
            torch.save(resume["model"], buffer)
            worker_weights = buffer.getvalue()
        artifacts = {
            "/config": args.config.read_bytes(),
            "/weights": worker_weights,
        }
        if manifest["opponent"] == "separate":
            artifacts["/opponent"] = opponent_weights.read_bytes()
        manifest["checkpoint_sha256"] = {
            endpoint: sha256(content).hexdigest() for endpoint, content in artifacts.items() if endpoint != "/config"
        }
        artifacts["/manifest"] = json_bytes(manifest)
        server = serve(args.listen, token, queue, artifacts, PairResult.from_wire)

    def generation(iteration: int, executor: ThreadPoolExecutor | None, *, evaluation: str | None) -> None:
        if queue is None and evaluation is not None:
            evaluate_heldout(evaluation, iteration - 1)
        started = perf_counter()
        if args.seed + iteration * args.workers >= EVAL_SEED_OFFSET:
            raise ValueError("training seed range exhausted before the reserved evaluation range")
        match = replace(options, seed=args.seed + (iteration - 1) * args.workers)
        snapshot = center.detach().to("cpu", copy=True)
        seeds = [rng.getrandbits(63) for _ in range(args.directions)]

        def evaluate_pair(job: tuple[int, int]) -> PairResult:
            index, seed = job
            evaluator = slots.get()
            try:
                log_progress(f"ES {iteration}/{iteration_limit}: pair {index}/{args.directions}")
                return score_pair(
                    evaluator,
                    snapshot,
                    seed,
                    args.sigma,
                    lambda: measure(match, evaluator),
                    profile_inference=args.profile_inference,
                )
            finally:
                slots.put(evaluator)

        remote_pairs = 0
        evaluation_window = 0.0
        if queue is None:
            jobs = enumerate(seeds, start=1)
            pairs = list(map(evaluate_pair, jobs) if executor is None else executor.map(evaluate_pair, jobs))
        else:
            head = json_bytes({"weights": [float(weight.item()) for weight in snapshot]})
            queue.publish(iteration, match.seed, seeds, head)
            if evaluation is not None:
                eval_started = perf_counter()
                evaluate_heldout(evaluation, iteration - 1, queued_iteration=iteration)
                evaluation_window = perf_counter() - eval_started
            pairs, remote_pairs = collect_distributed_pairs(queue, executor, pair_workers, evaluate_pair)

        def objective(stats: Fitness) -> float:
            return stats.win_rate if args.objective == "win-rate" else stats.mean_efficiency

        differences = [
            (seed, objective(pair.plus) - objective(pair.minus)) for seed, pair in zip(seeds, pairs, strict=True)
        ]
        gradient, changed = estimate_gradient(snapshot, differences, args.sigma)
        if changed:
            center.grad = gradient.to(center.device)
            optimizer.step()  # pyright: ignore[reportUnknownMemberType]
        write_head(primary.parameters, center)
        results = [stats for pair in pairs for stats in (pair.plus, pair.minus)]
        save_trainer(iteration)
        save_atomic(model.state_dict(), args.output_dir / "latest.pt")
        games = len(results) * match.games
        moves = sum(stats.moves for stats in results)
        seconds = perf_counter() - started
        emit(
            phase="train",
            iteration=iteration,
            opponent=opponent_name,
            objective=args.objective,
            seed=match.seed,
            games=games,
            games_per_second=games / seconds,
            pair_workers=pair_workers,
            local_pair_workers=pair_workers,
            local_pairs=len(pairs) - remote_pairs,
            remote_pairs=remote_pairs,
            workers_per_candidate=match.workers,
            inference_batch=match.inference_batch,
            batch_wait_ms=match.batch_wait_ms,
            moves=moves,
            moves_per_second=moves / seconds,
            cutoffs=sum(stats.cutoffs for stats in results),
            population_win_rate=sum(stats.win_rate for stats in results) / len(results),
            population_mean_efficiency=sum(stats.mean_efficiency for stats in results) / len(results),
            differing_pairs=changed,
            gradient_norm=gradient.dot(gradient).sqrt().item(),
            seconds=seconds,
            evaluation_window_seconds=evaluation_window,
            **forward_metrics(pair.forward for pair in pairs),
        )

    tracking = nullcontext(None)
    startup_metrics: dict[str, int | float | str | None] = {}
    if args.wandb:
        training_config = {
            **saved_options,
            **asdict(options),
            "resume": str(args.resume.resolve()) if args.resume is not None else None,
            "start_iteration": start_iteration,
            "requested_iterations": args.iterations,
            "iterations": end_iteration,
            "requested_pair_workers": args.pair_workers,
            "pair_workers": pair_workers,
            "distributed": args.listen is not None,
            "opponent_type": args.opponent,
            "opponent": opponent_name,
            "eval_every": eval_every,
            "eval_seed": heldout.seed,
        }
        startup_metrics = config_metrics(
            {"training": training_config, "model": model_config, "environment": env_kwargs}
        )
        tracking = open_wandb(
            project=args.wandb_project,
            group=args.wandb_group,
            name=args.wandb_name or args.output_dir.resolve().name,
            run_id=wandb_run_id,
            entity=wandb_entity,
            must_resume=wandb_run_id is not None,
            config={},
        )

    with tracking as tracker, server as address:
        if tracker is not None:
            wandb_run_id, wandb_entity = tracker.id, tracker.entity
            tracker.define_metric("iteration")
            tracker.define_metric("train/*", step_metric="iteration")
            tracker.define_metric("eval/*", step_metric="iteration")
            tracker.define_metric("config/*", step_metric="iteration")
            tracker.log({"iteration": start_iteration, **startup_metrics})
        save_trainer(start_iteration)
        if address is not None:
            emit(phase="coordinator", host=address[0], port=address[1], local_pair_workers=pair_workers)
        executor = (
            ThreadPoolExecutor(max_workers=pair_workers, thread_name_prefix="es-pair")
            if pair_workers > 1 or (queue is not None and pair_workers > 0)
            else None
        )
        try:
            iterations = (
                count(start_iteration + 1) if end_iteration is None else range(start_iteration + 1, end_iteration + 1)
            )
            for iteration in iterations:
                previous = iteration - 1
                evaluation = None
                if args.eval_games:
                    if previous == 0:
                        evaluation = "before"
                    elif previous > start_iteration and eval_every and previous % eval_every == 0:
                        evaluation = "eval"
                generation(iteration, executor, evaluation=evaluation)
        finally:
            if executor is not None:
                executor.shutdown(cancel_futures=True)
        if args.eval_games and end_iteration is not None:
            if queue is not None:
                queue.finish()
            evaluate_heldout("after", end_iteration)


def collect_distributed_pairs(
    queue: PairQueue[PairResult],
    executor: ThreadPoolExecutor | None,
    local_workers: int,
    evaluate_pair: Callable[[tuple[int, int]], PairResult],
) -> tuple[list[PairResult], int]:
    """Join an already published generation with idle coordinator evaluators."""
    stop = Event()

    def local_work() -> None:
        while not stop.is_set() and queue.results() is None:
            job, _ = queue.claim(local=True)
            if job is None:
                stop.wait(0.1)
            else:
                result = evaluate_pair((job.index + 1, job.seed))
                assert queue.complete(job, result), job

    local = (
        [executor.submit(local_work) for _ in range(local_workers)]
        if executor is not None and queue.results() is None
        else []
    )
    try:
        while (results := queue.results()) is None:
            for future in local:
                if future.done():
                    future.result()
            sleep(0.1)
    finally:
        stop.set()
    for future in local:
        future.result()
    return [result for result, _ in results], sum(remote for _, remote in results)


def listen_address(value: str) -> tuple[str, int]:
    """Parse the coordinator's IPv4/hostname bind address."""
    host, sep, port = value.rpartition(":")
    if not sep or not host or not port.isdecimal() or not 0 <= int(port) <= 65535:
        raise argparse.ArgumentTypeError("expected HOST:PORT")
    return host, int(port)


def main() -> None:
    """Parse command-line options and start ES training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="v16 or legacy v15 model/battle config JSON")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path, help="starting GNN checkpoint")
    source.add_argument("--resume", type=Path, help="resume ES, Adam, RNG and W&B from trainer.pt")
    parser.add_argument(
        "--output-dir", type=Path, help="new run directory (defaults to the checkpoint directory on resume)"
    )
    parser.add_argument("--opponent", choices=("checkpoint", "battleai"), default="checkpoint")
    parser.add_argument("--opponent-weights", type=Path, help="frozen neural opponent; defaults to --weights")
    parser.add_argument(
        "--objective",
        choices=("efficiency", "win-rate"),
        default="efficiency",
        help="fitness metric (default: GAZ terminal army efficiency)",
    )
    parser.add_argument(
        "--iterations", type=int, help="generations to run (additional on resume); omit to run until stopped"
    )
    parser.add_argument("--directions", type=int, default=8, help="number of perturbation pairs per iteration")
    parser.add_argument("--games", type=int, default=4, help="even battle count per candidate")
    parser.add_argument("--eval-games", type=int, default=12, help="even held-out battle count; 0 disables evaluation")
    parser.add_argument(
        "--eval-every",
        type=int,
        help="evaluate every N completed generations (default: 10 for unbounded runs, 0 otherwise; 0 disables)",
    )
    parser.add_argument(
        "--eval-progress-interval",
        type=float,
        default=10,
        help="seconds between coordinator evaluation progress messages (default: 10; 0 shows only start and end)",
    )
    parser.add_argument("--workers", type=int, default=4, help="maximum parallel battles per candidate")
    parser.add_argument(
        "--pair-workers", type=int, default=1, help="maximum local perturbation pairs evaluated concurrently"
    )
    parser.add_argument(
        "--listen", type=listen_address, metavar="HOST:PORT", help="accept remote workers using VCMI_ES_TOKEN"
    )
    parser.add_argument(
        "--lease-seconds", type=float, default=30, help="retry a remote pair after this long without a heartbeat"
    )
    parser.add_argument("--sigma", type=float, default=0.01, help="Gaussian noise standard deviation per weight")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam step size")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--inference-batch", type=int, default=64, help="maximum graphs per model call; 1 disables batching"
    )
    parser.add_argument(
        "--batch-wait-ms",
        type=float,
        default=0.001,
        help="milliseconds to wait for more requests before dispatch (default: %(default)s; 0 skips the wait)",
    )
    parser.add_argument(
        "--profile-inference", action="store_true", help="report model forward counts, times and batch sizes"
    )
    parser.add_argument("--max-moves", type=int, default=0, help="decision cutoff; 0 disables it")
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--map", help="override the configured map")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--wandb", action=argparse.BooleanOptionalAction, default=False, help="log from the trainer to W&B"
    )
    parser.add_argument("--wandb-project", default="vcmi-gym")
    parser.add_argument("--wandb-group", default="v16-es")
    parser.add_argument("--wandb-name", help="W&B run name; defaults to the output directory name")
    parsed = parser.parse_args()
    resume_path = cast(Path | None, parsed.resume)
    resume = None
    if resume_path is not None:
        resume = cast(TrainerState, torch.load(resume_path, weights_only=True, map_location="cpu"))
        if resume.get("version") != 1:
            parser.error("--resume requires a supported ES trainer.pt, not a bare model checkpoint")
        saved = resume["options"]
        parser.set_defaults(**saved)
        parser.set_defaults(output_dir=resume_path.resolve().parent, iterations=None)
        parsed = parser.parse_args()
    settings = cast(dict[str, object], vars(parsed))
    if settings["config"] is None or settings["output_dir"] is None:
        parser.error("a new run requires --config and --output-dir")
    args = cast(_Args, cast(object, parsed))

    if resume is not None and resume_path is not None:
        if args.output_dir.resolve() != resume_path.resolve().parent:
            parser.error("resume in the checkpoint directory; use --weights for a new run")
        mutable = {
            "iterations",
            "output_dir",
            "listen",
            "lease_seconds",
            "pair_workers",
            "device",
            "torch_threads",
            "inference_batch",
            "batch_wait_ms",
            "profile_inference",
            "eval_games",
            "eval_every",
            "eval_progress_interval",
            "wandb",
        }
        effective = checkpoint_options(args)
        changed = sorted(
            key for key, value in resume["options"].items() if key not in mutable and effective[key] != value
        )
        if changed:
            parser.error(f"cannot change saved options on resume: {', '.join(changed)}")
    if min(args.directions, args.workers, args.torch_threads, args.inference_batch, args.seed) < 1:
        parser.error("directions, workers, torch-threads, inference-batch and seed must be positive")
    if args.iterations is not None and args.iterations < 1:
        parser.error("iterations must be positive or omitted")
    if args.eval_every is not None and args.eval_every < 0:
        parser.error("eval-every must be nonnegative")
    if not isfinite(args.eval_progress_interval) or args.eval_progress_interval < 0:
        parser.error("eval-progress-interval must be nonnegative and finite")
    if args.pair_workers < 0 or (args.pair_workers == 0 and args.listen is None):
        parser.error("pair-workers must be positive without --listen, or nonnegative with --listen")
    if not isfinite(args.lease_seconds) or args.lease_seconds < 3:
        parser.error("lease-seconds must be finite and at least 3")
    if args.games < 2 or args.games % 2 or args.eval_games < 0 or args.eval_games % 2:
        parser.error("games must be positive and both game counts must be even")
    if min(args.max_moves, args.env_index) < 0:
        parser.error("max-moves and env-index must be nonnegative")
    if not all(isfinite(x) and x > 0 for x in (args.sigma, args.learning_rate)):
        parser.error("sigma and learning-rate must be positive and finite")
    if not isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0:
        parser.error("batch-wait-ms must be nonnegative and finite")
    if args.opponent == "battleai" and args.opponent_weights is not None:
        parser.error("opponent-weights requires a checkpoint opponent")
    start_iteration = 0 if resume is None else resume["iteration"]
    if args.seed + (start_iteration + (args.iterations or 1)) * args.workers >= EVAL_SEED_OFFSET:
        parser.error("training seed range overlaps reserved held-out seeds")
    try:
        train(args, resume)
    except KeyboardInterrupt:
        log_progress("ES interrupted; resume from the last saved trainer.pt.")
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
