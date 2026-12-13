"""Fine-tune a pretrained v16 GNN policy head with paired Evolution Strategies."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from queue import SimpleQueue
from random import Random
from time import perf_counter
from typing import Literal, Protocol, cast

import torch
from torch import Tensor, nn

from ..gaz.evaluate import MatchOptions, run_arena
from ..gaz.inference import GNNInference, InferenceProfile
from ..gaz.model import load_config, load_model
from ..gaz.tree import SearchConfig


class _Args(Protocol):
    config: Path
    weights: Path
    output_dir: Path
    opponent: Literal["checkpoint", "battleai"]
    opponent_weights: Path | None
    objective: Literal["win-rate", "efficiency"]
    iterations: int
    directions: int
    games: int
    eval_games: int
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


def train(args: _Args) -> None:
    """Optimize the policy head against a fixed opponent and report held-out results."""
    torch.set_num_threads(args.torch_threads)
    model_config, env_kwargs = load_config(args.config, args.env_index, args.map)
    ignored_edges = cast(list[list[str]], env_kwargs["ignored_edges"])
    model = load_model(model_config, ignored_edges, args.device, args.weights).requires_grad_(False)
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
    heldout = replace(options, games=args.eval_games, seed=args.seed + args.iterations * args.workers)

    primary = make_evaluator(candidate, baseline)
    pair_workers = min(args.pair_workers, args.directions)
    slots: SimpleQueue[Evaluator] = SimpleQueue()
    slots.put(primary)
    for _ in range(pair_workers - 1):
        slots.put(make_evaluator(deepcopy(candidate), deepcopy(baseline)))

    center = nn.Parameter(nn.utils.parameters_to_vector(primary.parameters).detach())
    optimizer = torch.optim.Adam([center], lr=args.learning_rate, maximize=True)
    rng = Random(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=False)

    def measure(match: MatchOptions, evaluator: Evaluator) -> dict[str, object]:
        return run_arena(match, env_kwargs, evaluator.candidate, evaluator.baseline, search, "greedy")

    def emit(**metrics: object) -> None:
        print(json.dumps(metrics, sort_keys=True), flush=True)

    def forward_metrics(profiles: Iterable[InferenceProfile | None]) -> dict[str, object]:
        if not args.profile_inference:
            return {}
        measured = [profile for profile in profiles if profile is not None]
        is_cuda = torch.device(args.device).type == "cuda"
        seconds = sum(p.cuda_forward_seconds if is_cuda else p.forward_host_seconds for p in measured)
        calls = sum(p.forward_calls for p in measured)
        graphs = sum(p.forward_graphs for p in measured)
        return {
            "forward_calls": calls,
            "forward_graphs": graphs,
            "forward_seconds": seconds,
            "mean_forward_ms": 1000 * seconds / calls if calls else None,
            "mean_forward_batch_size": graphs / calls if calls else None,
        }

    def evaluate_heldout(phase: str) -> None:
        profile = start_profile(primary, args.profile_inference)
        stats = measure(heldout, primary)
        emit(phase=phase, opponent=opponent_name, seed=heldout.seed, **stats, **forward_metrics((profile,)))

    if args.eval_games:
        evaluate_heldout("before")

    def generation(iteration: int, executor: ThreadPoolExecutor | None) -> None:
        started = perf_counter()
        match = replace(options, seed=args.seed + (iteration - 1) * args.workers)
        snapshot = center.detach().to("cpu", copy=True)
        seeds = [rng.getrandbits(63) for _ in range(args.directions)]

        def evaluate_pair(job: tuple[int, int]) -> tuple[Fitness, Fitness, InferenceProfile | None]:
            index, seed = job
            evaluator = slots.get()
            try:
                print(f"ES {iteration}/{args.iterations}: pair {index}/{args.directions}", file=sys.stderr, flush=True)
                profile = start_profile(evaluator, args.profile_inference)
                delta = args.sigma * direction_noise(snapshot, seed)
                write_head(evaluator.parameters, (snapshot + delta).to(args.device))
                plus = Fitness.from_arena(measure(match, evaluator))
                write_head(evaluator.parameters, (snapshot - delta).to(args.device))
                minus = Fitness.from_arena(measure(match, evaluator))
                return plus, minus, profile
            finally:
                slots.put(evaluator)

        jobs = enumerate(seeds, start=1)
        pairs = list(map(evaluate_pair, jobs) if executor is None else executor.map(evaluate_pair, jobs))

        def objective(stats: Fitness) -> float:
            return stats.win_rate if args.objective == "win-rate" else stats.mean_efficiency

        differences = [
            (seed, objective(plus) - objective(minus)) for seed, (plus, minus, _) in zip(seeds, pairs, strict=True)
        ]
        gradient, changed = estimate_gradient(snapshot, differences, args.sigma)
        if changed:
            center.grad = gradient.to(center.device)
            optimizer.step()  # pyright: ignore[reportUnknownMemberType]
        write_head(primary.parameters, center)
        results = [stats for plus, minus, _ in pairs for stats in (plus, minus)]
        checkpoint = args.output_dir / "latest.pt"
        temp = checkpoint.with_suffix(".tmp")
        torch.save(model.state_dict(), temp)
        temp.replace(checkpoint)
        emit(
            phase="train",
            iteration=iteration,
            opponent=opponent_name,
            objective=args.objective,
            seed=match.seed,
            games=len(results) * match.games,
            pair_workers=pair_workers,
            workers_per_candidate=match.workers,
            inference_batch=match.inference_batch,
            batch_wait_ms=match.batch_wait_ms,
            moves=sum(stats.moves for stats in results),
            cutoffs=sum(stats.cutoffs for stats in results),
            population_win_rate=sum(stats.win_rate for stats in results) / len(results),
            population_mean_efficiency=sum(stats.mean_efficiency for stats in results) / len(results),
            differing_pairs=changed,
            gradient_norm=gradient.dot(gradient).sqrt().item(),
            seconds=perf_counter() - started,
            **forward_metrics(profile for _, _, profile in pairs),
        )

    executor = ThreadPoolExecutor(max_workers=pair_workers, thread_name_prefix="es-pair") if pair_workers > 1 else None
    try:
        for iteration in range(1, args.iterations + 1):
            generation(iteration, executor)
    finally:
        if executor is not None:
            executor.shutdown(cancel_futures=True)

    if args.eval_games:
        evaluate_heldout("after")


def main() -> None:
    """Parse command-line options and start ES training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="v16 or legacy v15 model/battle config JSON")
    parser.add_argument("--weights", type=Path, required=True, help="starting GNN checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for latest.pt")
    parser.add_argument("--opponent", choices=("checkpoint", "battleai"), default="checkpoint")
    parser.add_argument("--opponent-weights", type=Path, help="frozen neural opponent; defaults to --weights")
    parser.add_argument(
        "--objective",
        choices=("efficiency", "win-rate"),
        default="efficiency",
        help="fitness metric (default: GAZ terminal army efficiency)",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--directions", type=int, default=8, help="number of perturbation pairs per iteration")
    parser.add_argument("--games", type=int, default=4, help="even battle count per candidate")
    parser.add_argument("--eval-games", type=int, default=12, help="even held-out battle count; 0 disables evaluation")
    parser.add_argument("--workers", type=int, default=4, help="maximum parallel battles per candidate")
    parser.add_argument("--pair-workers", type=int, default=1, help="maximum perturbation pairs evaluated concurrently")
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
    args = cast(_Args, cast(object, parser.parse_args()))

    if min(args.iterations, args.directions, args.workers, args.torch_threads, args.inference_batch, args.seed) < 1:
        parser.error("iterations, directions, workers, torch-threads, inference-batch and seed must be positive")
    if args.pair_workers < 1:
        parser.error("pair-workers must be positive")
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
    train(args)


if __name__ == "__main__":
    main()
