"""Train a v16 GNN with two-sided Gumbel AlphaZero self-play."""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import asdict, replace
from itertools import count
from math import ceil, isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, cast

from .actors import Sample, collect_games, game_workers
from .evaluate import MatchOptions, arena_workers, run_arena
from .inference import GNNInference, InferenceProfile

if TYPE_CHECKING:
    from torch import Tensor

from .model import load_config, load_model, load_model_state
from .run_io import (
    S3Destination,
    flatten_metrics,
    interval_due,
    open_s3,
    open_wandb,
    parse_s3_destination,
    upload_checkpoint,
)
from .tree import DEFAULT_Q_MIN_SPAN, SearchConfig, ValueTarget


class _TrainingArgs(Protocol):
    config: Path
    weights: Path | None
    resume: Path | None
    output_dir: Path
    dry_run: bool
    wandb: bool
    wandb_project: str
    wandb_group: str
    wandb_name: str | None
    wandb_run_id: str | None
    s3_uri: S3Destination | None
    s3_region: str | None
    s3_interval: float
    device: str
    iterations: int | None
    games: int
    workers: int
    simulations: int
    root_actions: int
    root_only_checkpointing: bool
    root_batching: bool
    depth: int
    gumbel_scale: float
    q_min_span: float
    value_target: ValueTarget | None
    value_warmup_iterations: int | None
    max_moves: int
    updates: int
    train_batch: int
    replay_size: int
    learning_rate: float | None
    lr_final: float | None
    lr_decay_iterations: int | None
    lr_reset: bool
    inference_batch: int
    batch_wait_ms: float
    progress_interval: float
    profile: bool
    target_diagnostics: bool
    torch_threads: int
    eval_games: int
    eval_mode: str
    persistent_eval_workers: bool
    eval_baseline_weights: Path | None
    eval_interval: float
    env_index: int
    map: str | None
    seed: int


class LearningRateSchedule(TypedDict):
    """Linear decay between the first and last scheduled learner phases."""

    initial: float
    final: float
    first_iteration: int
    iterations: int


def scheduled_learning_rate(schedule: LearningRateSchedule, iteration: int) -> float:
    """Return the rate for one iteration, holding the final rate after decay."""
    elapsed = iteration - schedule["first_iteration"]
    if elapsed >= schedule["iterations"] - 1:
        return schedule["final"]
    fraction = elapsed / (schedule["iterations"] - 1)
    return schedule["initial"] + fraction * (schedule["final"] - schedule["initial"])


class _Checkpoint(TypedDict):
    model: dict[str, Tensor]
    optimizer: dict[str, object]
    rng: dict[str, object]
    iteration: int
    learning_rate_schedule: NotRequired[LearningRateSchedule | None]
    value_target: NotRequired[ValueTarget]
    value_warmup_iterations: NotRequired[int]


class _BatchOptions(TypedDict):
    max_batch: int
    batch_wait: float


def atomic_save(state: object, path: Path) -> None:
    """Replace a checkpoint only after its replacement has been written."""
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args: _TrainingArgs) -> None:
    """Train with optional run-level integrations that close on exit."""
    with ExitStack() as services:
        run_training(args, services)


def run_training(args: _TrainingArgs, services: ExitStack) -> None:
    """Alternate self-play and learner updates, saving after each iteration."""
    import numpy as np
    import torch

    from .learning import learn

    interval = args.progress_interval

    def report(message: str) -> None:
        if interval:
            print(message, file=sys.stderr, flush=True)

    if args.dry_run:
        print("Dry run: training in memory; checkpoint writes, S3, and W&B are disabled", file=sys.stderr, flush=True)
    report(f"Loading model on {args.device}")
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)  # pyright: ignore[reportUnknownMemberType]
    rng = np.random.default_rng(args.seed)
    model_config, env_kwargs = load_config(args.config, args.env_index, args.map)
    ignored_edges = cast(list[list[str]], env_kwargs["ignored_edges"])
    model = load_model(model_config, ignored_edges, args.device, args.weights)
    inference = GNNInference(model, args.device)
    baseline = (
        GNNInference(load_model(model_config, ignored_edges, args.device, args.eval_baseline_weights), args.device)
        if args.eval_games and args.eval_baseline_weights is not None
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate if args.learning_rate is not None else 3e-4)
    replay: deque[Sample] = deque(maxlen=args.replay_size)
    start_iteration = 0
    schedule: LearningRateSchedule | None = None
    use_cli_rate = args.resume is None or args.lr_reset
    constant_rate = args.learning_rate if use_cli_rate and args.lr_decay_iterations is None else None
    value_target: ValueTarget = args.value_target or "remaining"
    warmup_iterations = args.value_warmup_iterations or 0
    if args.resume:
        saved = cast(_Checkpoint, torch.load(args.resume, weights_only=True, map_location="cpu"))
        value_target = saved.get("value_target", "absolute")
        assert args.value_target is None or args.value_target == value_target, (
            f"Checkpoint uses {value_target!r} values, not {args.value_target!r}; use --weights for a new objective"
        )
        if args.value_warmup_iterations is None:
            warmup_iterations = saved.get("value_warmup_iterations", 0)
        load_model_state(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if not use_cli_rate:
            schedule = saved.get("learning_rate_schedule")
        rng.bit_generator.state = saved["rng"]
        start_iteration = saved["iteration"]

    if use_cli_rate and args.lr_decay_iterations is not None:
        assert args.learning_rate is not None and args.lr_final is not None
        schedule = {
            "initial": args.learning_rate,
            "final": args.lr_final,
            "first_iteration": start_iteration + 1,
            "iterations": args.lr_decay_iterations,
        }

    def set_learning_rate(iteration: int) -> float:
        rate = scheduled_learning_rate(schedule, iteration) if schedule is not None else constant_rate
        if rate is not None:
            for group in optimizer.param_groups:
                group["lr"] = rate
        return cast(float, optimizer.param_groups[0]["lr"])

    config = SearchConfig(
        args.simulations,
        args.root_actions,
        args.depth,
        args.gumbel_scale,
        root_only_checkpointing=args.root_only_checkpointing,
        root_batching=args.root_batching,
        q_min_span=args.q_min_span,
        value_target=value_target,
    )
    cli_config = {
        key: str(value) if isinstance(value, (Path, S3Destination)) else value
        for key, value in cast(dict[str, object], vars(args)).items()
    }
    cli_config["learning_rate"] = set_learning_rate(start_iteration + 1)
    cli_config["value_target"] = value_target
    cli_config["value_warmup_iterations"] = warmup_iterations
    cli_config["lr_final"] = schedule["final"] if schedule is not None else None
    cli_config["lr_decay_iterations"] = schedule["iterations"] if schedule is not None else None
    print(f"GAZ training config: {json.dumps(cli_config, sort_keys=True)}", file=sys.stderr, flush=True)
    tracker = None
    destination = args.s3_uri
    s3 = None
    last_upload: float | None = None
    last_eval: float | None = None
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.wandb:
            tracker = services.enter_context(
                open_wandb(
                    project=args.wandb_project,
                    group=args.wandb_group,
                    name=args.wandb_name or args.output_dir.resolve().name,
                    run_id=args.wandb_run_id,
                    config={"training": cli_config, "model": model_config, "environment": env_kwargs},
                )
            )

            # W&B's step advances for the startup record; use the checkpoint iteration for charts.
            tracker.define_metric("*", step_metric="iteration")
            tracker.log({"iteration": start_iteration, **flatten_metrics(cli_config, "config/")})
        if destination is not None:
            s3 = services.enter_context(open_s3(args.s3_region))
    batch_kwargs: _BatchOptions = {
        "max_batch": args.inference_batch,
        "batch_wait": args.batch_wait_ms / 1000,
    }

    arena_options = MatchOptions(
        games=args.eval_games,
        workers=args.workers,
        max_moves=args.max_moves,
        inference_batch=args.inference_batch,
        batch_wait_ms=args.batch_wait_ms,
        progress_interval=interval,
        seed=args.seed + 1_000_000,
    )
    eval_config = replace(config, gumbel_scale=0.0)
    eval_timeout = 600 + ceil(args.eval_interval)
    eval_modes = tuple(mode for mode in ("greedy", "search") if args.eval_games and args.eval_mode in ("compare", mode))

    actor_args = dict(env_kwargs, seed=args.seed + start_iteration * args.workers)
    end_iteration = None if args.iterations is None else start_iteration + args.iterations
    if args.resume:
        report(f"Resuming after iteration {start_iteration} from {args.resume}")
    report(f"Starting {args.workers} self-play workers")
    start = perf_counter()
    with ExitStack() as pools:
        actors = pools.enter_context(game_workers(actor_args, workers=args.workers, max_moves=args.max_moves))
        arena_pools = {
            mode: pools.enter_context(
                arena_workers(arena_options, env_kwargs, native_opponent=baseline is None, timeout=eval_timeout)
            )
            for mode in eval_modes
            if args.persistent_eval_workers
        }

        def evaluate_arena(prefix: str) -> dict[str, object]:
            return {
                "policy" if mode == "greedy" else mode: run_arena(
                    arena_options,
                    env_kwargs,
                    inference,
                    baseline,
                    eval_config,
                    mode,
                    prefix=f"{prefix} arena ",
                    workers=arena_pools.get(mode),
                    timeout=eval_timeout,
                )
                for mode in eval_modes
            }

        def run_iteration(iteration: int, start: float) -> None:
            nonlocal last_eval, last_upload
            final = iteration == end_iteration
            prefix = f"Iteration {iteration}"
            if end_iteration is not None:
                prefix += f"/{end_iteration}"
            completed_games = 0
            value_only = iteration <= warmup_iterations
            mode = "value_warmup" if value_only else "selfplay"
            if warmup_iterations and iteration == warmup_iterations + 1:
                replay.clear()
            report(f"{prefix} {mode}: starting {args.games} games")

            def record_game(samples: Iterable[Sample]) -> None:
                nonlocal completed_games
                replay.extend(samples)
                completed_games += 1

            def selfplay_progress(workers: int, graphs: int) -> None:
                report(
                    f"{prefix} self-play: {completed_games}/{args.games} games complete, {graphs:,} graphs evaluated, "
                    f"{workers} active workers ({perf_counter() - start:.1f}s)"
                )

            profile = InferenceProfile() if args.profile else None
            predictor = inference if profile is None else GNNInference(model, args.device, profile=profile)
            collection = collect_games(
                actors,
                predictor,
                config,
                games=args.games,
                mode=mode,
                profile=args.profile,
                target_diagnostics=args.target_diagnostics and not value_only,
                on_game=record_game,
                on_progress=selfplay_progress if interval else None,
                progress_interval=interval,
                **batch_kwargs,
            )
            collection["seconds"] = perf_counter() - start
            collection["mode"] = mode
            if profile is not None:
                collection["inference_profile"] = asdict(profile)
            learning_rate = set_learning_rate(iteration)
            report(
                f"{prefix} learner: starting {args.updates} updates with {len(replay):,} replay positions "
                f"(lr={learning_rate:g})"
            )
            learner_start = perf_counter()
            next_update_report = learner_start + interval

            def learner_progress(updates: int) -> None:
                nonlocal next_update_report
                now = perf_counter()
                if now >= next_update_report or updates == args.updates:
                    report(f"{prefix} learner: {updates}/{args.updates} updates ({now - learner_start:.0f}s)")
                    next_update_report = now + interval

            update = learn(
                model,
                inference,
                optimizer,
                replay,
                rng,
                updates=args.updates,
                batch_size=args.train_batch,
                value_only=value_only,
                on_update=learner_progress if interval else None,
            )
            update["learning_rate"] = learning_rate
            if not args.dry_run:
                report(f"{prefix} saving checkpoints to {args.output_dir}")
                state = model.state_dict()
                atomic_save(state, args.output_dir / "latest.pt")
                atomic_save(
                    {
                        "iteration": iteration,
                        "model": state,
                        "optimizer": optimizer.state_dict(),
                        "learning_rate_schedule": schedule,
                        "value_target": value_target,
                        "value_warmup_iterations": warmup_iterations,
                        "rng": rng.bit_generator.state,
                    },
                    args.output_dir / "trainer.pt",
                )
                if (
                    s3 is not None
                    and destination is not None
                    and interval_due(last_upload, perf_counter(), args.s3_interval, final=final)
                ):
                    report(f"{prefix} uploading checkpoints to s3://{destination.bucket}/{destination.prefix}")
                    upload_checkpoint(s3, destination, iteration, args.output_dir, args.config)
                    last_upload = perf_counter()
            metrics: dict[str, object] = {
                "iteration": iteration,
                "selfplay": collection,
                "learner": update,
                "replay_size": len(replay),
            }
            if args.eval_games and interval_due(last_eval, perf_counter(), args.eval_interval, final=final):
                metrics["arena_opponent"] = str(args.eval_baseline_weights) if baseline is not None else "BattleAI"
                metrics["arena"] = evaluate_arena(prefix)
                last_eval = perf_counter()
            print(json.dumps(metrics, sort_keys=True), flush=True)
            if tracker is not None:
                tracker.log(flatten_metrics(metrics))

        iterations = (
            count(start_iteration + 1) if end_iteration is None else range(start_iteration + 1, end_iteration + 1)
        )
        for iteration in iterations:
            run_iteration(iteration, start)
            start = perf_counter()


def config_arguments(parser: argparse.ArgumentParser, path: Path) -> list[str]:
    """Translate JSON training settings to arguments using the CLI's option definitions."""
    try:
        raw = cast(object, json.loads(path.read_text()))
    except (OSError, ValueError) as exc:
        parser.error(f"cannot load {path}: {exc}")
    if not isinstance(raw, dict):
        parser.error(f"{path}: expected a JSON object")
    settings = cast(dict[str, object], raw).get("training", {})
    if not isinstance(settings, dict):
        parser.error(f"{path}: training must be a JSON object")
    options = {action.dest: action for action in parser._actions if action.dest not in ("config", "help")}
    result: list[str] = []
    for name, value in cast(dict[str, object], settings).items():
        action = options.get(name)
        if action is None:
            parser.error(f"{path}: unknown training option {name!r}")
        flag = action.option_strings[0]
        if value is None:
            continue
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                parser.error(f"{path}: training.{name} must be true or false")
            result.append(flag if value else f"--no-{flag[2:]}")
            continue
        if action.type is int:
            valid = type(value) is int
        elif action.type is float:
            valid = type(value) in (int, float)
        else:
            valid = isinstance(value, str)
        if not valid:
            parser.error(f"{path}: invalid JSON value for training.{name}: {value!r}")
        result.append(f"{flag}={value}")
    return result


def parse_args(argv: list[str] | None = None) -> _TrainingArgs:
    """Resolve CLI overrides on top of JSON training options and validate the result."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--config", type=Path, required=True, help="GAZ training, model and environment JSON (or legacy v15 config)"
    )
    parser.add_argument("--weights", type=Path, help="initial GNN state dict; omit for random initialization")
    parser.add_argument(
        "--resume", type=Path, help="trainer.pt with model, optimizer, and iteration (replay starts empty)"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="run training without checkpoint writes, W&B, or S3",
    )
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False, help="log iterations to W&B")
    parser.add_argument("--wandb-project", default="vcmi-gym")
    parser.add_argument("--wandb-group", default="v16-gaz")
    parser.add_argument("--wandb-name", help="W&B run name; defaults to the output directory name")
    parser.add_argument("--wandb-run-id", help="W&B run ID; reuse it to log resumed training to the same run")
    parser.add_argument(
        "--s3-uri", type=parse_s3_destination, metavar="s3://BUCKET/PREFIX", help="archive checkpoints to S3"
    )
    parser.add_argument("--s3-region", help="AWS region; defaults to the SDK configuration")
    parser.add_argument(
        "--s3-interval", type=float, default=3600.0, help="seconds between S3 archives; 0 for every iteration"
    )

    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--iterations", type=int, help="additional collect/learn iterations (default: run until stopped)"
    )
    parser.add_argument("--games", type=int, default=4, help="self-play battles to queue per iteration")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--root-actions", type=int, default=8)
    parser.add_argument(
        "--root-batching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluate the first wave of root candidates together (enabled by default)",
    )
    parser.add_argument(
        "--root-only-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="save only the root and replay paths to expand the tree",
    )
    parser.add_argument("--depth", type=int, default=8, help="maximum actions from the root per simulation")
    parser.add_argument("--gumbel-scale", type=float, default=1.0)
    parser.add_argument(
        "--q-min-span", type=float, default=DEFAULT_Q_MIN_SPAN, help="Q normalization floor in efficiency units"
    )
    parser.add_argument(
        "--value-target",
        choices=("remaining", "absolute"),
        help="critic objective (default: remaining, or saved on resume)",
    )
    parser.add_argument(
        "--value-warmup-iterations", type=int, help="fit only the value head on greedy games through this iteration"
    )
    parser.add_argument("--max-moves", type=int, default=0, help="additional per-battle action cutoff; 0 disables it")
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--train-batch", type=int, default=32)
    parser.add_argument("--replay-size", type=int, default=8192, help="maximum stored positions")
    parser.add_argument(
        "--learning-rate", type=float, help="AdamW learning rate (default: 3e-4 for new runs, saved rate on resume)"
    )
    parser.add_argument("--lr-final", type=float, help="final learning rate for linear decay")
    parser.add_argument("--lr-decay-iterations", type=int, help="iterations from initial to final rate, inclusive")
    parser.add_argument(
        "--lr-reset",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="apply the specified rate or decay schedule on resume",
    )
    parser.add_argument("--inference-batch", type=int, default=64, help="maximum graphs per shared forward")
    parser.add_argument("--batch-wait-ms", type=float, default=1.0)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--progress-interval", type=float, default=10.0, help="seconds between stderr updates; 0 disables them"
    )
    parser.add_argument(
        "--profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="include self-play timing breakdowns in iteration JSON",
    )
    parser.add_argument(
        "--target-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="report agreement between greedy moves, played search moves, and self-play policy targets",
    )
    parser.add_argument("--eval-games", type=int, default=0, help="even battle count per arena mode against BattleAI")
    parser.add_argument(
        "--persistent-eval-workers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="start all arena pools up front and reuse them",
    )
    parser.add_argument(
        "--eval-mode",
        choices=("greedy", "search", "compare"),
        default="compare",
        help="arena mode; compare runs both greedy and search",
    )
    parser.add_argument(
        "--eval-baseline-weights", type=Path, help="use a frozen greedy checkpoint as the arena opponent instead"
    )
    parser.add_argument(
        "--eval-interval", type=float, default=0.0, help="seconds between arena evaluations; 0 for every iteration"
    )
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--map", help="override the configured map")
    parser.add_argument("--seed", type=int, default=1)
    cli = sys.argv[1:] if argv is None else argv
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument("--config", type=Path)
    config_args, _ = config_parser.parse_known_args(cli)
    config_path = cast(Path | None, config_args.config)
    defaults = config_arguments(parser, config_path) if config_path is not None else []
    args = cast(_TrainingArgs, cast(object, parser.parse_args([*defaults, *cli])))
    if args.iterations is not None and args.iterations < 1:
        parser.error("iterations must be positive when specified")
    positive = (
        args.workers,
        args.simulations,
        args.root_actions,
        args.depth,
        args.updates,
        args.train_batch,
        args.replay_size,
        args.inference_batch,
        args.torch_threads,
        args.seed,
    )
    if min(positive) < 1 or args.games < args.workers:
        parser.error("counts and seed must be positive, with games >= workers")
    if min(args.max_moves, args.eval_games, args.env_index) < 0 or args.eval_games % 2:
        parser.error("max-moves and env-index must be nonnegative, and eval-games must be nonnegative and even")
    if not all(isfinite(v) and v >= 0 for v in (args.batch_wait_ms, args.gumbel_scale, args.q_min_span)):
        parser.error("batch wait, Gumbel scale, and Q minimum span must be finite and nonnegative")
    if args.value_warmup_iterations is not None and args.value_warmup_iterations < 0:
        parser.error("value-warmup-iterations must be nonnegative")
    if args.learning_rate is not None and (not isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("learning-rate must be finite and positive when specified")
    if args.lr_reset and (args.resume is None or args.learning_rate is None):
        parser.error("--lr-reset requires --resume and --learning-rate")
    if args.lr_final is not None or args.lr_decay_iterations is not None:
        if args.learning_rate is None or args.lr_final is None or args.lr_decay_iterations is None:
            parser.error("linear decay requires --learning-rate, --lr-final, and --lr-decay-iterations")
        if args.lr_decay_iterations < 2 or not (isfinite(args.lr_final) and 0 < args.lr_final <= args.learning_rate):
            parser.error("linear decay requires at least two iterations and 0 < lr-final <= learning-rate")
    if not all(isfinite(v) and v >= 0 for v in (args.progress_interval, args.s3_interval, args.eval_interval)):
        parser.error("progress-interval, s3-interval, and eval-interval must be finite and nonnegative")
    return args


def main() -> None:
    """Resolve training options and start self-play."""
    train(parse_args())


if __name__ == "__main__":
    main()
