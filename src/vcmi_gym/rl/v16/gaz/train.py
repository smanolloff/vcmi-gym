"""Train a v16 GNN with two-sided Gumbel AlphaZero self-play."""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

from .actors import Sample, collect_games, game_workers
from .inference import GNNInference, InferenceProfile, Prediction

if TYPE_CHECKING:
    from torch import Tensor

    from ..gnn_model import GNNModel, Observation

from .model import load_model, load_model_state
from .tree import SearchConfig


class _TrainingArgs(Protocol):
    config: Path
    weights: Path | None
    resume: Path | None
    output_dir: Path
    device: str
    iterations: int
    games: int
    workers: int
    simulations: int
    root_actions: int
    root_only_checkpointing: bool
    root_batching: bool
    depth: int
    gumbel_scale: float
    max_moves: int
    updates: int
    train_batch: int
    replay_size: int
    learning_rate: float
    inference_batch: int
    batch_wait_ms: float
    progress_interval: float
    profile: bool
    torch_threads: int
    eval_games: int
    env_index: int
    map: str | None
    seed: int


class _EnvConfig(TypedDict):
    kwargs: dict[str, object]


class _TrainConfig(TypedDict, total=False):
    env: _EnvConfig
    env_metas: list[_EnvConfig]


class _Config(TypedDict):
    model: dict[str, object]
    train: _TrainConfig


class _Checkpoint(TypedDict):
    model: dict[str, Tensor]
    optimizer: dict[str, object]
    rng: dict[str, object]
    iteration: int


class _BatchOptions(TypedDict):
    max_batch: int
    batch_wait: float


def load_training_model(args: _TrainingArgs) -> tuple[GNNModel, dict[str, object]]:
    """Load the GNN and battle settings for the selected training environment."""
    config = cast(_Config, json.loads(Path(args.config).read_text()))
    train = config["train"]
    if "env_metas" in train:
        env_kwargs = dict(train["env_metas"][args.env_index]["kwargs"])
    else:
        assert args.env_index == 0, "--env-index requires train.env_metas"
        assert "env" in train, "Expected train.env or train.env_metas in the config"
        env_kwargs = dict(train["env"]["kwargs"])
    ignored_edges = cast(list[list[str]], env_kwargs["ignored_edges"])
    model = load_model(config["model"], ignored_edges, args.device, args.weights)
    env_kwargs.pop("opponent", None)
    env_kwargs.update(vcmi_stats_mode="disabled", render_each_step=False)
    if args.map:
        env_kwargs["mapname"] = args.map
    return model, env_kwargs


def atomic_save(state: object, path: Path) -> None:
    """Replace a checkpoint only after its replacement has been written."""
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args: _TrainingArgs) -> None:
    """Alternate self-play and learner updates, saving after each iteration."""
    import numpy as np
    import torch

    from .learning import learn

    interval = args.progress_interval

    def report(message: str) -> None:
        if interval:
            print(message, file=sys.stderr, flush=True)

    report(f"Loading model on {args.device}")
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)  # pyright: ignore[reportUnknownMemberType]
    rng = np.random.default_rng(args.seed)
    model, env_kwargs = load_training_model(args)
    inference = GNNInference(model, args.device)
    baseline = GNNInference(deepcopy(model), args.device) if args.eval_games else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    replay: deque[Sample] = deque(maxlen=args.replay_size)
    start_iteration = 0
    if args.resume:
        saved = cast(_Checkpoint, torch.load(args.resume, weights_only=True, map_location="cpu"))
        load_model_state(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        start_iteration = saved["iteration"]

    config = SearchConfig(
        args.simulations,
        args.root_actions,
        args.depth,
        args.gumbel_scale,
        root_only_checkpointing=args.root_only_checkpointing,
        root_batching=args.root_batching,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    batch_kwargs: _BatchOptions = {
        "max_batch": args.inference_batch,
        "batch_wait": args.batch_wait_ms / 1000,
    }

    def arena_predict(kind: str, observations: list[Observation]) -> Prediction:
        if kind == "baseline":
            assert baseline is not None
            return baseline("policy", observations)
        return inference(kind, observations)

    def evaluate_arena(prefix: str) -> dict[str, object]:
        eval_args = dict(env_kwargs, seed=args.seed + 1_000_000)
        eval_config = replace(config, gumbel_scale=0.0)
        results: dict[str, object] = {}
        for mode in ("policy", "search"):
            report(f"{prefix} arena {mode}: starting {args.eval_games} games")
            phase_start = perf_counter()

            def arena_progress(
                workers: int, graphs: int, *, phase: str = f"{prefix} arena {mode}", started: float = phase_start
            ) -> None:
                report(
                    f"{phase}: {graphs:,} graphs evaluated, {workers} active workers ({perf_counter() - started:.1f}s)"
                )

            with game_workers(
                eval_args, workers=min(args.workers, args.eval_games), max_moves=args.max_moves
            ) as actors:
                results[mode] = collect_games(
                    actors,
                    arena_predict,
                    eval_config,
                    games=args.eval_games,
                    mode=mode,
                    on_progress=arena_progress if interval else None,
                    progress_interval=interval,
                    **batch_kwargs,
                )
        return results

    actor_args = dict(env_kwargs, seed=args.seed + start_iteration * args.workers)
    end_iteration = start_iteration + args.iterations
    if args.resume:
        report(f"Resuming after iteration {start_iteration} from {args.resume}")
    report(f"Starting {args.workers} self-play workers")
    start = perf_counter()
    with game_workers(actor_args, workers=args.workers, max_moves=args.max_moves) as actors:

        def run_iteration(iteration: int, start: float) -> None:
            prefix = f"Iteration {iteration}/{end_iteration}"
            completed_games = 0
            report(f"{prefix} self-play: starting {args.games} games")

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
                profile=args.profile,
                on_game=record_game,
                on_progress=selfplay_progress if interval else None,
                progress_interval=interval,
                **batch_kwargs,
            )
            collection["seconds"] = perf_counter() - start
            if profile is not None:
                collection["inference_profile"] = asdict(profile)
            report(f"{prefix} learner: starting {args.updates} updates with {len(replay):,} replay positions")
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
                on_update=learner_progress if interval else None,
            )
            report(f"{prefix} saving checkpoints to {args.output_dir}")
            state = model.state_dict()
            atomic_save(state, args.output_dir / "latest.pt")
            atomic_save(
                {
                    "iteration": iteration,
                    "model": state,
                    "optimizer": optimizer.state_dict(),
                    "rng": rng.bit_generator.state,
                },
                args.output_dir / "trainer.pt",
            )
            metrics: dict[str, object] = {
                "iteration": iteration,
                "selfplay": collection,
                "learner": update,
                "replay_size": len(replay),
            }
            if baseline is not None:
                metrics["arena"] = evaluate_arena(prefix)
            print(json.dumps(metrics, sort_keys=True), flush=True)

        for iteration in range(start_iteration + 1, end_iteration + 1):
            run_iteration(iteration, start)
            start = perf_counter()


def main() -> None:
    """Parse and validate training options before starting self-play."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="v16 model and battle config JSON")
    parser.add_argument("--weights", type=Path, help="initial GNN state dict; omit for random initialization")
    parser.add_argument(
        "--resume", type=Path, help="trainer.pt with model, optimizer, and iteration (replay starts empty)"
    )
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=1, help="additional collect/learn iterations")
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
        "--root-only-checkpointing", action="store_true", help="save only the root and replay paths to expand the tree"
    )
    parser.add_argument("--depth", type=int, default=8, help="maximum actions from the root per simulation")
    parser.add_argument("--gumbel-scale", type=float, default=1.0)
    parser.add_argument("--max-moves", type=int, default=0, help="additional per-battle action cutoff; 0 disables it")
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--train-batch", type=int, default=32)
    parser.add_argument("--replay-size", type=int, default=8192, help="maximum stored positions")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--inference-batch", type=int, default=64, help="maximum graphs per shared forward")
    parser.add_argument("--batch-wait-ms", type=float, default=1.0)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--progress-interval", type=float, default=10.0, help="seconds between stderr updates; 0 disables them"
    )
    parser.add_argument("--profile", action="store_true", help="include self-play timing breakdowns in iteration JSON")
    parser.add_argument("--eval-games", type=int, default=0, help="even battle count per arena mode vs initial policy")
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--map", help="override the configured map")
    parser.add_argument("--seed", type=int, default=1)
    args = cast(_TrainingArgs, cast(object, parser.parse_args()))
    positive = (
        args.iterations,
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
    if (
        not all(isfinite(v) and v >= 0 for v in (args.batch_wait_ms, args.gumbel_scale, args.learning_rate))
        or not args.learning_rate
    ):
        parser.error("require finite nonnegative batch wait and Gumbel scale, and positive learning rate")
    if not isfinite(args.progress_interval) or args.progress_interval < 0:
        parser.error("progress-interval must be finite and nonnegative")
    train(args)


if __name__ == "__main__":
    main()
