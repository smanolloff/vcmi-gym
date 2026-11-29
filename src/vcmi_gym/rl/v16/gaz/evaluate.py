"""Evaluate a frozen v16 checkpoint with greedy policy or full tree search."""

from __future__ import annotations

import argparse
import json
import sys
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, cast

from .actors import collect_games, game_workers
from .inference import GNNInference, Predict, Prediction
from .model import load_config, load_model
from .tree import SearchConfig

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..gnn_model import Observation
    from .actors import Sample


class _Args(Protocol):
    config: Path
    weights: Path
    baseline_weights: Path | None
    mode: str
    device: str
    torch_threads: int
    games: int
    workers: int
    simulations: int
    root_actions: int
    depth: int
    root_only_checkpointing: bool
    max_moves: int
    inference_batch: int
    batch_wait_ms: float
    progress_interval: float
    seed: int
    env_index: int
    map: str | None
    mirror_armies: bool | None


def run_match(
    args: _Args,
    env_kwargs: dict[str, object],
    predict: Predict,
    config: SearchConfig,
    mode: str,
    *,
    games: int,
    role: str | None = None,
) -> dict[str, object]:
    """Start a fresh fixed-assignment worker pool for one mode and role."""
    label = f"{mode} ({role})" if role else mode
    started = perf_counter()
    completed = 0

    def on_game(_samples: Iterable[Sample]) -> None:
        nonlocal completed
        completed += 1

    def progress(workers: int, graphs: int) -> None:
        elapsed = perf_counter() - started
        print(
            f"{label}: {completed}/{games} games complete, {graphs:,} graphs, "
            f"{workers} active workers ({elapsed:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

    if args.progress_interval:
        print(f"{label}: starting {games} games", file=sys.stderr, flush=True)
    battle_kwargs = dict(env_kwargs, seed=args.seed)
    if role:
        battle_kwargs.update(role=role, opponent="BattleAI", opponent_model=None)
    with game_workers(battle_kwargs, workers=min(args.workers, games), max_moves=args.max_moves) as actors:
        stats = collect_games(
            actors,
            predict,
            config,
            games=games,
            mode="policy" if mode == "greedy" else "search",
            max_batch=args.inference_batch,
            batch_wait=args.batch_wait_ms / 1000,
            on_game=on_game,
            on_progress=progress if args.progress_interval else None,
            progress_interval=args.progress_interval,
        )
    stats["seconds"] = perf_counter() - started
    stats["win_rate"] = cast(int, stats["wins"]) / games
    return stats


def evaluate(args: _Args) -> None:
    """Evaluate one checkpoint against BattleAI or a frozen greedy neural policy."""
    import torch

    torch.set_num_threads(args.torch_threads)
    model_config, env_kwargs = load_config(args.config, args.env_index, args.map)
    if args.mirror_armies is not None:
        env_kwargs["mirror_armies"] = args.mirror_armies
    ignored_edges = cast(list[list[str]], env_kwargs["ignored_edges"])
    candidate = GNNInference(load_model(model_config, ignored_edges, args.device, args.weights), args.device)
    baseline = (
        GNNInference(load_model(model_config, ignored_edges, args.device, args.baseline_weights), args.device)
        if args.baseline_weights is not None
        else None
    )

    def predict(kind: str, observations: list[Observation]) -> Prediction:
        if kind == "baseline":
            assert baseline is not None
            return baseline("policy", observations)
        return candidate(kind, observations)

    search = SearchConfig(
        args.simulations,
        args.root_actions,
        args.depth,
        gumbel_scale=0.0,
        root_only_checkpointing=args.root_only_checkpointing,
    )
    modes = ("greedy", "search") if args.mode == "compare" else (args.mode,)
    for mode in modes:
        if baseline is not None:
            stats = run_match(args, env_kwargs, predict, search, mode, games=args.games)
        else:
            by_side = {
                role: run_match(args, env_kwargs, predict, search, mode, games=args.games // 2, role=role)
                for role in ("attacker", "defender")
            }
            stats = dict[str, object](
                (key, sum(cast(int, side[key]) for side in by_side.values()))
                for key in ("games", "wins", "losses", "draws", "cutoffs", "moves", "simulations")
            )
            stats.update(
                win_rate=cast(int, stats["wins"]) / args.games,
                mean_efficiency=sum(cast(float, side["mean_efficiency"]) for side in by_side.values()) / 2,
                max_depth=max(cast(int, side["max_depth"]) for side in by_side.values()),
                seconds=sum(cast(float, side["seconds"]) for side in by_side.values()),
                by_side=by_side,
            )
        stats.update(
            mode=mode,
            weights=str(args.weights),
            opponent=str(args.baseline_weights) if baseline is not None else "BattleAI",
            seed=args.seed,
            mirror_armies=env_kwargs.get("mirror_armies", False),
        )
        print(json.dumps(stats, sort_keys=True), flush=True)


def main() -> None:
    """Parse fixed-checkpoint evaluation options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="model and battle configuration JSON")
    parser.add_argument("--weights", type=Path, required=True, help="frozen GNN weights, e.g. latest.pt")
    parser.add_argument("--baseline-weights", type=Path, help="use a frozen greedy neural opponent instead of BattleAI")
    parser.add_argument("--mode", choices=("greedy", "search", "compare"), default="compare")
    parser.add_argument("--games", type=int, default=12, help="even battle count per mode, split evenly between sides")
    parser.add_argument("--workers", type=int, default=4, help="maximum parallel battles")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--root-actions", type=int, default=8)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--root-only-checkpointing", action="store_true")
    parser.add_argument("--max-moves", type=int, default=0, help="decision cutoff; 0 disables it")
    parser.add_argument("--inference-batch", type=int, default=64)
    parser.add_argument("--batch-wait-ms", type=float, default=1.0)
    parser.add_argument(
        "--progress-interval", type=float, default=10.0, help="seconds between updates; 0 disables them"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--map", help="override the configured map")
    parser.add_argument(
        "--mirror-armies",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override the config's mirror_armies",
    )
    args = cast(_Args, cast(object, parser.parse_args()))
    counts = (
        args.workers,
        args.torch_threads,
        args.simulations,
        args.root_actions,
        args.depth,
        args.inference_batch,
        args.seed,
    )
    if min(counts) < 1 or args.games < 2 or args.games % 2 or args.workers > args.games:
        parser.error("require positive counts and seed, and an even game count >= workers")
    if min(args.max_moves, args.env_index) < 0 or not all(
        isfinite(v) and v >= 0 for v in (args.batch_wait_ms, args.progress_interval)
    ):
        parser.error("env-index, max-moves, batch wait, and progress interval must be nonnegative and finite")
    evaluate(args)


if __name__ == "__main__":
    main()
