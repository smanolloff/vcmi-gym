"""Benchmark the frozen v16 policy with and without checkpointed search."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass
from math import isfinite
from multiprocessing.process import BaseProcess
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from .inference import GNNInference, PipeEndpoint, Predict, serve_inference
from .model import load_model
from .search import search

if TYPE_CHECKING:
    from vcmi_gym.envs.v16.vcmi_env import BattleInfo

    from ..gnn_model import Observation


class _Args(Protocol):
    config: Path
    weights: Path
    device: str
    torch_threads: int
    mode: str
    episodes: int
    workers: int
    budget: int
    max_batch: int
    batch_wait_ms: float
    gumbel_scale: float
    q_scale: float
    seed: int
    env_index: int
    map: str | None
    opponent: str
    opponent_model: str | None


class _EnvConfig(TypedDict):
    kwargs: dict[str, object]


class _TrainConfig(TypedDict, total=False):
    env: _EnvConfig
    env_metas: list[_EnvConfig]
    gamma: float


class _Config(TypedDict):
    model: dict[str, object]
    train: _TrainConfig


class _SearchOptions(TypedDict):
    budget: int
    discount: float
    gumbel_scale: float
    q_scale: float


@dataclass
class BattleStats:
    """Counters and timings accumulated by one benchmark worker."""

    episodes: int = 0
    wins: int = 0
    truncations: int = 0
    decisions: int = 0
    branches: int = 0
    episode_return: float = 0.0
    policy_wait_s: float = 0.0
    value_wait_s: float = 0.0
    search_local_s: float = 0.0
    real_step_s: float = 0.0


def run_battles(
    conn: PipeEndpoint, env_kwargs: dict[str, object], episodes: int, mode: str, search_kwargs: _SearchOptions
) -> None:
    """Play a worker's episodes and send their counters to the parent."""
    from vcmi_gym.envs.v16.vcmi_env import VcmiEnv

    stats = BattleStats()
    seed = env_kwargs["seed"]
    assert isinstance(seed, int), seed
    rng = np.random.default_rng(seed)
    env = VcmiEnv(**env_kwargs)  # pyright: ignore[reportArgumentType]

    def predict(kind: str, observations: list[Observation]) -> list[object]:
        start = perf_counter()
        conn.send((kind, observations))
        result = cast(list[object], conn.recv())
        if kind == "policy":
            stats.policy_wait_s += perf_counter() - start
        else:
            stats.value_wait_s += perf_counter() - start
        return result

    def predict_values(observations: list[Observation]) -> list[float]:
        return cast(list[float], predict("value", observations))

    with conn:
        for episode in range(episodes):
            if episode:
                env.reset()
            info: BattleInfo | None = None
            while not (env.terminated or env.truncated):
                (raw_logits,) = predict("policy", [env.obs])
                logits = cast(NDArray[np.float32], raw_logits)
                if mode == "policy":
                    action = env.obs["active_action_ids"].item(np.argmax(logits))
                else:
                    start = perf_counter()
                    previous_wait = stats.value_wait_s
                    result = search(env, logits, predict_values, rng, topk=(mode == "topk"), **search_kwargs)
                    stats.search_local_s += perf_counter() - start - (stats.value_wait_s - previous_wait)
                    action = result.action
                    stats.branches += result.evaluated_actions

                start = perf_counter()
                _, _, _, _, info = env.step(action)
                stats.real_step_s += perf_counter() - start
                stats.decisions += 1

            stats.episodes += 1
            stats.wins += info is not None and bool(info["is_success"])
            stats.truncations += env.truncated
            stats.episode_return += env.reward_total
        conn.send(("done", asdict(stats)))
    # The disposable worker owns VCMI's process-global state and native threads.
    os._exit(0)


def benchmark(
    predict: Predict,
    env_kwargs: dict[str, object],
    *,
    mode: str,
    episodes: int,
    workers: int,
    max_batch: int,
    batch_wait: float,
    search_kwargs: _SearchOptions,
) -> dict[str, object]:
    """Run one benchmark mode and aggregate battle and inference results."""
    seed = env_kwargs["seed"]
    assert isinstance(seed, int), seed
    ctx = mp.get_context("spawn")
    active: dict[PipeEndpoint, BaseProcess] = {}
    start = perf_counter()
    try:
        per_worker, extra = divmod(episodes, workers)
        for i in range(workers):
            parent, child = ctx.Pipe()
            worker = ctx.Process(
                target=run_battles,
                args=(
                    child,
                    dict(env_kwargs, seed=seed + i),
                    per_worker + (i < extra),
                    mode,
                    search_kwargs,
                ),
                daemon=True,
            )
            with child:
                worker.start()
            active[parent] = worker

        summaries, inference = serve_inference(active, predict, max_batch=max_batch, batch_wait=batch_wait)
        elapsed = perf_counter() - start
        for worker in active.values():
            worker.join()
            assert worker.exitcode == 0, (worker.pid, worker.exitcode)
    finally:
        for conn, worker in active.items():
            conn.close()
            if worker.is_alive():
                worker.terminate()
            worker.join()

    counters = cast(list[dict[str, int | float]], summaries)
    totals = {key: sum(row[key] for row in counters) for key in counters[0]}
    return dict(
        mode=mode,
        workers=workers,
        seconds=elapsed,
        **totals,
        win_rate=totals["wins"] / totals["episodes"],
        mean_return=totals["episode_return"] / totals["episodes"],
        decisions_per_second=totals["decisions"] / elapsed,
        inference={
            kind: {
                **cast(dict[str, int | float], asdict(stats)),
                "mean_graphs_per_batch": stats.graphs / stats.batches if stats.batches else 0.0,
            }
            for kind, stats in inference.items()
        },
    )


def main() -> None:
    """Load the requested checkpoint and print one JSON result per mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="v16 training config JSON")
    parser.add_argument("--weights", type=Path, required=True, help="GNN state dict")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda or cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--mode", choices=("compare", "policy", "topk", "gumbel"), default="compare")
    parser.add_argument("--episodes", type=int, default=4, help="total battles per mode")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--batch-wait-ms", type=float, default=1.0)
    parser.add_argument("--gumbel-scale", type=float, default=1.0)
    parser.add_argument("--q-scale", type=float, default=5.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--env-index", type=int, default=0, help="training env_metas entry for battle/reward kwargs")
    parser.add_argument("--map", help="override the configured map")
    parser.add_argument("--opponent", choices=("BattleAI", "MMAI_MODEL"), default="BattleAI")
    parser.add_argument("--opponent-model", help="VCMI resource path for the ONNX opponent")
    args = cast(_Args, cast(object, parser.parse_args()))
    if not (1 <= args.workers <= args.episodes and min(args.budget, args.max_batch, args.torch_threads) > 0):
        parser.error("require 1 <= workers <= episodes and positive budget, max-batch, and torch-threads")
    if (
        args.seed <= 0
        or args.env_index < 0
        or not all(isfinite(v) and v >= 0 for v in (args.batch_wait_ms, args.gumbel_scale, args.q_scale))
    ):
        parser.error("require a positive seed, nonnegative env-index, and finite nonnegative batch wait and scales")
    if (args.opponent == "MMAI_MODEL") != bool(args.opponent_model):
        parser.error("--opponent MMAI_MODEL and --opponent-model must be used together")

    import torch

    torch.set_num_threads(args.torch_threads)
    config = cast(_Config, json.loads(args.config.read_text()))
    train = config["train"]
    if "env_metas" in train:
        env_kwargs = dict(train["env_metas"][args.env_index]["kwargs"])
    else:
        if args.env_index:
            parser.error("--env-index requires train.env_metas in the config")
        assert "env" in train, "Expected train.env or train.env_metas in the config"
        env_kwargs = dict(train["env"]["kwargs"])
    env_kwargs.update(
        seed=args.seed,
        opponent=args.opponent,
        opponent_model=args.opponent_model,
        vcmi_stats_mode="disabled",
        render_each_step=False,
    )
    if args.map:
        env_kwargs["mapname"] = args.map

    ignored_edges = cast(list[list[str]], env_kwargs["ignored_edges"])
    model = load_model(config["model"], ignored_edges, args.device, args.weights)
    predict = GNNInference(model, args.device)
    assert "gamma" in train, "Expected train.gamma in the config"
    search_kwargs: _SearchOptions = {
        "budget": args.budget,
        "discount": train["gamma"],
        "gumbel_scale": args.gumbel_scale,
        "q_scale": args.q_scale,
    }
    modes = ("policy", "topk", "gumbel") if args.mode == "compare" else (args.mode,)
    for mode in modes:
        result = benchmark(
            predict,
            env_kwargs,
            mode=mode,
            episodes=args.episodes,
            workers=args.workers,
            max_batch=args.max_batch,
            batch_wait=args.batch_wait_ms / 1000,
            search_kwargs=search_kwargs,
        )
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
