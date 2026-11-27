"""Benchmark the frozen v16 policy with and without checkpointed search."""

import argparse
import json
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .inference import GNNInference, serve_inference
from .search import search


@dataclass
class BattleStats:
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


def run_battles(conn, env_kwargs, episodes, mode, search_kwargs):
    from vcmi_gym.envs.v16.vcmi_env import VcmiEnv

    stats = BattleStats()
    rng = np.random.default_rng(env_kwargs["seed"])
    env = VcmiEnv(**env_kwargs)

    def predict(kind, observations):
        start = perf_counter()
        conn.send((kind, observations))
        result = conn.recv()
        if kind == "policy":
            stats.policy_wait_s += perf_counter() - start
        else:
            stats.value_wait_s += perf_counter() - start
        return result

    def predict_values(observations):
        return predict("value", observations)

    with conn:
        for episode in range(episodes):
            if episode:
                env.reset()
            while not (env.terminated or env.truncated):
                logits, = predict("policy", [env.obs])
                if mode == "policy":
                    action = int(env.obs["active_action_ids"][np.argmax(logits)])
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
            stats.wins += bool(info["is_success"])
            stats.truncations += env.truncated
            stats.episode_return += env.reward_total
        conn.send(("done", asdict(stats)))
    # The disposable worker owns VCMI's process-global state and native threads.
    os._exit(0)


def benchmark(predict, env_kwargs, *, mode, episodes, workers, max_batch, batch_wait, search_kwargs):
    ctx = mp.get_context("spawn")
    active = {}
    start = perf_counter()
    try:
        per_worker, extra = divmod(episodes, workers)
        for i in range(workers):
            parent, child = ctx.Pipe()
            worker = ctx.Process(
                target=run_battles,
                args=(child, dict(env_kwargs, seed=env_kwargs["seed"] + i),
                      per_worker + (i < extra), mode, search_kwargs),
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

    totals = {key: sum(s[key] for s in summaries) for key in summaries[0]}
    return dict(
        mode=mode,
        workers=workers,
        seconds=elapsed,
        **totals,
        win_rate=totals["wins"] / totals["episodes"],
        mean_return=totals["episode_return"] / totals["episodes"],
        decisions_per_second=totals["decisions"] / elapsed,
        inference={
            kind: dict(**asdict(stats), mean_graphs_per_batch=stats.graphs / stats.batches if stats.batches else 0.0)
            for kind, stats in inference.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="v16 training config JSON")
    parser.add_argument("--weights", required=True, help="v16 PyTorch state dict")
    parser.add_argument("--model", choices=("ppo", "dna"), default="ppo")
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
    args = parser.parse_args()
    if not (1 <= args.workers <= args.episodes and min(args.budget, args.max_batch, args.torch_threads) > 0):
        parser.error("require 1 <= workers <= episodes and positive budget, max-batch, and torch-threads")
    if args.seed <= 0 or args.env_index < 0 or not all(
        np.isfinite(v) and v >= 0 for v in (args.batch_wait_ms, args.gumbel_scale, args.q_scale)
    ):
        parser.error("require a positive seed, nonnegative env-index, and finite nonnegative batch wait and scales")
    if (args.opponent == "MMAI_MODEL") != bool(args.opponent_model):
        parser.error("--opponent MMAI_MODEL and --opponent-model must be used together")

    import torch
    if args.model == "dna":
        from rl.v15.dna_gnn import ModelLoader
    else:
        from rl.v15.ppo_gnn import ModelLoader

    torch.set_num_threads(args.torch_threads)
    with open(args.config) as f:
        train = json.load(f)["train"]
    if "env_metas" in train:
        env_kwargs = dict(train["env_metas"][args.env_index]["kwargs"])
    else:
        if args.env_index:
            parser.error("--env-index requires train.env_metas in the config")
        env_kwargs = dict(train["env"]["kwargs"])
    env_kwargs.update(seed=args.seed, opponent=args.opponent, opponent_model=args.opponent_model,
                      vcmi_stats_mode="disabled", render_each_step=False)
    if args.map:
        env_kwargs["mapname"] = args.map

    loader = ModelLoader(args.device, env_kwargs["role"])
    loader.configure(args.config)
    loader.load(args.weights)
    model = loader.get_model()
    if args.model == "dna":
        policy, value = model.model_policy, model.model_value
        model_edges = loader.config["train"]["env"]["kwargs"]["ignored_edges"]
    else:
        policy = value = model.model
        model_edges = loader.ignored_edges
    env_kwargs["ignored_edges"] = model_edges
    predict = GNNInference(policy, value, model.device)
    search_kwargs = dict(budget=args.budget, discount=train["gamma"],
                         gumbel_scale=args.gumbel_scale, q_scale=args.q_scale)
    modes = ("policy", "topk", "gumbel") if args.mode == "compare" else (args.mode,)
    for mode in modes:
        result = benchmark(predict, env_kwargs, mode=mode, episodes=args.episodes, workers=args.workers,
                           max_batch=args.max_batch, batch_wait=args.batch_wait_ms / 1000,
                           search_kwargs=search_kwargs)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
