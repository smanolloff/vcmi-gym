"""Train a v15 GNN with two-sided Gumbel AlphaZero self-play."""

import argparse
from collections import deque
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .actors import collect_games
from .inference import GNNInference
from .tree import SearchConfig


def load_training_model(args):
    import torch

    from vcmi_gym.envs.v15 import VcmiEnv

    if args.model == "dna":
        from rl.v15.dna_gnn import DNAModel as Model, ModelLoader
    else:
        from rl.v15.ppo_gnn import PPOModel as Model, ModelLoader

    config = json.loads(Path(args.config).read_text())
    train = config["train"]
    if "env_metas" in train:
        env_kwargs = dict(train["env_metas"][args.env_index]["kwargs"])
    else:
        assert args.env_index == 0, "--env-index requires train.env_metas"
        env_kwargs = dict(train["env"]["kwargs"])
    role = env_kwargs["role"]
    device = torch.device(args.device)
    if args.weights:
        loader = ModelLoader(args.device, role)
        loader.configure(args.config)
        loader.load(args.weights)
        model = loader.get_model()
        ignored = loader.ignored_edges if args.model == "ppo" else train["env"]["kwargs"]["ignored_edges"]
    else:
        ignored = env_kwargs["ignored_edges"]
        model = Model(VcmiEnv.node_types(), VcmiEnv.filtered_edge_types(ignored), config["model"], device)

    env_kwargs.pop("opponent", None)
    env_kwargs.update(ignored_edges=ignored, vcmi_stats_mode="disabled", render_each_step=False)
    if args.map:
        env_kwargs["mapname"] = args.map
    return model.eval(), env_kwargs


def model_inference(model, kind):
    policy, value = (model.model_policy, model.model_value) if kind == "dna" else (model.model, model.model)
    return GNNInference(policy, value, model.device)


def atomic_save(state, path):
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args):
    import torch

    from .learning import learn

    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, env_kwargs = load_training_model(args)
    inference = model_inference(model, args.model)
    baseline = model_inference(deepcopy(model), args.model) if args.eval_games else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    replay = deque(maxlen=args.replay_size)
    start_iteration = 0
    if args.resume:
        saved = torch.load(args.resume, weights_only=True, map_location="cpu")
        assert saved["model_kind"] == args.model, (saved["model_kind"], args.model)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        start_iteration = saved["iteration"]

    config = SearchConfig(args.simulations, args.root_actions, args.depth, args.gumbel_scale)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    batch_kwargs = dict(max_batch=args.inference_batch, batch_wait=args.batch_wait_ms / 1000,
                        max_moves=args.max_moves)

    def arena_predict(kind, observations):
        return baseline("policy", observations) if kind == "baseline" else inference(kind, observations)

    for iteration in range(start_iteration + 1, start_iteration + args.iterations + 1):
        start = perf_counter()
        actor_args = dict(env_kwargs, seed=args.seed + (iteration - 1) * args.workers)
        collection = collect_games(inference, actor_args, config, mode="selfplay", on_game=replay.extend,
                                   games=args.games, workers=args.workers, **batch_kwargs)
        collection["seconds"] = perf_counter() - start
        update = learn(model, inference, optimizer, replay, rng, updates=args.updates, batch_size=args.train_batch)
        state = model.state_dict()
        atomic_save(state, args.output_dir / "latest.pt")
        atomic_save(dict(iteration=iteration, model_kind=args.model, model=state, optimizer=optimizer.state_dict(),
                         rng=rng.bit_generator.state), args.output_dir / "trainer.pt")
        metrics = dict(iteration=iteration, selfplay=collection, learner=update, replay_size=len(replay))
        if baseline is not None:
            eval_args = dict(env_kwargs, seed=args.seed + 1_000_000)
            eval_config = replace(config, gumbel_scale=0.0)
            metrics["arena"] = {
                mode: collect_games(arena_predict, eval_args, eval_config, mode=mode,
                                    games=args.eval_games, workers=min(args.workers, args.eval_games), **batch_kwargs)
                for mode in ("policy", "search")
            }
        print(json.dumps(metrics, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="v15 model and battle config JSON")
    parser.add_argument("--weights", help="initial v15 PyTorch state dict; omit for random initialization")
    parser.add_argument("--resume", help="trainer.pt with model, optimizer, and iteration (replay starts empty)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("ppo", "dna"), default="ppo")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=1, help="additional collect/learn iterations")
    parser.add_argument("--games", type=int, default=4, help="self-play battles per iteration")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--root-actions", type=int, default=8)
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
    parser.add_argument("--eval-games", type=int, default=0, help="even battle count per arena mode vs initial policy")
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--map", help="override the configured map")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    positive = (args.iterations, args.workers, args.simulations, args.root_actions, args.depth, args.updates,
                args.train_batch, args.replay_size, args.inference_batch, args.torch_threads, args.seed)
    if min(positive) < 1 or args.games < args.workers:
        parser.error("counts and seed must be positive, with games >= workers")
    if min(args.max_moves, args.eval_games, args.env_index) < 0 or args.eval_games % 2:
        parser.error("max-moves and env-index must be nonnegative, and eval-games must be nonnegative and even")
    if not all(np.isfinite(v) and v >= 0 for v in (args.batch_wait_ms, args.gumbel_scale, args.learning_rate)) or not args.learning_rate:
        parser.error("require finite nonnegative batch wait and Gumbel scale, and positive learning rate")
    train(args)


if __name__ == "__main__":
    main()
