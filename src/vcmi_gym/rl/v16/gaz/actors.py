"""Generate two-sided VCMI games with frozen, centrally batched inference."""

import multiprocessing as mp
import os
from dataclasses import asdict, dataclass

import numpy as np

from .inference import serve_inference
from .tree import outcome_value, tree_search


@dataclass(frozen=True)
class Sample:
    observation: dict
    player: int
    policy: np.ndarray
    value: float


@dataclass
class ActorStats:
    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    cutoffs: int = 0
    moves: int = 0
    simulations: int = 0
    max_depth: int = 0


def label_game(trajectory, winner):
    return [Sample(obs, player, policy, outcome_value(winner, player)) for obs, player, policy in trajectory]


def play_games(conn, env_kwargs, indices, config, max_moves, mode):
    from vcmi_gym.envs.v16 import BattleSession
    from vcmi_gym.envs.v16.pyconnector import COMBAT_RESULTS, MAX_ROUNDS
    from vcmi_gym.envs.v16.vcmi_env import Global

    rng = np.random.default_rng(env_kwargs["seed"])
    session = BattleSession(**env_kwargs)
    stats = ActorStats()

    def request(kind, obs):
        conn.send((kind, [obs]))
        (answer,) = conn.recv()
        return answer

    def evaluate(obs):
        return request("policy_value", obs)

    def result(decision, ply):
        fields = Global.decode_one(decision.observation["nodes"]["Global"][0])
        if decision.terminal:
            winner = fields.BATTLE_WINNER
            if winner == COMBAT_RESULTS["DRAW"]:
                return -1, False
            assert winner in (0, 1), winner
            return winner, False
        if fields.BATTLE_ROUND >= MAX_ROUNDS or (max_moves and ply >= max_moves):
            return -1, True
        return None, False

    def search_outcome(decision, depth):
        return result(decision, ply + depth)[0]

    with conn:
        for game_number, game_index in enumerate(indices):
            decision = session.reset() if game_number else session.decision
            candidate_side = None if mode == "selfplay" else game_index % 2
            trajectory = []
            ply = 0
            while True:
                winner, cutoff = result(decision, ply)
                if winner is not None:
                    break

                obs, player = decision.observation, decision.player
                action_ids = obs["active_action_ids"]
                if mode == "selfplay" or (mode == "search" and player == candidate_side):
                    found = tree_search(session, evaluate, search_outcome, rng, config)
                    action = found.action
                    stats.simulations += int(found.root_visits.sum())
                    stats.max_depth = max(stats.max_depth, found.depth_reached)
                    if mode == "selfplay":
                        assert np.array_equal(action_ids, found.action_ids), "Search target action order changed"
                        trajectory.append((obs, player, found.action_weights.astype(np.float32)))
                elif action_ids.size == 1:
                    action = int(action_ids[0])
                else:
                    kind = "policy" if player == candidate_side else "baseline"
                    action = int(action_ids[np.argmax(request(kind, obs))])

                decision = session.step(session.decision.id, action)
                ply += 1

            stats.games += 1
            stats.moves += ply
            stats.draws += winner == -1
            stats.cutoffs += cutoff
            if mode == "selfplay":
                stats.wins += winner == 0
                stats.losses += winner == 1
                conn.send(("game", label_game(trajectory, winner)))
            else:
                stats.wins += winner == candidate_side
                stats.losses += winner != -1 and winner != candidate_side
        conn.send(("done", asdict(stats)))
    # A worker owns native process-global VCMI state and threads.
    os._exit(0)


def collect_games(
    predict, env_kwargs, config, *, games, workers, max_batch, batch_wait, max_moves, mode="selfplay", on_game=None
):
    assert 1 <= workers <= games, (workers, games)
    ctx = mp.get_context("spawn")
    actors = {}
    try:
        for i in range(workers):
            parent, child = ctx.Pipe()
            worker = ctx.Process(
                target=play_games,
                args=(
                    child,
                    dict(env_kwargs, seed=env_kwargs["seed"] + i),
                    range(i, games, workers),
                    config,
                    max_moves,
                    mode,
                ),
                daemon=True,
            )
            with child:
                worker.start()
            actors[parent] = worker
        kinds = {
            "selfplay": ("policy_value",),
            "policy": ("policy", "baseline"),
            "search": ("policy_value", "baseline"),
        }[mode]
        summaries, inference = serve_inference(
            actors, predict, max_batch=max_batch, batch_wait=batch_wait, kinds=kinds, on_game=on_game
        )
        for worker in actors.values():
            worker.join()
            assert worker.exitcode == 0, (worker.pid, worker.exitcode)
    finally:
        for conn, worker in actors.items():
            conn.close()
            if worker.is_alive():
                worker.terminate()
            worker.join()

    stats = {key: (max if key == "max_depth" else sum)(s[key] for s in summaries) for key in summaries[0]}
    stats["inference"] = {kind: asdict(s) for kind, s in inference.items()}
    return stats
