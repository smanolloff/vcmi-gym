"""Generate two-sided VCMI games with frozen, centrally batched inference."""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from .inference import PipeEndpoint, Predict, serve_inference
from .tree import SearchConfig, outcome_value, tree_search

if TYPE_CHECKING:
    from vcmi_gym.envs.v16.battle_session import BattleDecision

    from ..gnn_model import Observation

type _Position = tuple[Observation, int, NDArray[np.float32] | NDArray[np.float64]]


@dataclass(frozen=True)
class Sample:
    """One training target for the acting player in a completed self-play game."""

    observation: Observation
    player: int
    policy: NDArray[np.float32] | NDArray[np.float64]
    value: float


@dataclass
class ActorStats:
    """Aggregate battle and search counters reported by one worker."""

    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    cutoffs: int = 0
    moves: int = 0
    simulations: int = 0
    max_depth: int = 0


def label_game(trajectory: Iterable[_Position], winner: int) -> list[Sample]:
    """Assign the same outcome to each position from its acting player's perspective."""
    return [Sample(obs, player, policy, outcome_value(winner, player)) for obs, player, policy in trajectory]


def play_games(
    conn: PipeEndpoint, env_kwargs: dict[str, object], indices: range, config: SearchConfig, max_moves: int, mode: str
) -> None:
    """Run a worker's battles, requesting network predictions from the parent process."""
    from vcmi_gym.envs.v16.battle_session import BattleSession
    from vcmi_gym.envs.v16.pyconnector import COMBAT_RESULTS, MAX_ROUNDS
    from vcmi_gym.envs.v16.vcmi_env import Global

    seed = env_kwargs["seed"]
    assert isinstance(seed, int), seed
    rng = np.random.default_rng(seed)
    session = BattleSession(controllers=None, **env_kwargs)
    stats = ActorStats()

    def request(kind: str, obs: Observation) -> object:
        conn.send((kind, [obs]))
        (answer,) = cast(list[object], conn.recv())
        return answer

    def evaluate(obs: Observation) -> tuple[NDArray[np.float32], np.float32]:
        return cast(tuple[NDArray[np.float32], np.float32], request("policy_value", obs))

    def result(decision: BattleDecision, ply: int) -> tuple[int | None, bool]:
        fields = Global.decode_one(cast(NDArray[np.float32], decision.observation["nodes"]["Global"][0]))
        if decision.terminal:
            winner = fields.BATTLE_WINNER
            if winner == COMBAT_RESULTS["DRAW"]:
                return -1, False
            assert winner in (0, 1), winner
            return winner, False
        if fields.BATTLE_ROUND >= MAX_ROUNDS or (max_moves and ply >= max_moves):
            return -1, True
        return None, False

    def search_outcome(decision: BattleDecision, depth: int) -> int | None:
        return result(decision, ply + depth)[0]

    with conn:
        for game_number, game_index in enumerate(indices):
            decision = session.reset() if game_number else session.decision
            candidate_side = None if mode == "selfplay" else game_index % 2
            trajectory: list[_Position] = []
            ply = 0
            while True:
                winner, cutoff = result(decision, ply)
                if winner is not None:
                    break

                obs, player = decision.observation, decision.player
                assert player is not None, decision.id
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
                    action = action_ids.item(0)
                else:
                    kind = "policy" if player == candidate_side else "baseline"
                    logits = cast(NDArray[np.float32], request(kind, obs))
                    action = action_ids.item(np.argmax(logits))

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
    predict: Predict,
    env_kwargs: dict[str, object],
    config: SearchConfig,
    *,
    games: int,
    workers: int,
    max_batch: int,
    batch_wait: float,
    max_moves: int,
    mode: str = "selfplay",
    on_game: Callable[[Iterable[Sample]], None] | None = None,
) -> dict[str, object]:
    """Collect complete battles from workers and summarize their inference usage."""
    seed = env_kwargs["seed"]
    assert isinstance(seed, int), seed
    assert 1 <= workers <= games, (workers, games)
    ctx = mp.get_context("spawn")
    actors: dict[PipeEndpoint, BaseProcess] = {}
    try:
        for i in range(workers):
            parent, child = ctx.Pipe()
            worker = ctx.Process(
                target=play_games,
                args=(
                    child,
                    dict(env_kwargs, seed=seed + i),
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

    counters = cast(list[dict[str, int]], summaries)
    stats: dict[str, object] = {
        key: (max if key == "max_depth" else sum)(s[key] for s in counters) for key in counters[0]
    }
    stats["inference"] = {kind: asdict(s) for kind, s in inference.items()}
    return stats
