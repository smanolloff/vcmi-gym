"""Generate two-sided VCMI games with frozen, centrally batched inference."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from multiprocessing.process import BaseProcess
from time import perf_counter
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from .inference import PipeEndpoint, Predict, serve_inference
from .rollouts import compare_rollouts
from .tree import REMAINING_VALUE_SCALE, LeafPrediction, SearchConfig, SearchProfile, player_value, tree_search

if TYPE_CHECKING:
    from typing import Protocol

    from vcmi_gym.envs.v16.battle_session import BattleDecision

    from ..gnn_model import Observation
    from .rollouts import RolloutConfig, RolloutPair
    from .tree import TreeResult, TreeSession

    class _GameSession[Checkpoint](TreeSession[BattleDecision, Checkpoint], Protocol):
        def reset(self) -> BattleDecision: ...


type _Position = tuple[Observation, int, NDArray[np.float32] | NDArray[np.float64], float]
type _WorkerSummary = tuple[dict[str, int | float], dict[str, int | float], TargetStats | None]


@dataclass(frozen=True)
class SearchMoves:
    """Slots in the observation's legal action order, not action IDs."""

    greedy: int
    played: int


@dataclass(frozen=True)
class Sample:
    """One training target for the acting player in a completed self-play game."""

    observation: Observation
    player: int
    policy: NDArray[np.float32] | NDArray[np.float64]
    value: float
    search_moves: SearchMoves | None = None
    rollout_pair: RolloutPair | None = None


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
    simulation_budget: int = 0
    root_comparisons: int = 0
    first_comparison_visits_sum: int = 0
    first_comparison_depth_sum: int = 0
    max_depth: int = 0
    efficiency_sum: float = 0.0


@dataclass
class TargetStats:
    """Agreement between root policy, played move, and stored training target."""

    positions: int = 0
    changed: int = 0
    target_top_is_played_on_changed: int = 0
    played_probability_sum: float = 0.0
    greedy_probability_sum: float = 0.0

    def record(self, found: TreeResult, policy: NDArray[np.float32]) -> None:
        """Count multi-action decisions and inspect the stored target on changed moves."""
        if policy.size == 1:
            return
        self.positions += 1
        greedy, played = found.greedy_slot, found.played_slot
        if greedy == played:
            return
        self.changed += 1
        self.target_top_is_played_on_changed += int(np.argmax(policy)) == played
        self.played_probability_sum += float(cast(np.float32, policy[played]))
        self.greedy_probability_sum += float(cast(np.float32, policy[greedy]))


def summarize_targets(workers: list[TargetStats]) -> dict[str, int | float]:
    """Pool counts across workers before computing rates and means."""
    positions = sum(s.positions for s in workers)
    changed = sum(s.changed for s in workers)
    result: dict[str, int | float] = {
        "multi_action_positions": positions,
        "changed_moves": changed,
        "target_top_matches_played_on_changed": sum(s.target_top_is_played_on_changed for s in workers),
    }
    if positions:
        result["changed_move_rate"] = changed / positions
    if changed:
        result["target_top_matches_played_rate_on_changed"] = result["target_top_matches_played_on_changed"] / changed
        result["mean_target_prob_played_on_changed"] = sum(s.played_probability_sum for s in workers) / changed
        result["mean_target_prob_greedy_on_changed"] = sum(s.greedy_probability_sum for s in workers) / changed
    return result


def army_efficiency(start: tuple[float, float], end: tuple[float, float]) -> float:
    """Score side 0 by net army value lost, in units of total starting army value."""
    loss0, loss1 = start[0] - end[0], start[1] - end[1]
    return max(-1.0, min(1.0, (loss1 - loss0) / 1000.0))


def label_game(trajectory: Iterable[_Position], side0_value: float, *, remaining: bool = False) -> list[Sample]:
    """Label each decision with its acting player's final score or remaining change."""
    scale = REMAINING_VALUE_SCALE if remaining else 1.0
    return [
        Sample(obs, player, policy, player_value((side0_value - (accrued if remaining else 0.0)) / scale, player))
        for obs, player, policy, accrued in trajectory
    ]


def play_games(conn: PipeEndpoint, env_kwargs: dict[str, object], max_moves: int) -> None:
    """Run successive batches in one VCMI instance, using parent-side inference."""
    from vcmi_gym.envs.v16.battle_session import BattleSession, FixedOpponentSession

    seed = env_kwargs["seed"]
    assert isinstance(seed, int), seed
    rng = np.random.default_rng(seed)

    if "opponent" in env_kwargs:
        fixed = FixedOpponentSession(**env_kwargs)
        run_batches(conn, fixed, rng, max_moves, native_opponent=True)
    else:
        session = BattleSession(controllers=None, **env_kwargs)
        run_batches(conn, session, rng, max_moves, native_opponent=False)
    # A worker owns native process-global VCMI state and threads.
    os._exit(0)


def run_batches[Checkpoint](
    conn: PipeEndpoint,
    session: _GameSession[Checkpoint],
    rng: np.random.Generator,
    max_moves: int,
    *,
    native_opponent: bool,
) -> None:
    """Serve successive game batches with one checkpointable session."""
    from vcmi_gym.envs.v16.pyconnector import COMBAT_RESULTS, MAX_ROUNDS
    from vcmi_gym.envs.v16.vcmi_env import Global, Player

    first_game = True

    def request(kind: str, observations: list[Observation]) -> list[object]:
        nonlocal inference_roundtrip_seconds, inference_requests
        started = perf_counter() if profile else 0.0
        conn.send((kind, observations))
        answers = cast(list[object], conn.recv())
        if profile:
            inference_roundtrip_seconds += perf_counter() - started
            inference_requests += 1
        return answers

    def evaluate_batch(observations: list[Observation]) -> list[LeafPrediction]:
        return cast("list[LeafPrediction]", request("policy_value", observations))

    def evaluate(obs: Observation) -> LeafPrediction:
        (prediction,) = evaluate_batch([obs])
        return prediction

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

    def army_values(decision: BattleDecision) -> tuple[float, float]:
        side0, side1 = Player.decode_many(decision.observation["nodes"]["Player"])
        assert (side0.BATTLE_SIDE, side1.BATTLE_SIDE) == (0, 1), (side0.BATTLE_SIDE, side1.BATTLE_SIDE)
        return side0.ARMY_VALUE_NOW_REL0, side1.ARMY_VALUE_NOW_REL0

    def efficiency(decision: BattleDecision) -> float:
        return army_efficiency(start_values, army_values(decision))

    def search_value(decision: BattleDecision, depth: int) -> float | None:
        winner, _ = result(decision, ply + depth)
        return None if winner is None else efficiency(decision)

    def greedy_action(decision: BattleDecision, kind: str) -> int:
        obs = decision.observation
        ids = obs["active_action_ids"]
        if ids.size == 1:
            return ids.item(0)
        (logits,) = cast(list[NDArray[np.float32]], request(kind, [obs]))
        return ids.item(np.argmax(logits))

    def rollout_greedy(decision: BattleDecision) -> int:
        return greedy_action(decision, "policy")

    def measure_override(greedy: int, action: int, player: int, options: RolloutConfig) -> RolloutPair:
        max_plies = options.max_plies
        teacher_action = None
        if options.compare_legacy or options.teacher_simulations:
            reference = (
                replace(config, q_min_span=0.0, legacy_root_schedule=True)
                if options.compare_legacy
                else replace(config, simulations=options.teacher_simulations)
            )
            teacher_action = tree_search(
                session, evaluate, search_value, None, reference, evaluate_batch=evaluate_batch, accrued_score=accrued
            ).action

        def finish(decision: BattleDecision, depth: int) -> tuple[float, bool, bool | None] | None:
            winner, cutoff = result(decision, ply + depth)
            if winner is None and depth < max_plies:
                return None
            incomplete = cutoff or winner is None
            return player_value(efficiency(decision), player), incomplete, None if incomplete else winner == player

        return compare_rollouts(
            session, greedy, action, rollout_greedy, finish, max_plies=max_plies, teacher_action=teacher_action
        )

    with conn:
        while True:
            try:
                config, mode, profile, target_diagnostics, record_moves, rollouts, game_index = cast(
                    "tuple[SearchConfig, str, bool, bool, bool, RolloutConfig | None, int | None]", conn.recv()
                )
            except EOFError:
                break

            remaining_value = config.value_target == "remaining"
            accrued = efficiency if remaining_value else None
            training = mode in ("selfplay", "value_warmup")
            stats = ActorStats()
            targets = TargetStats() if target_diagnostics else None
            search_profile = SearchProfile() if profile else None
            inference_roundtrip_seconds = 0.0
            inference_requests = 0
            while game_index is not None:
                decision = session.decision if first_game else session.reset()
                first_game = False
                start_values = army_values(decision)
                if training:
                    assert not native_opponent
                    candidate_side = None
                else:
                    candidate_side = decision.perspective if native_opponent else game_index % 2
                trajectory: list[_Position] = []
                moves: list[SearchMoves] | None = [] if record_moves else None
                pairs: dict[int, RolloutPair] = {}
                rollout_rng = None if rollouts is None else np.random.default_rng([rollouts.seed, game_index])
                ply = 0
                while True:
                    winner, cutoff = result(decision, ply)
                    if winner is not None:
                        break

                    obs, player = decision.observation, decision.player
                    assert player is not None, decision.id
                    action_ids: NDArray[np.int64] = obs["active_action_ids"]
                    if mode == "selfplay" or (mode == "search" and player == candidate_side):
                        found = tree_search(
                            session,
                            evaluate,
                            search_value,
                            rng,
                            config,
                            evaluate_batch=evaluate_batch,
                            profile=search_profile,
                            accrued_score=accrued,
                        )
                        action = found.action
                        stats.simulations += int(found.root_visits.sum())
                        if action_ids.size > 1:
                            stats.simulation_budget += config.simulations
                        if found.first_comparison_visits:
                            stats.root_comparisons += 1
                            stats.first_comparison_visits_sum += found.first_comparison_visits
                            stats.first_comparison_depth_sum += found.first_comparison_depth
                        stats.max_depth = max(stats.max_depth, found.depth_reached)
                        if mode == "selfplay":
                            assert np.array_equal(action_ids, found.action_ids), "Search target action order changed"
                            policy = found.action_weights.astype(np.float32)
                            if targets is not None:
                                targets.record(found, policy)
                            if moves is not None:
                                moves.append(SearchMoves(found.greedy_slot, found.played_slot))
                            if (
                                rollouts is not None
                                and rollout_rng is not None
                                and action_ids.size > 1
                                and (rollouts.compare_legacy or found.greedy_slot != found.played_slot)
                                and len(pairs) < rollouts.pairs_per_game
                                and rollout_rng.random() < rollouts.sample_rate
                            ):
                                pairs[ply] = measure_override(
                                    found.action_ids.item(found.greedy_slot), action, player, rollouts
                                )
                            trajectory.append((obs, player, policy, 0.0 if accrued is None else accrued(decision)))
                    elif mode == "value_warmup":
                        action = greedy_action(decision, "policy")
                        policy = np.equal(action_ids, action).astype(np.float32)
                        trajectory.append((obs, player, policy, 0.0 if accrued is None else accrued(decision)))
                    else:
                        kind = "policy" if player == candidate_side else "baseline"
                        action = greedy_action(decision, kind)

                    decision = session.step(session.decision.id, action)
                    ply += 1

                score = efficiency(decision)
                stats.efficiency_sum += player_value(score, 0 if candidate_side is None else candidate_side)
                stats.games += 1
                stats.moves += ply
                stats.draws += winner == -1
                stats.cutoffs += cutoff
                if training:
                    stats.wins += winner == 0
                    stats.losses += winner == 1
                    samples = label_game(trajectory, score, remaining=remaining_value)
                    if moves is not None:
                        samples = [
                            replace(sample, search_moves=move) for sample, move in zip(samples, moves, strict=True)
                        ]
                    for index, pair in pairs.items():
                        samples[index] = replace(samples[index], rollout_pair=pair)
                    conn.send(("game", samples))
                else:
                    stats.wins += winner == candidate_side
                    stats.losses += winner != -1 and winner != candidate_side
                    conn.send(("game", ()))
                game_index = cast(int | None, conn.recv())
            timings = (
                {}
                if search_profile is None
                else asdict(search_profile)
                | {
                    "inference_roundtrip_seconds": inference_roundtrip_seconds,
                    "inference_requests": inference_requests,
                }
            )
            conn.send(("done", (asdict(stats), timings, targets)))


@contextmanager
def game_workers(
    env_kwargs: dict[str, object], *, workers: int, max_moves: int
) -> Generator[dict[PipeEndpoint, BaseProcess]]:
    """Own one VCMI process per worker for the lifetime of the pool."""
    seed = env_kwargs["seed"]
    assert isinstance(seed, int), seed
    assert workers >= 1, workers
    shared_kwargs = {"opponent": "OTHER_ENV", **env_kwargs}
    del shared_kwargs["seed"]
    print(
        f"GAZ pool: starting {workers} VcmiEnv workers (seeds {seed} through {seed + workers - 1}) ",
        file=sys.stderr,
        flush=True,
    )
    # print(
    #     f"GAZ pool: starting {workers} VcmiEnv workers (seeds {seed} through {seed + workers - 1}) "
    #     f"with shared kwargs {shared_kwargs!r}",
    #     file=sys.stderr,
    #     flush=True,
    # )
    ctx = mp.get_context("spawn")
    actors: dict[PipeEndpoint, BaseProcess] = {}
    completed = False
    try:
        for i in range(workers):
            parent, child = ctx.Pipe()
            worker = ctx.Process(
                target=play_games,
                args=(child, dict(env_kwargs, seed=seed + i), max_moves),
                daemon=True,
            )
            with child:
                worker.start()
            actors[parent] = worker
        yield actors
        completed = True
    finally:
        for conn in actors:
            conn.close()
        failed: list[tuple[int | None, int | None]] = []
        for worker in actors.values():
            if completed:
                worker.join(timeout=5)
                if worker.exitcode != 0:
                    failed.append((worker.pid, worker.exitcode))
            if worker.is_alive():
                worker.terminate()
            worker.join()
        assert not failed, failed


def collect_games(
    actors: dict[PipeEndpoint, BaseProcess],
    predict: Predict,
    config: SearchConfig,
    *,
    games: int,
    max_batch: int,
    batch_wait: float,
    mode: str = "selfplay",
    on_game: Callable[[Iterable[Sample]], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    progress_interval: float = 10.0,
    profile: bool = False,
    target_diagnostics: bool = False,
    record_moves: bool = False,
    rollouts: RolloutConfig | None = None,
) -> dict[str, object]:
    """Run one batch, leaving the workers idle after their final summaries."""
    kinds = {
        "selfplay": ("policy_value",),
        "value_warmup": ("policy",),
        "policy": ("policy", "baseline"),
        "search": ("policy_value", "baseline"),
    }[mode]
    assert 1 <= len(actors) <= games, (len(actors), games)
    assert not (target_diagnostics or record_moves or rollouts is not None) or mode == "selfplay", mode
    if rollouts is not None:
        assert config.gumbel_scale == 0 and record_moves and on_game is not None, (config, record_moves)
        assert not (rollouts.compare_legacy and rollouts.teacher_simulations), rollouts
        kinds = (*kinds, "policy")
    pending = iter(range(games))
    # Arena modes use identical worker/side assignments for comparability.
    assignments = {
        conn: pending if mode in ("selfplay", "value_warmup") else iter(range(i, games, len(actors)))
        for i, conn in enumerate(actors)
    }

    def dispatch(conn: PipeEndpoint, samples: Iterable[Sample]) -> None:
        conn.send(next(assignments[conn], None))
        if on_game is not None:
            on_game(samples)

    for conn, assigned in assignments.items():
        conn.send((config, mode, profile, target_diagnostics, record_moves, rollouts, next(assigned)))
    summaries, inference = serve_inference(
        actors,
        predict,
        max_batch=max_batch,
        batch_wait=batch_wait,
        kinds=kinds,
        on_game=dispatch,
        on_progress=on_progress,
        progress_interval=progress_interval,
    )
    reports = cast(list[_WorkerSummary], summaries)
    counters = [counters for counters, _, _ in reports]
    stats: dict[str, object] = {
        key: (max if key == "max_depth" else sum)(s[key] for s in counters)
        for key in counters[0]
        if key not in ("efficiency_sum", "first_comparison_visits_sum", "first_comparison_depth_sum")
    }
    if compared := sum(s["root_comparisons"] for s in counters):
        stats["mean_visits_per_action_at_first_comparison"] = (
            sum(s["first_comparison_visits_sum"] for s in counters) / compared
        )
        stats["mean_max_depth_at_first_comparison"] = sum(s["first_comparison_depth_sum"] for s in counters) / compared
    assert stats["games"] == games, (stats["games"], games)
    stats["mean_efficiency"] = sum(s["efficiency_sum"] for s in counters) / games
    stats["inference"] = {kind: asdict(s) for kind, s in inference.items()}
    if profile:
        timings = [timings for _, timings, _ in reports]
        stats["worker_profile"] = {key: sum(s[key] for s in timings) for key in timings[0]}
    if target_diagnostics:
        targets = [target for _, _, target in reports if target is not None]
        assert len(targets) == len(reports), len(targets)
        stats["target_diagnostics"] = summarize_targets(targets)
    return stats
