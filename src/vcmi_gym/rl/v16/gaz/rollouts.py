"""Paired counterfactual continuations from a checkpointed search root."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Callable

    from .tree import Decision, TreeSession


@dataclass(frozen=True)
class RolloutConfig:
    """Sampling and cost limits for paired continuations."""

    pairs_per_game: int
    sample_rate: float
    max_plies: int
    seed: int
    teacher_simulations: int = 0
    compare_legacy: bool = False


@dataclass(frozen=True)
class Branch:
    """Result from the root actor's perspective after one forced move and greedy play."""

    efficiency: float
    cutoff: bool
    plies: int
    won: bool | None = None


@dataclass(frozen=True)
class TeacherBranch:
    """The higher-budget teacher's chosen action and its continuation."""

    action: int
    outcome: Branch


@dataclass(frozen=True)
class RolloutPair:
    """Greedy, search, and optional higher-budget continuations from the same root."""

    greedy: Branch
    search: Branch
    teacher: TeacherBranch | None = None


def compare_rollouts[DecisionT: Decision, Checkpoint](
    session: TreeSession[DecisionT, Checkpoint],
    greedy: int,
    search: int,
    choose: Callable[[DecisionT], int],
    finish: Callable[[DecisionT, int], tuple[float, bool, bool | None] | None],
    *,
    max_plies: int,
    teacher_action: int | None = None,
) -> RolloutPair:
    """Force each root action, play greedily, then restore the real battle."""
    assert max_plies >= 1, max_plies
    root = session.decision
    checkpoint = session.checkpoint()

    def play(action: int) -> Branch:
        for depth in range(1, max_plies + 1):
            decision = session.step(session.decision.id, action)
            result = finish(decision, depth)
            if result is not None:
                score, cutoff, won = result
                return Branch(score, cutoff, depth, won)
            assert depth < max_plies, (depth, max_plies)
            action = choose(decision)
        raise AssertionError(max_plies)

    try:
        greedy_result = play(greedy)
        search_result = greedy_result
        if search != greedy:
            session.restore(checkpoint)
            search_result = play(search)
        teacher = None
        if teacher_action is not None:
            if teacher_action == greedy:
                outcome = greedy_result
            elif teacher_action == search:
                outcome = search_result
            else:
                session.restore(checkpoint)
                outcome = play(teacher_action)
            teacher = TeacherBranch(teacher_action, outcome)
    finally:
        restored = session.end_search(checkpoint)
    assert restored.player == root.player, (restored.player, root.player)
    root_ids = cast(NDArray[np.int64], root.observation["active_action_ids"])
    restored_ids = cast(NDArray[np.int64], restored.observation["active_action_ids"])
    assert np.array_equal(restored_ids, root_ids), root.id
    return RolloutPair(greedy_result, search_result, teacher)


def complete_deltas(pairs: list[RolloutPair]) -> list[float]:
    """Return search-minus-greedy efficiency for pairs with two complete branches."""
    return [
        pair.search.efficiency - pair.greedy.efficiency
        for pair in pairs
        if not (pair.greedy.cutoff or pair.search.cutoff)
    ]


def battle_bootstrap(battles: list[list[RolloutPair]]) -> dict[str, int | list[float]]:
    """Estimate uncertainty of the pair-weighted mean by resampling whole battles."""
    complete = [deltas for pairs in battles if (deltas := complete_deltas(pairs))]
    result: dict[str, int | list[float]] = {"battles_with_complete_pairs": len(complete)}
    if len(complete) >= 2:
        totals = np.array([sum(deltas) for deltas in complete], dtype=np.float64)
        counts = np.array([len(deltas) for deltas in complete], dtype=np.int64)
        indices = np.random.default_rng(1).integers(len(complete), size=(10000, len(complete)))
        means = totals[indices].sum(axis=1) / counts[indices].sum(axis=1)
        bounds = np.quantile(means, [0.025, 0.975])
        result["battle_bootstrap_95_interval"] = [float(bounds.item(0)), float(bounds.item(1))]
    return result


def summarize_rollouts(pairs: list[RolloutPair]) -> dict[str, int | float]:
    """Summarize paired efficiency deltas, excluding pairs with either branch capped."""
    deltas = complete_deltas(pairs)
    summary: dict[str, int | float] = {
        "pairs": len(pairs),
        "complete_pairs": len(deltas),
        "greedy_cutoffs": sum(pair.greedy.cutoff for pair in pairs),
        "search_cutoffs": sum(pair.search.cutoff for pair in pairs),
        "rollout_plies": sum(pair.greedy.plies + pair.search.plies for pair in pairs),
    }
    if deltas:
        summary.update(
            mean_search_minus_greedy=sum(deltas) / len(deltas),
            search_better=sum(delta > 1e-9 for delta in deltas),
            greedy_better=sum(delta < -1e-9 for delta in deltas),
            ties=sum(abs(delta) <= 1e-9 for delta in deltas),
            search_better_by_at_least_0_01=sum(delta >= 0.01 for delta in deltas),
            greedy_better_by_at_least_0_01=sum(delta <= -0.01 for delta in deltas),
        )
    win_pairs = [
        (pair.greedy.won, pair.search.won)
        for pair in pairs
        if not (pair.greedy.cutoff or pair.search.cutoff)
        and pair.greedy.won is not None
        and pair.search.won is not None
    ]
    if win_pairs:
        greedy_wins = sum(greedy for greedy, _ in win_pairs)
        search_wins = sum(search for _, search in win_pairs)
        summary.update(
            pairs_with_winner_data=len(win_pairs),
            greedy_wins=greedy_wins,
            search_wins=search_wins,
            mean_search_minus_greedy_win_rate=(search_wins - greedy_wins) / len(win_pairs),
        )
    return summary


def summarize_teacher(battles: list[list[RolloutPair]], *, against_greedy: bool) -> dict[str, object]:
    """Compare the higher-budget action with one reference on the same roots."""
    matched = [
        [
            RolloutPair(pair.greedy if against_greedy else pair.search, teacher.outcome)
            for pair in battle
            if (teacher := pair.teacher) is not None
        ]
        for battle in battles
    ]
    summary = summarize_rollouts([pair for battle in matched for pair in battle])
    return {
        "pairs": summary["pairs"],
        "complete_pairs": summary["complete_pairs"],
        **battle_bootstrap(matched),
        **(
            {
                "pairs_with_winner_data": summary["pairs_with_winner_data"],
                "mean_teacher_minus_reference_win_rate": summary["mean_search_minus_greedy_win_rate"],
            }
            if "pairs_with_winner_data" in summary
            else {}
        ),
        **(
            {
                "mean_teacher_minus_reference": summary["mean_search_minus_greedy"],
                "teacher_better_by_at_least_0_01": summary["search_better_by_at_least_0_01"],
                "reference_better_by_at_least_0_01": summary["greedy_better_by_at_least_0_01"],
            }
            if summary["complete_pairs"]
            else {}
        ),
    }
