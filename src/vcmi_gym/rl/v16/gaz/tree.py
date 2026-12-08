"""Gumbel AlphaZero search over deterministic, rewindable battle decisions."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import pairwise
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol, SupportsFloat, cast

import numpy as np
from numpy.typing import NDArray

from .search import GumbelRNG, softmax

if TYPE_CHECKING:
    from ..gnn_model import Observation

type LeafPrediction = tuple[NDArray[np.float32] | NDArray[np.float64], SupportsFloat]
type Evaluate = Callable[[Observation], LeafPrediction]
type EvaluateBatch = Callable[[list[Observation]], list[LeafPrediction]]
type ValueTarget = Literal["absolute", "remaining"]

DEFAULT_Q_MIN_SPAN = 0.1
# The difference between two clipped efficiency scores is in [-2, 2].
REMAINING_VALUE_SCALE = 2.0


class Decision(Protocol):
    """The information search needs from each published decision."""

    @property
    def id(self) -> int:
        """Return the ID required to apply an action."""
        ...

    @property
    def player(self) -> int | None:
        """Return the acting player, if the battle is still in progress."""
        ...

    @property
    def observation(self) -> Observation:
        """Return the graph for this decision."""
        ...


class TreeSession[DecisionT: Decision, Checkpoint](Protocol):
    """A battle that can be rewound while exploring hypothetical moves."""

    @property
    def decision(self) -> DecisionT:
        """Return the currently published decision."""
        ...

    def step(self, decision_id: int, action: int, /) -> DecisionT:
        """Apply an action to the current decision."""
        ...

    def checkpoint(self) -> Checkpoint:
        """Save the current decision, including within an active search."""
        ...

    def restore(self, checkpoint: Checkpoint, /) -> DecisionT:
        """Rewind and return the newly published decision."""
        ...

    def end_search(self, checkpoint: Checkpoint, /) -> DecisionT:
        """Rewind to the real battle and release the checkpoint."""
        ...


@dataclass(frozen=True)
class SearchConfig:
    """Simulation budget, depth limit, and policy-improvement scales."""

    simulations: int = 16
    max_considered_actions: int = 8
    max_depth: int = 8
    gumbel_scale: float = 1.0
    c_visit: float = 50.0
    c_scale: float = 0.1
    root_only_checkpointing: bool = False
    root_batching: bool = True
    q_min_span: float = DEFAULT_Q_MIN_SPAN
    value_target: ValueTarget = "absolute"
    legacy_root_schedule: bool = False


@dataclass
class SearchProfile:
    """Worker wall time spent in speculative simulator calls."""

    checkpoints: int = 0
    checkpoint_seconds: float = 0.0
    restores: int = 0
    restore_seconds: float = 0.0
    speculative_steps: int = 0
    replayed_steps: int = 0
    speculative_step_seconds: float = 0.0


@dataclass
class Node[Checkpoint]:
    """An evaluated decision and statistics for its outgoing actions."""

    player: int
    action_ids: NDArray[np.int64]
    logits: NDArray[np.float64]
    value: float
    visits: NDArray[np.int64]
    value_sums: NDArray[np.float64]
    checkpoint: Checkpoint | None
    accrued_score: float
    children: dict[int, Node[Checkpoint] | float] = field(default_factory=dict)


@dataclass(frozen=True)
class TreeResult:
    """The selected root action, policy target, and search statistics."""

    action: int
    action_ids: NDArray[np.int64]
    action_weights: NDArray[np.float64]
    root_visits: NDArray[np.int64]
    depth_reached: int
    greedy_slot: int
    played_slot: int
    first_comparison_visits: int = 0
    first_comparison_depth: int = 0


def player_value(side0_value: float, player: int) -> float:
    """Convert a zero-sum value from side 0 to the given player's perspective."""
    assert player in (0, 1), player
    return side0_value if player == 0 else -side0_value


def make_node[DecisionT: Decision, Checkpoint](
    decision: DecisionT,
    prediction: LeafPrediction,
    checkpoint: Checkpoint | None,
    accrued_score: Callable[[DecisionT], float] | None = None,
) -> Node[Checkpoint]:
    """Allocate edge statistics for an evaluated decision."""
    action_ids = cast(NDArray[np.int64], decision.observation["active_action_ids"])
    player = decision.player
    assert player is not None and player in (0, 1) and action_ids.size, (player, action_ids)
    raw_logits, raw_value = prediction
    logits = np.asarray(raw_logits, dtype=np.float64)
    value = float(raw_value)
    assert logits.shape == action_ids.shape and np.isfinite(logits).all(), (logits, action_ids)
    assert -1 <= value <= 1, value
    score = 0.0 if accrued_score is None else accrued_score(decision)
    assert -1 <= score <= 1, score
    return Node(
        player,
        action_ids.copy(),
        logits,
        value if accrued_score is None else value * REMAINING_VALUE_SCALE,
        np.zeros(logits.size, dtype=np.int64),
        np.zeros(logits.size),
        checkpoint,
        score,
    )


def improved_logits[Checkpoint](node: Node[Checkpoint], config: SearchConfig) -> NDArray[np.float64]:
    """Add a visit-scaled completed-Q bonus to the prior policy."""
    visited = node.visits > 0
    if not visited.any():
        return node.logits
    q = node.value_sums[visited] / node.visits[visited]
    prior_mean = softmax(node.logits[visited]) @ q
    total = node.visits.sum()
    mixed_value = (node.value + total * prior_mean) / (1 + total)
    completed = np.full_like(node.logits, mixed_value)
    completed[visited] = q
    span = max(config.q_min_span, float(np.ptp(completed)))
    if span == 0:
        return node.logits
    scale = (config.c_visit + node.visits.max()) * config.c_scale
    return node.logits + scale * (completed - completed.min()) / span


def interior_action[Checkpoint](node: Node[Checkpoint], config: SearchConfig) -> int:
    """Select the edge furthest below its improved policy allocation."""
    # Deterministic allocation toward the improved policy, without interior noise.
    residual = softmax(improved_logits(node, config)) - node.visits / (1 + node.visits.sum())
    return int(np.argmax(residual))


def capture[DecisionT: Decision, Checkpoint](
    session: TreeSession[DecisionT, Checkpoint], profile: SearchProfile | None
) -> Checkpoint:
    """Capture a decision checkpoint and optionally record the cost."""
    started = perf_counter() if profile is not None else 0.0
    checkpoint = session.checkpoint()
    if profile is not None:
        profile.checkpoint_seconds += perf_counter() - started
        profile.checkpoints += 1
    return checkpoint


def assert_restored[Checkpoint](
    decision: Decision, node: Node[Checkpoint], replay_path: list[int] | None = None
) -> None:
    """Check that a restored or replayed decision still addresses the saved action slots."""
    ids = cast(NDArray[np.int64], decision.observation["active_action_ids"])
    assert decision.player == node.player and np.array_equal(ids, node.action_ids), (
        "Restored checkpoint changed the player or legal actions"
        if replay_path is None
        else f"Replayed tree path {replay_path} changed the player or legal actions",
        decision.player,
        node.player,
        ids,
        node.action_ids,
    )


def speculative_step[DecisionT: Decision, Checkpoint](
    session: TreeSession[DecisionT, Checkpoint], decision: DecisionT, action: int, profile: SearchProfile | None
) -> DecisionT:
    """Execute one simulated action and optionally record its cost."""
    started = perf_counter() if profile is not None else 0.0
    result = session.step(decision.id, action)
    if profile is not None:
        profile.speculative_step_seconds += perf_counter() - started
        profile.speculative_steps += 1
    return result


def expansion_parent[DecisionT: Decision, Checkpoint](
    session: TreeSession[DecisionT, Checkpoint],
    current: Node[Checkpoint] | None,
    path: list[tuple[Node[Checkpoint], int]],
    config: SearchConfig,
    profile: SearchProfile | None,
) -> DecisionT:
    """Reach the next unexplored edge, optionally replaying its prefix from the root."""
    parent, _ = path[-1]
    if current is parent:
        return session.decision
    saved, _ = path[0] if config.root_only_checkpointing else path[-1]
    if current is saved:
        decision = session.decision
    else:
        checkpoint = saved.checkpoint
        assert checkpoint is not None, "Missing checkpoint for expansion"
        started = perf_counter() if profile is not None else 0.0
        decision = session.restore(checkpoint)
        if profile is not None:
            profile.restore_seconds += perf_counter() - started
            profile.restores += 1
        assert_restored(decision, saved)
    if config.root_only_checkpointing:
        actions: list[int] = []
        for (node, slot), (expected, _) in pairwise(path):
            action = node.action_ids.item(slot)
            actions.append(action)
            decision = speculative_step(session, decision, action, profile)
            if profile is not None:
                profile.replayed_steps += 1
            assert_restored(decision, expected, actions)
    return decision


def expand_leaf[DecisionT: Decision, Checkpoint](
    session: TreeSession[DecisionT, Checkpoint],
    current: Node[Checkpoint] | None,
    path: list[tuple[Node[Checkpoint], int]],
    terminal_value: Callable[[DecisionT, int], float | None],
    config: SearchConfig,
    profile: SearchProfile | None,
) -> tuple[DecisionT, Checkpoint | None] | float:
    """Simulate an unexplored edge and save a playable leaf before moving on."""
    node, slot = path[-1]
    decision = expansion_parent(session, current, path, config, profile)
    decision = speculative_step(session, decision, node.action_ids.item(slot), profile)
    score = terminal_value(decision, len(path))
    if score is not None:
        assert -1 <= score <= 1, score
        return score
    checkpoint = (
        capture(session, profile) if not config.root_only_checkpointing and len(path) < config.max_depth else None
    )
    return decision, checkpoint


def backup[Checkpoint](path: list[tuple[Node[Checkpoint], int]], leaf: Node[Checkpoint] | float) -> None:
    """Back up the leaf score minus the change already accrued at each parent."""
    # With discount 1, adding each intervening edge delta telescopes to these two offsets.
    score = leaf.accrued_score + player_value(leaf.value, leaf.player) if isinstance(leaf, Node) else leaf
    for node, slot in path:
        node.visits[slot] += 1
        node.value_sums[slot] += player_value(score - node.accrued_score, node.player)


def expand_root_wave[DecisionT: Decision, Checkpoint](
    session: TreeSession[DecisionT, Checkpoint],
    root: Node[Checkpoint],
    candidates: NDArray[np.intp],
    evaluate_batch: EvaluateBatch,
    terminal_value: Callable[[DecisionT, int], float | None],
    config: SearchConfig,
    profile: SearchProfile | None,
    accrued_score: Callable[[DecisionT], float] | None = None,
) -> Node[Checkpoint] | None:
    """Evaluate each independent root child once before successive halving compares them."""
    pending: list[tuple[int, DecisionT, Checkpoint | None]] = []
    current: Node[Checkpoint] | None = root
    for index in cast(Iterable[np.intp], candidates):
        slot = int(index)
        leaf = expand_leaf(session, current, [(root, slot)], terminal_value, config, profile)
        current = None
        if isinstance(leaf, tuple):
            decision, checkpoint = leaf
            pending.append((slot, decision, checkpoint))
        else:
            root.children[slot] = leaf
            backup([(root, slot)], leaf)
    if pending:
        predictions = evaluate_batch([decision.observation for _, decision, _ in pending])
        for (slot, decision, checkpoint), prediction in zip(pending, predictions, strict=True):
            child = make_node(decision, prediction, checkpoint, accrued_score)
            root.children[slot] = child
            backup([(root, slot)], child)
    last = root.children[candidates.item(-1)]
    return last if isinstance(last, Node) else None


def simulate[DecisionT: Decision, Checkpoint](
    session: TreeSession[DecisionT, Checkpoint],
    current: Node[Checkpoint] | None,
    node: Node[Checkpoint],
    slot: int,
    evaluate: Evaluate,
    terminal_value: Callable[[DecisionT, int], float | None],
    config: SearchConfig,
    profile: SearchProfile | None = None,
    accrued_score: Callable[[DecisionT], float] | None = None,
) -> tuple[int, Node[Checkpoint] | None]:
    """Traverse cached edges and expand at most one new edge per simulation."""
    path: list[tuple[Node[Checkpoint], int]] = []
    while True:
        path.append((node, slot))
        child = node.children.get(slot)
        if child is None:
            leaf = expand_leaf(session, current, path, terminal_value, config, profile)
            if isinstance(leaf, tuple):
                decision, checkpoint = leaf
                child = current = make_node(decision, evaluate(decision.observation), checkpoint, accrued_score)
            else:
                child, current = leaf, None
            node.children[slot] = child
        elif isinstance(child, Node) and len(path) < config.max_depth:
            node = child
            slot = interior_action(node, config)
            continue
        backup(path, child)
        return len(path), current


def tree_search[DecisionT: Decision, Checkpoint](
    session: TreeSession[DecisionT, Checkpoint],
    evaluate: Evaluate | None,
    terminal_value: Callable[[DecisionT, int], float | None],
    rng: GumbelRNG | None,
    config: SearchConfig,
    *,
    evaluate_batch: EvaluateBatch | None = None,
    profile: SearchProfile | None = None,
    accrued_score: Callable[[DecisionT], float] | None = None,
) -> TreeResult:
    """
    Search and rewind without committing a move.

    `evaluate(obs)` returns legal logits and a value for the acting player.
    `evaluate_batch` optionally evaluates the first wave of root children in input order.
    `terminal_value(decision, depth)` returns None while playable or a score
    for side 0. If `accrued_score` is provided, the evaluator instead predicts
    remaining efficiency divided by `REMAINING_VALUE_SCALE`; the callback
    returns the efficiency so far for side 0. The caller uses the fresh ID to commit.
    """
    decision = session.decision
    assert terminal_value(decision, 0) is None, "Cannot search a completed battle"
    ids = cast(NDArray[np.int64], decision.observation["active_action_ids"])
    assert ids.size, "Playable decision has no legal actions"
    assert min(config.simulations, config.max_considered_actions, config.max_depth) > 0, config
    assert np.isfinite(config.q_min_span) and config.q_min_span >= 0, config.q_min_span
    if ids.size == 1:
        return TreeResult(ids.item(0), ids.copy(), np.ones(1, dtype=np.float64), np.zeros(1, dtype=np.int64), 0, 0, 0)

    assert evaluate is not None, "Search with multiple legal actions requires a policy and value evaluator"
    if config.gumbel_scale:
        assert rng is not None, "Gumbel noise requires a random number generator"
        noise = config.gumbel_scale * rng.gumbel(size=ids.size)
    else:
        noise = np.zeros(ids.size)
    k = min(config.max_considered_actions, config.simulations, ids.size)
    checkpoint = capture(session, profile)
    remaining = config.simulations
    depth_reached = 0
    first_comparison_visits = first_comparison_depth = 0

    def run(slot: int | np.intp) -> None:
        nonlocal current, depth_reached, remaining
        depth, current = simulate(
            session, current, root, int(slot), evaluate, terminal_value, config, profile, accrued_score
        )
        depth_reached = max(depth_reached, depth)
        remaining -= 1

    try:
        root = make_node(decision, evaluate(decision.observation), checkpoint, accrued_score)
        current: Node[Checkpoint] | None = root
        candidates = np.argsort(-(root.logits + noise), kind="stable")[:k]
        # Compare only candidates with equal visits. Unpaired leftover visits
        # cannot improve the final comparison and must not change its target.
        while (count := len(candidates)) > 1 and remaining >= count:
            rounds = (count - 1).bit_length()
            visits_per_action = max(1, remaining // (rounds * count))
            for _ in range(visits_per_action):
                if config.root_batching and evaluate_batch is not None and remaining == config.simulations:
                    current = expand_root_wave(
                        session, root, candidates, evaluate_batch, terminal_value, config, profile, accrued_score
                    )
                    remaining -= count
                    depth_reached = 1
                else:
                    for slot in cast(Iterable[np.intp], candidates):
                        run(slot)
            if not first_comparison_visits:
                first_comparison_visits = visits_per_action
                first_comparison_depth = depth_reached
            scores = improved_logits(root, config) + noise
            order = np.argsort(-scores[candidates], kind="stable")
            survivors = (count + 1) // 2
            if not config.legacy_root_schedule:
                survivors = max(1, min(survivors, remaining))
            candidates = candidates[order[:survivors]]
        winner = candidates.item(0)
        if k == 1 or config.legacy_root_schedule:
            while remaining:
                run(winner)
    finally:
        started = perf_counter() if profile is not None else 0.0
        restored_root = session.end_search(checkpoint)
        if profile is not None:
            profile.restore_seconds += perf_counter() - started
            profile.restores += 1

    assert_restored(restored_root, root)
    weights = softmax(improved_logits(root, config))
    return TreeResult(
        root.action_ids.item(winner),
        root.action_ids,
        weights,
        root.visits,
        depth_reached,
        int(np.argmax(root.logits)),
        winner,
        first_comparison_visits,
        first_comparison_depth,
    )
