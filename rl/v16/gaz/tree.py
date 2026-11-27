"""Gumbel AlphaZero search over deterministic, rewindable battle decisions."""

from dataclasses import dataclass, field

import numpy as np

from .search import softmax


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 16
    max_considered_actions: int = 8
    max_depth: int = 8
    gumbel_scale: float = 1.0
    c_visit: float = 50.0
    c_scale: float = 0.1


@dataclass
class Node:
    player: int
    action_ids: np.ndarray
    logits: np.ndarray
    value: float
    visits: np.ndarray
    value_sums: np.ndarray
    children: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TreeResult:
    action: int
    action_ids: np.ndarray
    action_weights: np.ndarray
    root_visits: np.ndarray
    depth_reached: int


def outcome_value(winner, player):
    """`winner` is 0 or 1, or -1 for a draw."""
    assert winner in (-1, 0, 1) and player in (0, 1), (winner, player)
    return 0.0 if winner == -1 else (1.0 if winner == player else -1.0)


def make_node(decision, evaluate):
    action_ids = decision.observation["active_action_ids"]
    assert decision.player in (0, 1) and action_ids.size, (decision.player, action_ids)
    logits, value = evaluate(decision.observation)
    logits = np.asarray(logits, dtype=np.float64)
    assert logits.shape == action_ids.shape and np.isfinite(logits).all(), (logits, action_ids)
    assert -1 <= value <= 1, value
    return Node(
        decision.player,
        action_ids.copy(),
        logits,
        float(value),
        np.zeros(logits.size, dtype=np.int64),
        np.zeros(logits.size),
    )


def improved_logits(node, config):
    visited = node.visits > 0
    if not visited.any():
        return node.logits
    q = node.value_sums[visited] / node.visits[visited]
    prior_mean = softmax(node.logits[visited]) @ q
    total = node.visits.sum()
    mixed_value = (node.value + total * prior_mean) / (1 + total)
    completed = np.full_like(node.logits, mixed_value)
    completed[visited] = q
    span = np.ptp(completed)
    if span == 0:
        return node.logits
    scale = (config.c_visit + node.visits.max()) * config.c_scale
    return node.logits + scale * (completed - completed.min()) / span


def interior_action(node, config):
    # Deterministic allocation toward the improved policy, without interior noise.
    residual = softmax(improved_logits(node, config)) - node.visits / (1 + node.visits.sum())
    return int(np.argmax(residual))


def simulate(session, decision, node, slot, evaluate, outcome, config):
    path = []
    while True:
        path.append((node, slot))
        decision = session.step(decision.id, int(node.action_ids[slot]))
        winner = outcome(decision, len(path))
        if winner is not None:
            player = node.player
            value = outcome_value(winner, player)
            break

        child = node.children.get(slot)
        if child is None:
            child = make_node(decision, evaluate)
            node.children[slot] = child
            value, player = child.value, child.player
            break
        assert child.player == decision.player and np.array_equal(
            child.action_ids, decision.observation["active_action_ids"]
        ), "Replaying the tree path changed the player or legal actions"
        if len(path) == config.max_depth:
            value, player = child.value, child.player
            break
        node = child
        slot = interior_action(node, config)

    for node, slot in reversed(path):
        if node.player != player:
            value = -value
        node.visits[slot] += 1
        node.value_sums[slot] += value
        player = node.player
    return len(path)


def tree_search(session, evaluate, outcome, rng, config):
    """
    Search and rewind without committing a move.

    `evaluate(obs)` returns legal logits and a value for the acting player.
    `outcome(decision, depth)` returns None while playable, -1 for draw, or the
    winner's side. The caller must use the current decision ID to commit.
    """
    decision = session.decision
    assert outcome(decision, 0) is None, "Cannot search a completed battle"
    ids = decision.observation["active_action_ids"]
    assert ids.size, "Playable decision has no legal actions"
    assert min(config.simulations, config.max_considered_actions, config.max_depth) > 0, config
    if ids.size == 1:
        return TreeResult(int(ids[0]), ids.copy(), np.ones(1), np.zeros(1, dtype=np.int64), 0)

    root = make_node(decision, evaluate)
    noise = config.gumbel_scale * rng.gumbel(size=ids.size) if config.gumbel_scale else np.zeros(ids.size)
    k = min(config.max_considered_actions, config.simulations, ids.size)
    candidates = np.argsort(-(root.logits + noise), kind="stable")[:k]
    checkpoint = session.checkpoint()
    remaining = config.simulations
    depth_reached = 0

    def run(slot):
        nonlocal depth_reached, remaining
        current = decision if remaining == config.simulations else session.restore(checkpoint)
        depth = simulate(session, current, root, int(slot), evaluate, outcome, config)
        depth_reached = max(depth_reached, depth)
        remaining -= 1

    try:
        # Compare surviving actions only after equal additional visits. If the
        # budget cannot fund a whole round, spend the remainder on the winner.
        while len(candidates) > 1 and remaining >= len(candidates):
            rounds = (len(candidates) - 1).bit_length()
            visits_per_action = max(1, remaining // (rounds * len(candidates)))
            for _ in range(visits_per_action):
                for slot in candidates:
                    run(slot)
            scores = improved_logits(root, config) + noise
            order = np.argsort(-scores[candidates], kind="stable")
            candidates = candidates[order[: (len(candidates) + 1) // 2]]
        winner = int(candidates[0])
        while remaining:
            run(winner)
    finally:
        session.end_search(checkpoint)

    weights = softmax(improved_logits(root, config))
    return TreeResult(int(root.action_ids[winner]), root.action_ids, weights, root.visits, depth_reached)
