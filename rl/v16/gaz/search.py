"""Depth-one Gumbel policy improvement against a fixed opponent."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SearchResult:
    action: int
    action_ids: np.ndarray
    action_weights: np.ndarray
    evaluated_actions: int


def search(env, logits, predict_values, rng, *, budget, discount, gumbel_scale=1.0,
           q_scale=5.1, topk=False):
    """Return a move and a policy target, leaving the env at its real decision.

    `logits` follow `env.obs["active_action_ids"]`. `predict_values` takes a list
    of playable children, all from the root player's perspective. The v16 round
    limit is a battle cutoff, so neither terminal nor truncated children bootstrap.
    """
    action_ids = env.obs["active_action_ids"].copy()
    logits = np.asarray(logits, dtype=np.float64)
    assert logits.shape == action_ids.shape and logits.size, (logits.shape, action_ids.shape)
    assert budget > 0, budget
    if logits.size == 1:
        return SearchResult(int(action_ids[0]), action_ids, np.ones(1), 0)

    scores = logits.copy()
    if not topk and gumbel_scale:
        scores += gumbel_scale * rng.gumbel(size=logits.size)
    candidates = np.argsort(-scores, kind="stable")[:budget]

    root = env.checkpoint()
    observations = []
    live_slots = []
    q = np.empty(candidates.size)
    try:
        for i, slot in enumerate(candidates):
            if i:
                env.restore(root)
            obs, reward, term, trunc, _ = env.step(int(action_ids[slot]))
            q[i] = reward
            if not (term or trunc):
                live_slots.append(i)
                observations.append(obs)
    finally:
        env.finish_rollout(root)

    if observations:
        child_values = np.asarray(predict_values(observations), dtype=np.float64)
        assert child_values.shape == (len(observations),), child_values.shape
        q[live_slots] += discount * child_values

    # Complete unvisited Qs with the prior-weighted mean of visited Qs. All
    # candidates have one visit, so the Gumbel max-visit scale is constant.
    prior = softmax(logits[candidates])
    completed_q = np.full(logits.shape, prior @ q)
    completed_q[candidates] = q
    span = np.ptp(completed_q)
    bonus = q_scale * (completed_q - completed_q.min()) / span if span > 0 else np.zeros_like(logits)
    weights = softmax(logits + bonus)
    winner = np.argmax(q if topk else scores[candidates] + bonus[candidates])
    return SearchResult(int(action_ids[candidates[winner]]), action_ids, weights, len(candidates))


def softmax(logits):
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()
