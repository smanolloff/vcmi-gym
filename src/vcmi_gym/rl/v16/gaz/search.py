"""Depth-one Gumbel policy improvement against a fixed opponent."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, SupportsFloat, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from ..gnn_model import Observation


class GumbelRNG(Protocol):
    """Draw one independent Gumbel sample per candidate."""

    def gumbel(self, *, size: int) -> NDArray[np.float64]:
        """Return `size` samples."""
        ...


class SearchEnv[Checkpoint](Protocol):
    """The rewindable portion of an environment used for one-ply search."""

    @property
    def obs(self) -> Observation:
        """Return the current graph observation."""
        ...

    def checkpoint(self) -> Checkpoint:
        """Save the current decision."""
        ...

    def restore(self, checkpoint: Checkpoint, /) -> object:
        """Rewind between trial moves."""
        ...

    def finish_rollout(self, checkpoint: Checkpoint, /) -> object:
        """Rewind before returning to the real episode."""
        ...

    def step(self, action: int, /) -> tuple[Observation, SupportsFloat, bool, bool, object]:
        """Apply a local action and return its outcome."""
        ...


@dataclass(frozen=True)
class SearchResult:
    """The selected action and policy target over all root actions."""

    action: int
    action_ids: NDArray[np.int64]
    action_weights: NDArray[np.float64]
    evaluated_actions: int


def search[Checkpoint](
    env: SearchEnv[Checkpoint],
    logits: ArrayLike,
    predict_values: Callable[[list[Observation]], ArrayLike] | None,
    rng: GumbelRNG,
    *,
    budget: int,
    discount: float,
    gumbel_scale: float = 1.0,
    q_scale: float = 5.1,
    topk: bool = False,
) -> SearchResult:
    """
    Return a move and a policy target, leaving the env at its real decision.

    `logits` follow `env.obs["active_action_ids"]`. `predict_values` takes a list
    of playable children, all from the root player's perspective. The v16 round
    limit is a battle cutoff, so neither terminal nor truncated children bootstrap.
    """
    action_ids = cast(NDArray[np.int64], env.obs["active_action_ids"]).copy()
    logits = np.asarray(logits, dtype=np.float64)
    assert logits.shape == action_ids.shape and logits.size, (logits.shape, action_ids.shape)
    assert budget > 0, budget
    if logits.size == 1:
        return SearchResult(action_ids.item(0), action_ids, np.ones(1, dtype=np.float64), 0)

    scores = logits.copy()
    if not topk and gumbel_scale:
        scores += gumbel_scale * rng.gumbel(size=logits.size)
    candidates = np.argsort(-scores, kind="stable")[:budget]

    root = env.checkpoint()
    observations: list[Observation] = []
    live_slots: list[int] = []
    q = np.empty(candidates.size)
    try:
        for i, slot in enumerate(cast(Iterable[np.intp], candidates)):
            if i:
                env.restore(root)
            obs, reward, term, trunc, _ = env.step(action_ids.item(slot))
            q[i] = float(reward)
            if not (term or trunc):
                live_slots.append(i)
                observations.append(obs)
    finally:
        env.finish_rollout(root)

    if observations:
        assert predict_values is not None, "Live children require a value predictor"
        child_values = np.asarray(predict_values(observations), dtype=np.float64)
        assert child_values.shape == (len(observations),), child_values.shape
        q[live_slots] += discount * child_values

    # Complete unvisited Qs with the prior-weighted mean of visited Qs. All
    # candidates have one visit, so the Gumbel max-visit scale is constant.
    prior = softmax(logits[candidates])
    completed_q = np.full(logits.shape, float(prior @ q), dtype=np.float64)
    completed_q[candidates] = q
    span = np.ptp(completed_q)
    bonus = q_scale * (completed_q - completed_q.min()) / span if span > 0 else np.zeros_like(logits)
    weights = softmax(logits + bonus)
    winner = np.argmax(q if topk else scores[candidates] + bonus[candidates])
    return SearchResult(action_ids.item(candidates.item(winner)), action_ids, weights, len(candidates))


def softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalize logits after subtracting the maximum for numerical stability."""
    weights = np.exp(logits - logits.max())
    return cast(NDArray[np.float64], weights / weights.sum())
