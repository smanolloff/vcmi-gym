"""Learn from ragged Gumbel policy targets and zero-sum terminal scores."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from time import perf_counter
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch.nn import functional

from .actors import Sample
from .inference import GNNInference, graph_batch, policy_value

if TYPE_CHECKING:
    from ..gnn_model import GNNModel


def policy_loss(
    logits: torch.Tensor, graph_index: torch.Tensor, weights: torch.Tensor, graph_count: int
) -> torch.Tensor:
    """Mean cross-entropy with a separate log-softmax for each graph."""
    maxima = logits.new_full((graph_count,), -torch.inf).scatter_reduce_(0, graph_index, logits.detach(), reduce="amax")
    centered = logits - maxima[graph_index]
    log_norm = logits.new_zeros(graph_count).scatter_add_(0, graph_index, centered.exp()).log()
    return -(weights * (centered - log_norm[graph_index])).sum() / graph_count


def learn(
    model: GNNModel,
    inference: GNNInference,
    optimizer: torch.optim.Optimizer,
    replay: Iterable[Sample],
    rng: np.random.Generator,
    *,
    updates: int,
    batch_size: int,
    value_only: bool = False,
    on_update: Callable[[int], None] | None = None,
) -> dict[str, float]:
    """Fit the shared GNN to replay samples and report the mean losses."""
    start = perf_counter()
    samples = list(replay)
    assert samples, "Replay contains no completed decisions"
    batch_size = min(batch_size, len(samples))
    losses: list[torch.Tensor] = []
    model.train(not value_only)
    parameters = list(model.value_head.parameters() if value_only else model.parameters())
    for step in range(1, updates + 1):
        indices = cast(Iterable[np.intp], rng.choice(len(samples), size=batch_size, replace=False))
        chosen = [samples[i] for i in indices]
        batch = graph_batch([s.observation for s in chosen], inference.device, with_policy=not value_only)
        targets = torch.as_tensor([s.value for s in chosen], dtype=torch.float32, device=inference.device)
        optimizer.zero_grad(set_to_none=True)
        if value_only:
            values = model.forward_value(batch).flatten().float().tanh()
            loss_p = values.new_zeros(())
        else:
            (logits, graph_index, _, graph_count), values = policy_value(model, batch)
            weights = torch.as_tensor(np.concatenate([s.policy for s in chosen]), device=inference.device)
            assert logits.shape == weights.shape, (logits.shape, weights.shape)
            loss_p = policy_loss(logits.float(), graph_index, weights, graph_count)
        loss_v = functional.mse_loss(values, targets)
        torch.autograd.backward(loss_p + loss_v, inputs=parameters if value_only else None)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(torch.stack((loss_p.detach(), loss_v.detach())))
        if on_update is not None:
            on_update(step)
    model.eval()
    p, v = torch.stack(losses).mean(0).cpu().unbind()
    return {
        "policy_loss": float(p),
        "value_loss": float(v),
        "seconds": perf_counter() - start,
        "batch_size": batch_size,
    }
