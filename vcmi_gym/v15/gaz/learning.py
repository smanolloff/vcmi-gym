"""Learn from ragged Gumbel policy targets and zero-sum game outcomes."""

from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .inference import graph_batch, policy_value


def policy_loss(logits, graph_index, weights, graph_count):
    """Mean cross-entropy with a separate log-softmax for each graph."""
    maxima = logits.new_full((graph_count,), -torch.inf).scatter_reduce_(
        0, graph_index, logits.detach(), reduce="amax"
    )
    centered = logits - maxima[graph_index]
    log_norm = logits.new_zeros(graph_count).scatter_add_(0, graph_index, centered.exp()).log()
    return -(weights * (centered - log_norm[graph_index])).sum() / graph_count


def learn(model, inference, optimizer, replay, rng, *, updates, batch_size):
    start = perf_counter()
    samples = list(replay)
    assert samples, "Replay contains no completed decisions"
    batch_size = min(batch_size, len(samples))
    losses = []
    model.train()
    for _ in range(updates):
        chosen = [samples[i] for i in rng.choice(len(samples), size=batch_size, replace=False)]
        batch = graph_batch([s.observation for s in chosen], inference.device)
        weights = torch.as_tensor(np.concatenate([s.policy for s in chosen]), device=inference.device)
        outcomes = torch.as_tensor([s.value for s in chosen], dtype=torch.float32, device=inference.device)
        optimizer.zero_grad(set_to_none=True)
        (logits, graph_index, _, graph_count), values = policy_value(inference.policy_model, inference.value_model, batch)
        assert logits.shape == weights.shape, (logits.shape, weights.shape)
        loss_p = policy_loss(logits.float(), graph_index, weights, graph_count)
        loss_v = F.mse_loss(values, outcomes)
        (loss_p + loss_v).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(torch.stack((loss_p.detach(), loss_v.detach())))
    model.eval()
    p, v = torch.stack(losses).mean(0).cpu().tolist()
    return dict(policy_loss=p, value_loss=v, seconds=perf_counter() - start, batch_size=batch_size)
