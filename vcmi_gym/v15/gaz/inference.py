"""Shared, bounded batches of ragged v15 GNN inputs."""

from dataclasses import dataclass
from multiprocessing.connection import wait
from time import perf_counter

import numpy as np


@dataclass
class InferenceStats:
    batches: int = 0
    graphs: int = 0
    seconds: float = 0.0


def graph_batch(observations, device):
    import torch
    from torch_geometric.data import Batch

    from rl.v15.gnn_model import to_hdata_list

    graphs = to_hdata_list(observations, torch.zeros(len(observations), dtype=torch.bool))
    return Batch.from_data_list(graphs).to(device)


def policy_value(policy_model, value_model, batch):
    from rl.v15.gnn_model import add_action_active_local_ids

    add_action_active_local_ids(batch)
    if policy_model is value_model:
        rows, values = policy_model.forward_policy_value(batch)
    else:
        rows = policy_model.forward_action_logits(batch)
        values = value_model.forward_value(batch)
    return rows, values.flatten().float().tanh()


class GNNInference:
    def __init__(self, policy_model, value_model, device):
        self.policy_model = policy_model
        self.value_model = value_model
        self.device = device

    def __call__(self, kind, observations):
        import torch
        from rl.v15.gnn_model import add_action_active_local_ids

        with torch.inference_mode():
            batch = graph_batch(observations, self.device)
            if kind == "value":
                return self.value_model.forward_value(batch).flatten().float().cpu().numpy()
            if kind == "policy_value":
                (logits, _, _, _), values = policy_value(self.policy_model, self.value_model, batch)
            else:
                assert kind == "policy", kind
                add_action_active_local_ids(batch)
                logits, _, _, _ = self.policy_model.forward_action_logits(batch)

            # v15 concatenates active action rows in observation order.
            ends = np.cumsum([len(obs["active_action_ids"]) for obs in observations])
            logits = logits.float().cpu().numpy()
            assert ends[-1] == len(logits), (ends[-1], len(logits))
            result = np.split(logits, ends[:-1])
            if kind == "policy_value":
                return list(zip(result, values.cpu().numpy(), strict=True))
            return result


def serve_inference(workers, predict, *, max_batch, batch_wait, kinds=("policy", "value"), on_game=None):
    """Service ready workers, each with at most one outstanding request."""
    active = dict(workers)
    summaries = []
    stats = {kind: InferenceStats() for kind in kinds}
    while active:
        requests = {kind: [] for kind in kinds}
        sizes = dict.fromkeys(requests, 0)
        idle = set(active)
        ready = wait(idle)
        deadline = perf_counter() + batch_wait
        while ready:
            for conn in ready:
                idle.remove(conn)
                try:
                    kind, payload = conn.recv()
                except EOFError as exc:
                    raise RuntimeError(f"Battle worker {active[conn].pid} exited before reporting results") from exc
                if kind == "done":
                    summaries.append(payload)
                    del active[conn]
                elif kind == "game":
                    assert on_game is not None
                    on_game(payload)
                else:
                    assert kind in requests and payload, (kind, len(payload))
                    requests[kind].append((conn, payload))
                    sizes[kind] += len(payload)

            remaining = deadline - perf_counter()
            if not idle or max(sizes.values()) >= max_batch or remaining <= 0:
                break
            ready = wait(idle, timeout=remaining)

        for kind, group in requests.items():
            observations = [obs for _, items in group for obs in items]
            results = []
            for i in range(0, len(observations), max_batch):
                batch = observations[i:i + max_batch]
                start = perf_counter()
                output = predict(kind, batch)
                stats[kind].seconds += perf_counter() - start
                stats[kind].batches += 1
                stats[kind].graphs += len(batch)
                assert len(output) == len(batch), (len(output), len(batch))
                results.extend(output)
            offset = 0
            for conn, items in group:
                end = offset + len(items)
                conn.send(results[offset:end])
                offset = end
    return summaries, stats
