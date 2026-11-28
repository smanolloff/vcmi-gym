"""Shared, bounded batches of ragged v16 GNN inputs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from multiprocessing.connection import wait
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from multiprocessing.connection import _ConnectionBase  # pyright: ignore[reportPrivateUsage]

    from torch import Tensor
    from torch_geometric.data import HeteroData  # pyright: ignore[reportMissingTypeStubs]

    from ..gnn_model import ActionRows, GNNModel, Observation

type PipeEndpoint = _ConnectionBase[object, object]
type Prediction = Sequence[object] | NDArray[np.float32]
type Predict = Callable[[str, list[Observation]], Prediction]


@dataclass
class InferenceStats:
    """Batch sizes and elapsed prediction time for one request kind."""

    batches: int = 0
    graphs: int = 0
    seconds: float = 0.0


def graph_batch(observations: Sequence[Observation], device: str) -> HeteroData:
    """Batch observations as PyG graphs on the model's device."""
    from ..gnn_model import batch_observations

    return batch_observations(observations, device)


def policy_value(model: GNNModel, batch: HeteroData) -> tuple[ActionRows, Tensor]:
    """Compute legal-action logits and bound the value to the terminal score range."""
    from ..gnn_model import add_action_active_local_ids

    add_action_active_local_ids(batch)
    rows, values = model.forward_policy_value(batch)
    return rows, values.flatten().float().tanh()


class GNNInference:
    """Run batched policy and value inference on a single GNN."""

    def __init__(self, model: GNNModel, device: str) -> None:
        self.model: GNNModel = model
        self.device: str = device

    def __call__(self, kind: str, observations: list[Observation]) -> Prediction:
        """Return predictions in observation order, preserving each graph's action count."""
        import torch

        from ..gnn_model import add_action_active_local_ids

        with torch.inference_mode():
            batch = graph_batch(observations, self.device)
            if kind == "value":
                return cast(NDArray[np.float32], self.model.forward_value(batch).flatten().float().cpu().numpy())
            values = None
            if kind == "policy_value":
                (logits, _, _, _), values = policy_value(self.model, batch)
            else:
                assert kind == "policy", kind
                add_action_active_local_ids(batch)
                logits, _, _, _ = self.model.forward_action_logits(batch)

            # v16 concatenates active action rows in observation order.
            ends = np.cumsum([len(cast(NDArray[np.intp], obs["active_action_ids"])) for obs in observations])
            flat_logits = cast(NDArray[np.float32], logits.float().cpu().numpy())
            assert ends[-1] == len(flat_logits), (ends[-1], len(flat_logits))
            result = np.split(flat_logits, ends[:-1])
            if values is not None:
                return list(zip(result, values.cpu().numpy(), strict=True))
            return result


class _Worker(Protocol):
    @property
    def pid(self) -> int | None: ...


def serve_inference[Game](
    workers: Mapping[PipeEndpoint, _Worker],
    predict: Predict,
    *,
    max_batch: int,
    batch_wait: float,
    kinds: Sequence[str] = ("policy", "value"),
    on_game: Callable[[Iterable[Game]], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    progress_interval: float = 10.0,
) -> tuple[list[object], dict[str, InferenceStats]]:
    """Service ready workers, each with at most one outstanding request."""
    active = dict(workers)
    summaries: list[object] = []
    stats = {kind: InferenceStats() for kind in kinds}
    assert on_progress is None or progress_interval > 0, progress_interval
    next_report = perf_counter() + progress_interval
    while active:
        requests: dict[str, list[tuple[PipeEndpoint, list[Observation]]]] = {kind: [] for kind in kinds}
        sizes = dict.fromkeys(requests, 0)
        idle = set(active)
        timeout = max(0.0, next_report - perf_counter()) if on_progress is not None else None
        ready = wait(idle, timeout=timeout)
        deadline = perf_counter() + batch_wait
        while ready:
            for ready_item in ready:
                conn = cast("PipeEndpoint", ready_item)
                idle.remove(conn)
                try:
                    kind, payload = cast(tuple[str, object], conn.recv())
                except EOFError as exc:
                    raise RuntimeError(f"Battle worker {active[conn].pid} exited before reporting results") from exc
                if kind == "done":
                    summaries.append(payload)
                    del active[conn]
                elif kind == "game":
                    assert on_game is not None
                    on_game(cast("list[Game]", payload))
                else:
                    request_obs = cast("list[Observation]", payload)
                    assert kind in requests and request_obs, (kind, len(request_obs))
                    requests[kind].append((conn, request_obs))
                    sizes[kind] += len(request_obs)

            remaining = deadline - perf_counter()
            if not idle or max(sizes.values()) >= max_batch or remaining <= 0:
                break
            ready = wait(idle, timeout=remaining)

        for kind, group in requests.items():
            observations = [obs for _, items in group for obs in items]
            results: list[object] = []
            for i in range(0, len(observations), max_batch):
                batch = observations[i : i + max_batch]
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
        if on_progress is not None and active:
            now = perf_counter()
            if now >= next_report:
                on_progress(len(active), sum(stat.graphs for stat in stats.values()))
                next_report = now + progress_interval
    return summaries, stats
