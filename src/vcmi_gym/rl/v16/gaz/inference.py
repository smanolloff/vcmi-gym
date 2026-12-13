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


@dataclass
class InferenceProfile:
    """Wall-time breakdown for the predictor, plus CUDA stream forward time."""

    collation_seconds: float = 0.0
    transfer_seconds: float = 0.0
    forward_host_seconds: float = 0.0
    readback_seconds: float = 0.0
    cuda_forward_seconds: float = 0.0
    forward_calls: int = 0
    forward_graphs: int = 0


def graph_batch(observations: Sequence[Observation], device: str | None, *, with_policy: bool = True) -> HeteroData:
    """Collate graphs and any legal-action indices on CPU, then transfer together."""
    from ..gnn_model import add_action_active_local_ids, batch_observations

    batch = batch_observations(observations, None)
    if with_policy:
        add_action_active_local_ids(batch)
    return batch if device is None else batch.to(device)


def policy_value(model: GNNModel, batch: HeteroData) -> tuple[ActionRows, Tensor]:
    """Compute logits for the batch's precomputed legal actions and bound the value."""
    rows, values = model.forward_policy_value(batch)
    return rows, values.flatten().float().tanh()


class GNNInference:
    """Run batched policy and value inference on a single GNN."""

    def __init__(self, model: GNNModel, device: str, *, profile: InferenceProfile | None = None) -> None:
        self.model: GNNModel = model
        self.device: str = device
        self.profile: InferenceProfile | None = profile

    def __call__(self, kind: str, observations: list[Observation]) -> Prediction:
        """Return predictions in observation order, preserving each graph's action count."""
        import torch

        with_policy = kind != "value"
        profile = self.profile
        with torch.inference_mode():
            if profile is None:
                batch = graph_batch(observations, self.device, with_policy=with_policy)
            else:
                started = perf_counter()
                batch = graph_batch(observations, None, with_policy=with_policy)
                transferred = perf_counter()
                batch = batch.to(self.device)
                profile.collation_seconds += transferred - started
                profile.transfer_seconds += perf_counter() - transferred

            device_type = torch.device(self.device).type if profile is not None else None
            stream = torch.cuda.current_stream(self.device) if device_type == "cuda" else None
            cuda_events = None
            if stream is not None:
                cuda_events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                cuda_events[0].record(stream)

            if device_type == "mps":
                # Exclude queued transfers from the forward interval.
                torch.mps.synchronize()
            started = perf_counter() if profile is not None else 0.0
            logits = values = None
            if kind == "value":
                values = self.model.forward_value(batch).flatten().float()
            elif kind == "policy_value":
                (logits, _, _, _), values = policy_value(self.model, batch)
            else:
                assert kind == "policy", kind
                logits, _, _, _ = self.model.forward_action_logits(batch)

            if cuda_events is not None:
                cuda_events[1].record(stream)
            if device_type == "mps":
                torch.mps.synchronize()
            readback_started = perf_counter() if profile is not None else 0.0
            if profile is not None:
                profile.forward_host_seconds += readback_started - started
                profile.forward_calls += 1
                profile.forward_graphs += len(observations)

            flat_logits = None if logits is None else cast(NDArray[np.float32], logits.float().cpu().numpy())
            flat_values = None if values is None else cast(NDArray[np.float32], values.cpu().numpy())
            if profile is not None:
                profile.readback_seconds += perf_counter() - readback_started
                if cuda_events is not None:
                    # The blocking readback already waited for the forward event.
                    profile.cuda_forward_seconds += cuda_events[0].elapsed_time(cuda_events[1]) / 1000.0

            if flat_logits is None:
                assert flat_values is not None, kind
                return flat_values
            # v16 concatenates active action rows in observation order.
            ends = np.cumsum([len(cast(NDArray[np.intp], obs["active_action_ids"])) for obs in observations])
            assert ends[-1] == len(flat_logits), (ends[-1], len(flat_logits))
            result = np.split(flat_logits, ends[:-1])
            return result if flat_values is None else list(zip(result, flat_values, strict=True))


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
    on_game: Callable[[PipeEndpoint, Iterable[Game]], None] | None = None,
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
                    on_game(conn, cast("Iterable[Game]", payload))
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
