"""Build the shared policy and value GNN for GAZ."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from torch import Tensor, nn

    from ..gnn_model import GNNModel


def load_model(
    config: Mapping[str, object],
    ignored_edges: Sequence[Sequence[str]],
    device: str,
    weights: str | Path | None = None,
) -> GNNModel:
    """Construct a single GNN and optionally load its initial weights."""
    import torch

    from vcmi_gym.envs.v16.vcmi_env import VcmiEnv

    from ..gnn_model import EdgeKey, FeatureSpec, GNNModel

    node_types = cast(Mapping[str, FeatureSpec], VcmiEnv.node_types())
    edge_types = cast(Mapping[EdgeKey, FeatureSpec], VcmiEnv.filtered_edge_types(ignored_edges))
    model = GNNModel(node_types, edge_types, config)
    if weights is not None:
        state = cast("dict[str, Tensor]", torch.load(weights, weights_only=True, map_location="cpu"))
        load_model_state(model, state)
    return model.to(device).eval()


def load_model_state(model: nn.Module, state: dict[str, Tensor]) -> None:
    """Load bare or previously wrapped weights against the current architecture."""
    from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

    # Older checkpoints store the GNN under a wrapper's `model` attribute.
    consume_prefix_in_state_dict_if_present(state, "model.")
    model.load_state_dict(state, strict=True)
