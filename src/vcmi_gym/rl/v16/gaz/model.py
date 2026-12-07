"""Build the shared policy and value GNN for GAZ."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

if TYPE_CHECKING:
    from torch import Tensor, nn

    from ..gnn_model import GNNModel


class _EnvConfig(TypedDict):
    kwargs: dict[str, object]


class _TrainConfig(TypedDict, total=False):
    env: _EnvConfig
    env_metas: list[_EnvConfig]


def load_config(path: Path, env_index: int, mapname: str | None) -> tuple[dict[str, object], dict[str, object]]:
    """Load model settings and the selected battle configuration."""
    raw = cast(dict[str, object], json.loads(path.read_text()))
    if "environment" in raw:
        assert env_index == 0, "--env-index requires a legacy config with train.env_metas"
        env_kwargs = dict(cast(dict[str, object], raw["environment"]))
        env_kwargs.setdefault("ignored_edges", [])
    else:
        train = cast(_TrainConfig, raw["train"])
        if "env_metas" in train:
            env_kwargs = dict(train["env_metas"][env_index]["kwargs"])
        else:
            assert env_index == 0, "--env-index requires train.env_metas"
            assert "env" in train, "Expected environment, train.env, or train.env_metas in the config"
            env_kwargs = dict(train["env"]["kwargs"])
    env_kwargs.pop("opponent", None)
    env_kwargs.update(vcmi_stats_mode="disabled", render_each_step=False)
    if mapname:
        env_kwargs["mapname"] = mapname
    return cast(dict[str, object], raw["model"]), env_kwargs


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
