"""Heterogeneous graph encoding and policy/value heads for the v16 environment."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TypedDict, cast, override

import numpy as np
import torch
import torch_geometric.nn as gnn  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.distributions import Categorical
from torch_geometric.data import Batch, HeteroData  # pyright: ignore[reportMissingTypeStubs]
from torch_geometric.data.data import BaseData  # pyright: ignore[reportMissingTypeStubs]
from torch_geometric.data.storage import EdgeStorage, NodeStorage  # pyright: ignore[reportMissingTypeStubs]
from torch_geometric.utils import softmax as gnn_softmax  # pyright: ignore[reportMissingTypeStubs]
from torch_scatter import scatter_max, scatter_sum  # pyright: ignore[reportMissingTypeStubs]

type EdgeKey = tuple[str, str, str]
type Observation = Mapping[str, object]
type NodeTensors = dict[str, Tensor]
type ActionRows = tuple[Tensor, Tensor, Tensor, int]


class FeatureSpec(TypedDict):
    """Schema fields used to size a node or edge projection."""

    size: int


class EdgeObservation(TypedDict):
    """Endpoints and features for one relation in an observation."""

    index: NDArray[np.int64]
    attrs: NDArray[np.float32]


def to_hdata(obs: Observation, done: Tensor, device: str | torch.device = "cpu") -> HeteroData:
    """Convert one VCMI observation to PyG stores."""
    res = HeteroData()
    res["done"] = done.unsqueeze(0).float()
    res["value"] = torch.tensor(0.0, device=device)
    res["action"] = torch.tensor(0, device=device)
    res["reward"] = torch.tensor(0.0, device=device)
    res["logprob"] = torch.tensor(0.0, device=device)
    res["advantage"] = torch.tensor(0.0, device=device)
    res["ep_return"] = torch.tensor(0.0, device=device)
    active_ids = cast(NDArray[np.int64], obs["active_action_ids"])
    res["active_action_ids"] = torch.as_tensor(active_ids)
    res["num_active_actions"] = active_ids.size

    nodes = cast(Mapping[str, NDArray[np.float32]], obs["nodes"])
    for node_name, attrs in nodes.items():
        cast(NodeStorage, res[node_name])["x"] = torch.as_tensor(attrs, device=device)

    edges = cast(Mapping[EdgeKey, EdgeObservation], obs["edges"])
    for edge_key, edge in edges.items():
        store = cast(EdgeStorage, res[edge_key])
        store["edge_index"] = torch.as_tensor(edge["index"], device=device)
        store["edge_attr"] = torch.as_tensor(edge["attrs"], device=device)

    return res


def to_hdata_list(b_obs: Iterable[Observation], b_done: Iterable[Tensor]) -> list[HeteroData]:
    """Convert observations and their corresponding terminal flags."""
    return [to_hdata(obs, done) for obs, done in zip(b_obs, b_done, strict=True)]


def batch_observations(observations: Sequence[Observation], device: str | None) -> HeteroData:
    """Batch observations on the inference device."""
    graphs: list[BaseData] = list(to_hdata_list(observations, torch.zeros(len(observations), dtype=torch.bool)))
    batch = Batch.from_data_list(graphs)
    # PyG creates a Batch subclass of the input graph type at runtime.
    assert isinstance(batch, HeteroData), type(batch)
    return batch if device is None else batch.to(device)


def add_action_active_local_ids(hdata_batch: HeteroData) -> None:
    """Attach graph indices and batched offsets for each legal local action."""
    action = cast(NodeStorage, hdata_batch["Action"])
    batch = cast(Tensor, action["batch"])
    device = batch.device

    active_local_action_ids = cast(Tensor, hdata_batch["active_action_ids"]).to(device=device)
    num_active_actions = cast(Tensor, hdata_batch["num_active_actions"]).to(device=device)
    batch_size = num_active_actions.numel()
    num_actions_per_graph = torch.bincount(batch, minlength=batch_size)

    action_offsets = torch.cat(
        [
            torch.zeros(1, dtype=torch.int64, device=device),
            num_actions_per_graph.cumsum(0)[:-1],
        ]
    )

    active_batch_index = torch.repeat_interleave(
        torch.arange(batch_size, device=device),
        num_active_actions,
    )

    active_global_ids = active_local_action_ids + action_offsets[active_batch_index]

    action["active_global_ids"] = active_global_ids
    action["active_local_action_ids"] = active_local_action_ids
    action["active_batch_index"] = active_batch_index


class DictModule(nn.Module):
    """Apply a separate projection to each node type."""

    def __init__(self, modules: Mapping[str, nn.Module]) -> None:
        super().__init__()
        self.modules_by_key: nn.ModuleDict = nn.ModuleDict(modules)

    @override
    def forward(self, x_dict: NodeTensors) -> NodeTensors:
        """Project the features belonging to each node type."""
        return {key: cast(Tensor, self.modules_by_key[key](x)) for key, x in x_dict.items()}


class HeteroActivation(nn.Module):
    """Apply the same activation to all node types."""

    def __init__(self, activation: nn.Module) -> None:
        super().__init__()
        self.activation: nn.Module = activation

    @override
    def forward(self, x_dict: NodeTensors) -> NodeTensors:
        """Activate each group of node embeddings."""
        return {key: cast(Tensor, self.activation(x)) for key, x in x_dict.items()}


class HeteroResidualNorm(nn.Module):
    """
    Applies residual + LayerNorm per node type.

    Assumes input and output channels are the same.
    """

    def __init__(self, node_types: Iterable[str], channels: int) -> None:
        super().__init__()
        self.norms: nn.ModuleDict = nn.ModuleDict({node_type: nn.LayerNorm(channels) for node_type in node_types})

    @override
    def forward(self, x_old: NodeTensors, x_new: NodeTensors) -> NodeTensors:
        """Normalize residual updates and keep nodes that received no messages."""
        out: NodeTensors = {}

        for node_type, x in x_old.items():
            if node_type in x_new:
                out[node_type] = cast(Tensor, self.norms[node_type](x + x_new[node_type]))
            else:
                # If a node type receives no messages in this layer,
                # keep it unchanged.
                out[node_type] = x

        return out


class GNNBlock(nn.Module):
    """Project node types and pass messages along each configured edge type."""

    def __init__(
        self,
        node_types: Mapping[str, FeatureSpec],
        edge_types: Mapping[EdgeKey, FeatureSpec],
        num_gnn_layers: int,
        out_channels: int,
        hidden_channels: int | None = None,
        conv_cls: Callable[..., gnn.MessagePassing] = gnn.GENConv,
        aggr: str = "sum",
        activation: nn.Module | None = None,
        use_residual: bool = True,
        conv_kwargs: Mapping[str, object] | None = None,
    ) -> None:
        """
        Build distinct convolutions for each relation in each layer.

        Args:
            node_types:
                Dict like:
                {
                    "Global": {"size": 10, "attributes": [...]},
                    "Unit": {"size": 37, "attributes": [...]},
                    ...
                }

            edge_types:
                Dict like:
                {
                    ("Global", "Has", "Player"): {"size": 0, "attributes": []},
                    ("Hex", "Adjacent", "Hex"): {"size": 6, "attributes": [...]},
                    ...
                }

            num_gnn_layers:
                Number of message passing layers.

            out_channels:
                Output embedding size for every node type.

            hidden_channels:
                Internal embedding size. Defaults to out_channels.

            conv_cls:
                Message-passing layer class. Default: GENConv.

            aggr:
                HeteroConv aggregation over multiple relations targeting
                the same node type.

            activation:
                Activation module. Defaults to LeakyReLU.

            use_residual:
                Whether to use residual connections and LayerNorm.

            conv_kwargs:
                Extra kwargs passed to conv_cls.
        """
        super().__init__()

        assert num_gnn_layers >= 1

        if hidden_channels is None:
            hidden_channels = out_channels

        if activation is None:
            activation = nn.LeakyReLU()

        if conv_kwargs is None:
            conv_kwargs = {}

        self.node_types: Mapping[str, FeatureSpec] = node_types
        self.edge_types: Mapping[EdgeKey, FeatureSpec] = edge_types
        self.num_gnn_layers: int = num_gnn_layers
        self.hidden_channels: int = hidden_channels
        self.out_channels: int = out_channels
        self.use_residual: bool = use_residual

        # 1. Encode all node types into common hidden dimensionality.
        self.node_encoder: DictModule = DictModule(
            {node_type: nn.Linear(info["size"], hidden_channels) for node_type, info in node_types.items()}
        )

        # 2. Build hetero GNN layers.
        self.convs: nn.ModuleList = nn.ModuleList()
        self.norms: nn.ModuleList = nn.ModuleList()
        self.activations: nn.ModuleList = nn.ModuleList()

        for layer_idx in range(num_gnn_layers):
            is_last = layer_idx == num_gnn_layers - 1
            layer_out_channels = out_channels if is_last else hidden_channels

            conv_dict: dict[EdgeKey, gnn.MessagePassing] = {}

            for edge_type, edge_info in edge_types.items():
                edge_dim = edge_info["size"]

                kwargs = dict(conv_kwargs)

                if edge_dim > 0:
                    kwargs["edge_dim"] = edge_dim

                # For heterogeneous/bipartite relations, use tuple input sizes.
                # Since all node embeddings are already projected to hidden_channels,
                # both source and destination use hidden_channels.
                conv_dict[edge_type] = conv_cls(
                    in_channels=(hidden_channels, hidden_channels),
                    out_channels=layer_out_channels,
                    **kwargs,
                )

            self.convs.append(gnn.HeteroConv(conv_dict, aggr=aggr))

            if not is_last:
                self.activations.append(HeteroActivation(activation))
            else:
                self.activations.append(nn.Identity())

            if use_residual and hidden_channels == layer_out_channels:
                self.norms.append(HeteroResidualNorm(self.node_types, hidden_channels))
            else:
                self.norms.append(nn.Identity())

            hidden_channels = layer_out_channels

    @staticmethod
    def _clean_edge_attr_dict(edge_attr_dict: dict[EdgeKey, Tensor | None] | None) -> dict[EdgeKey, Tensor] | None:
        """
        PyG usually expects edge_attr only for relations whose conv has edge_dim.

        If an edge type has no attributes, it is better to pass None / omit it.
        This method removes zero-width edge attributes.
        """
        if edge_attr_dict is None:
            return None

        cleaned: dict[EdgeKey, Tensor] = {}

        for edge_type, edge_attr in edge_attr_dict.items():
            if edge_attr is None:
                continue

            if edge_attr.dim() == 2 and edge_attr.size(-1) == 0:
                continue

            cleaned[edge_type] = edge_attr

        return cleaned

    @override
    def forward(self, hdata: HeteroData) -> NodeTensors:
        """Run message passing and return the final embeddings by node type."""
        x_dict = cast(NodeTensors, self.node_encoder(cast(NodeTensors, hdata.x_dict)))
        edge_index_dict = cast(dict[EdgeKey, Tensor], hdata.edge_index_dict)
        edge_attr_dict = self._clean_edge_attr_dict(
            cast(dict[EdgeKey, Tensor | None] | None, getattr(hdata, "edge_attr_dict", None))
        )

        for conv, norm, activation in zip(self.convs, self.norms, self.activations, strict=True):
            x_old = x_dict

            if edge_attr_dict is not None:
                x_new = cast(NodeTensors, conv(x_dict, edge_index_dict, edge_attr_dict=edge_attr_dict))
            else:
                x_new = cast(NodeTensors, conv(x_dict, edge_index_dict))

            if isinstance(norm, HeteroResidualNorm):
                x_dict = cast(NodeTensors, norm(x_old, x_new))
            else:
                x_dict = x_new

            x_dict = cast(NodeTensors, activation(x_dict))

        return x_dict


class GNNModel(nn.Module):
    """Share a heterogeneous GNN between the policy and value heads."""

    def __init__(
        self,
        node_types: Mapping[str, FeatureSpec],
        edge_types: Mapping[EdgeKey, FeatureSpec],
        config: Mapping[str, object],
    ) -> None:
        super().__init__()

        out_channels = cast(int, config["gnn_out_channels"])
        policy_channels = cast(int, config["policy_head_hidden_channels"])
        value_channels = cast(int, config["value_head_hidden_channels"])
        conv_name = cast(str, config.get("gnn_conv_cls", "GENConv"))
        self.gnn: GNNBlock = GNNBlock(
            node_types=node_types,
            edge_types=edge_types,
            num_gnn_layers=cast(int, config["gnn_num_layers"]),
            hidden_channels=cast(int, config["gnn_hidden_channels"]),
            out_channels=out_channels,
            conv_cls=cast(Callable[..., gnn.MessagePassing], getattr(gnn, conv_name)),
            conv_kwargs=cast(Mapping[str, object], config["gnn_conv_kwargs"]),
        )

        self.policy_head: nn.Sequential = nn.Sequential(
            nn.LayerNorm(out_channels),
            nn.Linear(out_channels, policy_channels),
            nn.LeakyReLU(),
            nn.Linear(policy_channels, policy_channels),
            nn.LeakyReLU(),
            nn.Linear(policy_channels, 1),
        )

        self.value_head: nn.Sequential = nn.Sequential(
            nn.LayerNorm(out_channels),
            nn.Linear(out_channels, value_channels),
            nn.LeakyReLU(),
            nn.Linear(value_channels, value_channels),
            nn.LeakyReLU(),
            nn.Linear(value_channels, 1),
        )

    @staticmethod
    def process_flat_logits(
        active_logits: Tensor,
        active_batch_index: Tensor,
        active_local_action_ids: Tensor,
        batch_size: int,
        b_action: Tensor | None,
        deterministic: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return selected local actions, log probabilities, and graph entropies."""
        if b_action is not None:
            return GNNModel._process_flat_logits_train(
                active_logits=active_logits,
                active_batch_index=active_batch_index,
                active_local_action_ids=active_local_action_ids,
                batch_size=batch_size,
                b_action=b_action,
            )

        if deterministic:
            return GNNModel._process_flat_logits_deterministic(
                active_logits=active_logits,
                active_batch_index=active_batch_index,
                active_local_action_ids=active_local_action_ids,
                batch_size=batch_size,
            )

        return GNNModel._process_flat_logits_sample(
            active_logits=active_logits,
            active_batch_index=active_batch_index,
            active_local_action_ids=active_local_action_ids,
            batch_size=batch_size,
        )

    @staticmethod
    def _process_flat_logits_deterministic(
        active_logits: Tensor,
        active_batch_index: Tensor,
        active_local_action_ids: Tensor,
        batch_size: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        probs = gnn_softmax(active_logits, active_batch_index)
        log_probs_all = torch.log(probs.clamp_min(1e-12))

        entropy = scatter_sum(
            -probs * log_probs_all,
            active_batch_index,
            dim=0,
            dim_size=batch_size,
        )

        _, argmax_flat_pos = scatter_max(
            active_logits,
            active_batch_index,
            dim=0,
            dim_size=batch_size,
        )

        b_action = active_local_action_ids[argmax_flat_pos]
        b_logprob = log_probs_all[argmax_flat_pos]

        return b_action, b_logprob, entropy

    @staticmethod
    def _process_flat_logits_sample(
        active_logits: Tensor,
        active_batch_index: Tensor,
        active_local_action_ids: Tensor,
        batch_size: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        device = active_logits.device

        counts = torch.bincount(active_batch_index, minlength=batch_size)
        max_actions = int(counts.max().item())

        padded_logits = torch.full(
            (batch_size, max_actions),
            -torch.inf,
            device=device,
            dtype=active_logits.dtype,
        )

        padded_action_ids = torch.full(
            (batch_size, max_actions),
            -1,
            device=device,
            dtype=active_local_action_ids.dtype,
        )

        local_pos = torch.arange(active_logits.numel(), device=device) - torch.repeat_interleave(
            torch.cumsum(counts, dim=0) - counts,
            counts,
        )

        padded_logits[active_batch_index, local_pos] = active_logits
        padded_action_ids[active_batch_index, local_pos] = active_local_action_ids

        dist = Categorical(logits=padded_logits)

        sampled_pos = dist.sample()

        b_action = padded_action_ids[
            torch.arange(batch_size, device=device),
            sampled_pos,
        ]

        b_logprob = cast(Tensor, dist.log_prob(sampled_pos))
        entropy = dist.entropy()

        return b_action, b_logprob, entropy

    @staticmethod
    def _process_flat_logits_train(
        active_logits: Tensor,
        active_batch_index: Tensor,
        active_local_action_ids: Tensor,
        batch_size: int,
        b_action: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        probs = gnn_softmax(active_logits, active_batch_index)
        log_probs_all = torch.log(probs.clamp_min(1e-12))

        b_entropy = scatter_sum(
            -probs * log_probs_all,
            active_batch_index,
            dim=0,
            dim_size=batch_size,
        )

        chosen_mask = active_local_action_ids == b_action[active_batch_index]

        if not torch.all(torch.bincount(active_batch_index[chosen_mask], minlength=batch_size) == 1):
            raise RuntimeError("Each batch item must have exactly one matching action.")

        chosen_batch = active_batch_index[chosen_mask]
        b_logprob = torch.empty(batch_size, device=active_logits.device, dtype=log_probs_all.dtype)
        b_logprob[chosen_batch] = log_probs_all[chosen_mask]

        return b_action, b_logprob, b_entropy

    @override
    def forward(
        self, hdata: HeteroData, b_action: Tensor | None = None, deterministic: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run both heads and select or score a local action for each graph."""
        gnn_out = cast(NodeTensors, self.gnn(hdata))
        b_value = self._forward_value(gnn_out)
        b_action, b_logprob, b_entropy = self._forward_policy(gnn_out, hdata, b_action, deterministic)
        return b_value, b_action, b_logprob, b_entropy

    def forward_value(self, hdata: HeteroData) -> Tensor:
        """Return the raw value for each graph."""
        return self._forward_value(cast(NodeTensors, self.gnn(hdata)))

    def forward_policy(
        self, hdata: HeteroData, b_action: Tensor | None = None, deterministic: bool = False
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Select or score local actions without running the value head."""
        gnn_out = cast(NodeTensors, self.gnn(hdata))
        b_action, b_logprob, b_entropy = self._forward_policy(gnn_out, hdata, b_action, deterministic)
        return b_action, b_logprob, b_entropy

    def forward_action_logits(self, hdata: HeteroData) -> ActionRows:
        """Return flat legal logits, graph indices, local action IDs, and graph count."""
        return self._get_active_logits(cast(NodeTensors, self.gnn(hdata)), hdata)

    def forward_policy_value(self, hdata: HeteroData) -> tuple[ActionRows, Tensor]:
        """Return legal action rows and value from a shared GNN pass."""
        gnn_out = cast(NodeTensors, self.gnn(hdata))
        return self._get_active_logits(gnn_out, hdata), self._forward_value(gnn_out)

    def _forward_value(self, gnn_out: NodeTensors) -> Tensor:
        return cast(Tensor, self.value_head(gnn_out["Global"]))

    def _forward_policy(
        self,
        gnn_out: NodeTensors,
        hdata: HeteroData,
        b_action: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        (
            active_logits,
            active_batch_index,
            active_local_action_ids,
            batch_size,
        ) = self._get_active_logits(gnn_out, hdata)

        b_action, b_logprob, b_entropy = GNNModel.process_flat_logits(
            active_logits=active_logits,
            active_batch_index=active_batch_index,
            active_local_action_ids=active_local_action_ids,
            batch_size=batch_size,
            b_action=b_action,
            deterministic=deterministic,
        )

        return b_action, b_logprob, b_entropy

    def _get_active_logits(self, gnn_out: NodeTensors, hdata: HeteroData) -> ActionRows:
        action_embeddings = gnn_out["Action"]
        action = cast(NodeStorage, hdata["Action"])
        active_global_ids = cast(Tensor, action["active_global_ids"])
        active_batch_index = cast(Tensor, action["active_batch_index"])
        active_local_action_ids = cast(Tensor, action["active_local_action_ids"])
        batch_size = cast(Tensor, hdata["num_active_actions"]).numel()

        active_embeddings = action_embeddings[active_global_ids]
        active_logits = cast(Tensor, self.policy_head(active_embeddings)).squeeze(-1)

        return active_logits, active_batch_index, active_local_action_ids, batch_size
