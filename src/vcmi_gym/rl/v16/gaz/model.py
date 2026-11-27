"""Build the shared policy and value GNN for GAZ."""


def load_model(config, ignored_edges, device, weights=None):
    import torch

    from vcmi_gym.envs.v16 import VcmiEnv
    from vcmi_gym.rl.v15.gnn_model import GNNModel

    model = GNNModel(VcmiEnv.node_types(), VcmiEnv.filtered_edge_types(ignored_edges), config)
    if weights is not None:
        state = torch.load(weights, weights_only=True, map_location="cpu")
        load_model_state(model, state)
    return model.to(device).eval()


def load_model_state(model, state):
    from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

    # Older checkpoints store the GNN under a wrapper's `model` attribute.
    consume_prefix_in_state_dict_if_present(state, "model.")
    model.load_state_dict(state, strict=True)
