"""Exercise graph batching and the v16 GNN on CPU without VCMI."""

import unittest
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from .gaz.inference import GNNInference, InferenceProfile, graph_batch
from .gnn_model import EdgeKey, FeatureSpec, GNNModel, Observation, add_action_active_local_ids, batch_observations


def _observation(num_actions: int, legal_actions: list[int]) -> Observation:
    actions = np.arange(num_actions, dtype=np.int64)
    zeros = np.zeros_like(actions)
    edge_attrs = np.empty((num_actions, 0), dtype=np.float32)
    return {
        "active_action_ids": np.array(legal_actions, dtype=np.int64),
        "nodes": {
            "Global": np.ones((1, 2), dtype=np.float32),
            "Action": np.arange(num_actions * 2, dtype=np.float32).reshape(num_actions, 2),
        },
        "edges": {
            ("Global", "To", "Action"): {"index": np.stack((zeros, actions)), "attrs": edge_attrs},
            ("Action", "To", "Global"): {"index": np.stack((actions, zeros)), "attrs": edge_attrs},
        },
    }


class GNNModelTest(unittest.TestCase):
    """Verify that forward passes preserve the order and graph of each legal action."""

    def test_ragged_policy_and_value(self) -> None:
        """Keep graph offsets separate when the legal action counts differ."""
        node_types: dict[str, FeatureSpec] = {"Global": {"size": 2}, "Action": {"size": 2}}
        edge_types: dict[EdgeKey, FeatureSpec] = {
            ("Global", "To", "Action"): {"size": 0},
            ("Action", "To", "Global"): {"size": 0},
        }
        config: dict[str, object] = {
            "gnn_num_layers": 2,
            "gnn_hidden_channels": 4,
            "gnn_out_channels": 2,
            "gnn_conv_kwargs": {},
            "policy_head_hidden_channels": 4,
            "value_head_hidden_channels": 4,
        }
        model = GNNModel(node_types, edge_types, config).eval()
        observations = [_observation(3, [2, 0]), _observation(2, [1])]
        batch = batch_observations(observations, "cpu")
        add_action_active_local_ids(batch)

        with torch.inference_mode():
            (logits, graph_indices, local_ids, graph_count), values = model.forward_policy_value(batch)
            self.assertEqual(logits.shape, (3,))
            self.assertEqual(graph_count, 2)
            self.assertEqual(values.shape, (2, 1))
            torch.testing.assert_close(graph_indices, torch.tensor([0, 0, 1]))
            torch.testing.assert_close(local_ids, torch.tensor([2, 0, 1]))
            torch.testing.assert_close(model.forward_value(batch), values)
            torch.testing.assert_close(model.forward_action_logits(batch)[0], logits)
            (prepared_logits, prepared_graphs, prepared_ids, prepared_count), prepared_values = (
                model.forward_policy_value(graph_batch(observations, "cpu"))
            )
            self.assertEqual(prepared_count, graph_count)
            torch.testing.assert_close(prepared_graphs, graph_indices)
            torch.testing.assert_close(prepared_ids, local_ids)
            torch.testing.assert_close(prepared_logits, logits)
            torch.testing.assert_close(prepared_values, values)

            chosen, log_probs, _ = model.forward_policy(batch, deterministic=True)
            self.assertIn(int(chosen[0]), (0, 2))
            self.assertEqual(int(chosen[1]), 1)
            torch.testing.assert_close(model.forward_policy(batch, b_action=chosen)[1], log_probs)

        profile = InferenceProfile()
        predict = GNNInference(model, "cpu", profile=profile)
        predicted = cast(list[tuple[NDArray[np.float32], np.float32]], predict("policy_value", observations))
        np.testing.assert_allclose(np.concatenate([part for part, _ in predicted]), logits.numpy())
        np.testing.assert_allclose([score for _, score in predicted], values.flatten().tanh().numpy())
        predict_unprofiled = GNNInference(model, "cpu")
        by_graph = cast(list[NDArray[np.float32]], predict_unprofiled("policy", observations))
        np.testing.assert_allclose(np.concatenate(by_graph), logits.numpy())
        predicted_values = cast(NDArray[np.float32], predict_unprofiled("value", observations))
        np.testing.assert_allclose(predicted_values, values.flatten().numpy())
        predict("policy", observations[:1])
        self.assertEqual(profile.forward_calls, 2)
        self.assertEqual(profile.forward_graphs, 3)
        self.assertGreater(profile.collation_seconds, 0)
        self.assertGreater(profile.forward_host_seconds, 0)
        self.assertEqual(profile.cuda_forward_seconds, 0)
