"""Tests for the frozen battle split and policy-distillation metrics."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import distill_probe
from .actors import Sample, SearchMoves
from .distill_probe import fit_policy, score_policy, split_battles, target_weights
from .inference import GNNInference

if TYPE_CHECKING:
    from ..gnn_model import GNNModel, Observation


def sample(greedy: int, played: int) -> Sample:
    """Build a two-action position whose soft target favors slot zero."""
    return Sample(
        cast("Observation", {}), 0, np.array([0.75, 0.25], dtype=np.float32), 0.0, SearchMoves(greedy, played)
    )


class DistillProbeTest(unittest.TestCase):
    """Check that both arms can share data without leakage or label mix-ups."""

    def test_splits_whole_battles(self) -> None:
        """Keep every position from a battle on the same side of the split."""
        battles = [[sample(0, 1) for _ in range(i)] for i in range(1, 6)]
        data = split_battles(battles, "teacher", holdout_games=2, seed=1)
        self.assertEqual(len(data.holdout), 2)
        self.assertEqual(len(data.train), 3)
        self.assertCountEqual([id(b) for b in data.train + data.holdout], [id(b) for b in battles])

    def test_hard_target_uses_played_slot_not_soft_argmax(self) -> None:
        """Do not mutate the soft label used by the other arm."""
        position = sample(0, 1)
        np.testing.assert_array_equal(target_weights(position, hard=True), [0, 1])
        np.testing.assert_array_equal(target_weights(position, hard=False), [0.75, 0.25])

    def test_policy_update_follows_the_selected_label(self) -> None:
        """The two losses must move identical starting logits in opposite directions."""
        for hard in (False, True):
            with self.subTest(hard=hard):
                model = torch.nn.Module()
                logits = torch.nn.Parameter(torch.zeros(2))
                model.register_parameter("logits", logits)
                with (
                    patch.object(
                        model,
                        "forward_action_logits",
                        create=True,
                        return_value=(logits, torch.zeros(2, dtype=torch.long), None, 1),
                    ),
                    patch.object(distill_probe, "graph_batch"),
                ):
                    fit_policy(
                        cast("GNNModel", model),
                        [sample(0, 1)],
                        hard=hard,
                        device="cpu",
                        updates=1,
                        batch_size=1,
                        learning_rate=0.01,
                        seed=1,
                    )
                self.assertEqual(int(logits.detach().argmax()), int(hard))

    def test_scores_changed_and_unchanged_separately(self) -> None:
        """Report agreement only within each group, including group size."""
        inference = Mock(return_value=[np.array([0.0, 1.0], dtype=np.float32)] * 2)
        scores = score_policy(cast(GNNInference, inference), [sample(0, 1), sample(0, 0)], batch_size=2)
        self.assertEqual((scores["changed_positions"], scores["changed_agreement"]), (1, 1.0))
        self.assertEqual((scores["unchanged_positions"], scores["unchanged_agreement"]), (1, 0.0))
