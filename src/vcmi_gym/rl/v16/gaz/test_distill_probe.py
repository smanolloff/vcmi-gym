"""Tests for the frozen battle split and policy-distillation metrics."""

from __future__ import annotations

import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import distill_probe
from .actors import Sample, SearchMoves
from .distill_probe import (
    ProbeData,
    fit_policy,
    policy_kl,
    save_rollout_report,
    score_policy,
    split_battles,
    target_weights,
)
from .rollouts import Branch, RolloutPair, TeacherBranch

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

    def test_anchor_only_replaces_targets_where_search_kept_greedy(self) -> None:
        """Keep the search signal on overrides and the full warm-start distribution elsewhere."""
        logits = np.array([0.0, log(3.0)], dtype=np.float32)
        np.testing.assert_allclose(target_weights(sample(1, 1), hard=False, anchor_logits=logits), [0.25, 0.75])
        np.testing.assert_array_equal(target_weights(sample(1, 0), hard=False, anchor_logits=logits), [0.75, 0.25])
        np.testing.assert_array_equal(target_weights(sample(1, 0), hard=True, anchor_logits=logits), [1, 0])

    def test_verified_teacher_labels_the_third_action_and_anchors_unverified_moves(self) -> None:
        """Use the measured teacher action, not the action chosen during collection."""
        obs = cast("Observation", {"active_action_ids": np.array([3, 5, 42], dtype=np.int64)})
        logits = np.zeros(3, dtype=np.float32)
        position = Sample(obs, 0, np.full(3, 1 / 3, dtype=np.float32), 0.0, SearchMoves(0, 1))
        greedy = Branch(0, False, 2)
        search = Branch(0.1, False, 2)
        for teacher_outcome, verified in (
            (Branch(0.2, False, 2), True),
            (Branch(0.2, True, 2), False),
            (Branch(0.005, False, 2), False),
        ):
            with self.subTest(teacher_outcome=teacher_outcome):
                paired = replace(position, rollout_pair=RolloutPair(greedy, search, TeacherBranch(42, teacher_outcome)))
                got = target_weights(paired, hard=False, anchor_logits=logits, verified_gain=0.01)
                np.testing.assert_allclose(got, [0, 0, 1] if verified else [1 / 3] * 3)
                scores = score_policy([paired], [np.array([0, 0, 1], dtype=np.float32)], [logits], verified_gain=0.01)
                self.assertEqual(scores["verified_teacher_matches"], int(verified))

    def test_policy_update_follows_the_selected_label(self) -> None:
        """The two losses must move identical starting logits in opposite directions."""
        for hard in (False, True):
            with self.subTest(hard=hard):
                model = torch.nn.Module()
                logits = torch.nn.Parameter(torch.zeros(2))
                model.register_parameter("logits", logits)
                on_update = Mock()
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
                        on_update=on_update,
                    )
                on_update.assert_called_once_with(1)
                self.assertEqual(int(logits.detach().argmax()), int(hard))

    def test_scores_changed_and_unchanged_separately(self) -> None:
        """Report agreement only within each group, including group size."""
        student = np.array([0.0, 1.0], dtype=np.float32)
        teacher = np.array([1.0, 0.0], dtype=np.float32)
        scores = score_policy([sample(0, 1), sample(0, 0)], [student] * 2, [teacher, student])
        self.assertEqual((scores["changed_positions"], scores["changed_agreement"]), (1, 1.0))
        self.assertEqual((scores["unchanged_positions"], scores["unchanged_agreement"]), (1, 0.0))
        self.assertGreater(scores["changed_mean_kl_from_warm_start"], 0)
        self.assertEqual(scores["unchanged_mean_kl_from_warm_start"], 0)

    def test_rollout_report_preserves_the_split_and_exports_margins(self) -> None:
        """Expose known search wins and losses without mixing the split-specific filters."""
        obs = cast("Observation", {"active_action_ids": np.array([3, 5], dtype=np.int64)})
        better = RolloutPair(Branch(0, False, 2), Branch(0.2, False, 2))
        worse = RolloutPair(Branch(0, False, 2), Branch(-0.2, False, 2))
        data = ProbeData(
            "teacher",
            [[replace(sample(1, 0), observation=obs, rollout_pair=better)]],
            [[replace(sample(0, 1), observation=obs, rollout_pair=worse)]],
        )
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            out = Path(directory)
            metrics: dict[str, object] = {}
            save_rollout_report(data, out, metrics)
            summary = cast(dict[str, object], metrics["paired_rollouts"])
            self.assertEqual(summary["complete_pairs"], 2)
            self.assertEqual(summary["battle_bootstrap_95_interval"], [-0.2, 0.2])
            rows = cast(list[dict[str, object]], json.loads((out / "rollout_pairs.json").read_text()))
            self.assertEqual(
                [(row["split"], row["target_probability_margin"]) for row in rows], [("train", 0.5), ("holdout", -0.5)]
            )

    def test_policy_kl_uses_warm_start_as_reference(self) -> None:
        """Use the warm-start probabilities to weight the log ratios."""
        teacher = np.log(np.array([0.75, 0.25], dtype=np.float32))
        student = np.log(np.array([0.5, 0.5], dtype=np.float32))
        self.assertAlmostEqual(policy_kl(teacher, student), 0.75 * log(1.5) + 0.25 * log(0.5))
        self.assertAlmostEqual(policy_kl(teacher, teacher + np.float32(2.0)), 0.0)
