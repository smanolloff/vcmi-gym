"""Test training metrics and S3 checkpoint routing without network access."""

import unittest
from argparse import ArgumentTypeError
from pathlib import Path

from .run_io import flatten_metrics, interval_due, parse_s3_destination, upload_checkpoint


class _Uploads:
    def __init__(self) -> None:
        self.files: list[tuple[str, str, str]] = []

    def upload_file(self, filename: str, bucket: str, key: str, /) -> None:
        self.files.append((filename, bucket, key))

    def close(self) -> None:
        pass


class RunIOTest(unittest.TestCase):
    """Check metric names, archive cadence, and S3 object keys."""

    def test_flattens_iteration_metrics(self) -> None:
        """Keep numeric metrics and retain the hierarchy for W&B dashboards."""
        self.assertEqual(
            flatten_metrics(
                {
                    "iteration": 4,
                    "learner": {"policy_loss": 1.2},
                    "selfplay": {"inference": {"policy_value": {"graphs": 23}}},
                    "note": "not a metric",
                }
            ),
            {"iteration": 4, "learner/policy_loss": 1.2, "selfplay/inference/policy_value/graphs": 23},
        )

    def test_flattens_config_booleans_as_integer_metrics(self) -> None:
        """Do not send booleans or paths as W&B time-series values."""
        result = flatten_metrics(
            {"depth": 8, "root_batching": True, "model": {"dropout_enabled": False}, "weights": Path("latest.pt")},
            "config/",
        )
        self.assertEqual(result, {"config/depth": 8, "config/root_batching": 1, "config/model/dropout_enabled": 0})
        self.assertIs(type(result["config/root_batching"]), int)
        self.assertIs(type(result["config/model/dropout_enabled"]), int)

    def test_interval_includes_first_and_final_iterations(self) -> None:
        """Run both ends of an invocation even when its interval is long."""
        self.assertTrue(interval_due(None, 10, 30, final=False))
        self.assertFalse(interval_due(10, 39, 30, final=False))
        self.assertTrue(interval_due(10, 40, 30, final=False))
        self.assertTrue(interval_due(10, 11, 30, final=True))
        self.assertTrue(interval_due(10, 11, 0, final=False))

    def test_archive_contains_config_and_weights_before_resume_checkpoint(self) -> None:
        """Put the resumable file last in the iteration's object prefix."""
        destination = parse_s3_destination("s3://checkpoints/gaz/test-run/")
        client = _Uploads()
        upload_checkpoint(client, destination, 12, Path("output"), Path("input.json"))
        prefix = "gaz/test-run/iteration-000012"
        self.assertEqual(
            client.files,
            [
                ("input.json", "checkpoints", f"{prefix}/config.json"),
                (str(Path("output/latest.pt")), "checkpoints", f"{prefix}/latest.pt"),
                (str(Path("output/trainer.pt")), "checkpoints", f"{prefix}/trainer.pt"),
            ],
        )
        with self.assertRaisesRegex(ArgumentTypeError, "expected s3://bucket/run-prefix"):
            parse_s3_destination("s3://checkpoints")


if __name__ == "__main__":
    unittest.main()
