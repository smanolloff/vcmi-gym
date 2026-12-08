"""Check standalone GAZ configuration and CLI precedence."""

import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from .model import load_config
from .run_io import S3Destination
from .train import parse_args


class TrainingConfigTest(unittest.TestCase):
    """Verify config loading without starting workers or external services."""

    def test_standalone_config_and_cli_overrides(self) -> None:
        """Use JSON values, CLI overrides in both boolean directions, and argparse converters."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gaz.json"
            path.write_text(
                json.dumps(
                    {
                        "training": {
                            "output_dir": "out",
                            "iterations": None,
                            "games": 12,
                            "workers": 4,
                            "depth": 8,
                            "q_min_span": 0.1,
                            "value_target": "remaining",
                            "value_warmup_iterations": 3,
                            "dry_run": True,
                            "profile": False,
                            "root_batching": True,
                            "s3_uri": "s3://checkpoints/gaz/run",
                            "eval_mode": "greedy",
                        },
                        "model": {"gnn_hidden_channels": 128},
                        "environment": {"mapname": "gym/ml-mini.vmap", "mirror_armies": True},
                    }
                )
            )
            args = parse_args(
                [
                    "--config",
                    str(path),
                    "--depth",
                    "4",
                    "--q-min-span",
                    "0.2",
                    "--no-dry-run",
                    "--profile",
                    "--no-root-batching",
                    "--map",
                    "gym/ml-eval.vmap",
                ]
            )
            model, env = load_config(args.config, args.env_index, args.map)

        self.assertEqual((args.games, args.workers, args.depth), (12, 4, 4))
        self.assertEqual((args.q_min_span, args.value_target, args.value_warmup_iterations), (0.2, "remaining", 3))
        self.assertEqual((args.output_dir, args.iterations, args.eval_mode), (Path("out"), None, "greedy"))
        self.assertEqual((args.dry_run, args.profile, args.root_batching), (False, True, False))
        self.assertEqual(args.s3_uri, S3Destination("checkpoints", "gaz/run"))
        self.assertEqual(model, {"gnn_hidden_channels": 128})
        self.assertEqual(env["mapname"], "gym/ml-eval.vmap")
        self.assertEqual(env["ignored_edges"], [])
        self.assertIs(env["mirror_armies"], True)

    def test_rejects_unknown_option_and_wrong_json_type(self) -> None:
        """Reject typos and boolean strings before training starts."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gaz.json"
            for settings, message in (
                ({"gaems": None}, "unknown training option"),
                ({"wandb": "false"}, "must be true or false"),
            ):
                with self.subTest(settings=settings), redirect_stderr(io.StringIO()) as stderr:
                    path.write_text(json.dumps({"training": settings}))
                    with self.assertRaises(SystemExit) as raised:
                        parse_args(["--config", str(path), "--output-dir", "out"])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
