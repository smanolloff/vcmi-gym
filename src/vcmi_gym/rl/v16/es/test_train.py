import json
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier, Lock
from typing import cast

import pytest
import torch
from torch import Tensor, nn

from vcmi_gym.rl.v16.es import train as es
from vcmi_gym.rl.v16.es.distributed import PairQueue
from vcmi_gym.rl.v16.gaz.evaluate import MatchOptions
from vcmi_gym.rl.v16.gaz.inference import GNNInference
from vcmi_gym.rl.v16.gaz.tree import SearchConfig
from vcmi_gym.rl.v16.gnn_model import GNNModel


def test_mirrored_gradient() -> None:
    """Mirrored linear fitness yields the expected ascent direction and scale."""
    center = torch.tensor([1.0, -2.0])
    slope = torch.tensor([0.75, -0.5])
    seeds = [7, 8, 9]
    noise = torch.stack([es.direction_noise(center, seed) for seed in seeds])
    differences = (center + 0.1 * noise) @ slope - (center - 0.1 * noise) @ slope
    scores = [float(difference.item()) for difference in differences]
    gradient, changed = es.estimate_gradient(center, list(zip(seeds, scores, strict=True)), 0.1)
    torch.testing.assert_close(gradient, noise.T @ (noise @ slope) / 3)
    assert changed == 3


def test_tied_fitness() -> None:
    """Constant fitness yields no update signal."""
    gradient, changed = es.estimate_gradient(torch.zeros(2), [(7, 0.0), (8, 0.0)], 0.01)
    assert changed == 0
    torch.testing.assert_close(gradient, torch.zeros(2))


class ToyModel(nn.Module):
    """Small model with the same head boundary as the real GNN."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk: nn.Linear = nn.Linear(1, 1)
        self.policy_head: nn.Linear = nn.Linear(1, 1)
        self.value_head: nn.Linear = nn.Linear(1, 1)


@pytest.mark.parametrize("wandb", [False, True])
def test_cli_trains_only_policy_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], wandb: bool
) -> None:
    """Check seed pairing, the frozen opponent, and the saved checkpoint end to end without VCMI."""
    original = cast(dict[str, Tensor], ToyModel().state_dict())
    model_path = tmp_path / "initial.pt"
    torch.save(original, model_path)
    output = tmp_path / "run"
    seeds: list[int] = []
    candidate_weights: list[Tensor] = []
    logged: list[dict[str, int | float]] = []
    lifecycle: list[str] = []
    definitions: list[tuple[str, str | None]] = []

    class Tracker:
        """Record coordinator logging without a W&B account."""

        id: str = "test-run"
        entity: str = "test-team"

        def define_metric(self, name: str, *, step_metric: str | None = None) -> None:
            """Record a metric axis definition."""
            definitions.append((name, step_metric))

        def log(self, metrics: dict[str, int | float]) -> None:
            """Record one generation or held-out result."""
            logged.append(metrics)

    @contextmanager
    def open_wandb(**settings: object) -> Generator[Tracker]:
        assert wandb
        assert settings["project"] == "benchmarks"
        assert settings["group"] == "v16-es"
        assert settings["name"] == output.name
        config = cast(dict[str, dict[str, object]], settings["config"])
        assert config["training"]["objective"] == "efficiency"
        training = config["training"]
        assert training["eval_seed"] == es.EVAL_SEED_OFFSET + 4
        assert training["eval_progress_interval"] == 3
        assert training["output_dir"] == str(output)
        assert training["opponent_type"] == "checkpoint"
        assert training["opponent_weights"] is None
        assert training["resume"] is None
        assert set(config) == {"training", "model", "environment"}
        lifecycle.append("opened")
        try:
            yield Tracker()
        finally:
            lifecycle.append("closed")

    def load_model(_config: object, _edges: object, _device: str, weights: Path) -> GNNModel:
        assert weights == model_path
        model = ToyModel().eval()
        model.load_state_dict(original)
        return cast(GNNModel, cast(object, model))

    def run_arena(
        options: MatchOptions,
        _env: dict[str, object],
        candidate: GNNInference,
        baseline: GNNInference | None,
        _search: SearchConfig,
        mode: str,
        *,
        prefix: str = "",
    ) -> dict[str, object]:
        assert mode == "greedy"
        if options.seed >= es.EVAL_SEED_OFFSET:
            assert prefix.startswith("ES held-out evaluation") and options.progress_interval == 3
        else:
            assert not prefix and options.progress_interval == 0
        assert options.inference_batch == 3
        assert options.batch_wait_ms == 2.5
        assert baseline is not None and candidate.model is not baseline.model
        profile = candidate.profile
        assert profile is not None and profile is baseline.profile
        profile.forward_calls += len(seeds) % 2 + 1
        profile.forward_graphs += 4
        profile.forward_host_seconds += 0.006
        torch.testing.assert_close(baseline.model.state_dict(), original)
        vector = nn.utils.parameters_to_vector(candidate.model.policy_head.parameters()).detach()
        candidate_weights.append(vector)
        seeds.append(options.seed)
        return {"win_rate": 0.0, "mean_efficiency": vector[0].item(), "moves": 8, "cutoffs": 0}

    def load_config(_path: Path, _index: int, _map: str | None) -> tuple[dict[str, object], dict[str, object]]:
        return {}, {"ignored_edges": []}

    monkeypatch.setattr(es, "load_config", load_config)
    monkeypatch.setattr(es, "load_model", load_model)
    monkeypatch.setattr(es, "run_arena", run_arena)
    monkeypatch.setattr(es, "open_wandb", open_wandb)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "es.train",
            "--config",
            "config.json",
            "--weights",
            str(model_path),
            "--output-dir",
            str(output),
            "--iterations",
            "2",
            "--directions",
            "1",
            "--seed",
            "4",
            "--workers",
            "3",
            "--profile-inference",
            "--inference-batch",
            "3",
            "--batch-wait-ms",
            "2.5",
            "--eval-every",
            "2",
            "--eval-progress-interval",
            "3",
            *(["--wandb", "--wandb-project", "benchmarks"] if wandb else []),
        ],
    )
    es.main()

    eval_seed = es.EVAL_SEED_OFFSET + 4
    assert seeds == [eval_seed, 4, 4, 7, 7, eval_seed]
    before, plus1, minus1, plus2, minus2, after = candidate_weights
    torch.testing.assert_close((plus1 + minus1) / 2, before)
    assert ((plus2 + minus2) / 2)[0].item() > before[0].item()
    assert after[0].item() > before[0].item()
    checkpoint = cast(dict[str, Tensor], torch.load(output / "latest.pt", weights_only=True))
    torch.testing.assert_close(
        torch.cat([checkpoint["policy_head.weight"].flatten(), checkpoint["policy_head.bias"]]), after
    )
    torch.testing.assert_close(
        {key: value for key, value in checkpoint.items() if not key.startswith("policy_head.")},
        {key: value for key, value in original.items() if not key.startswith("policy_head.")},
    )
    torch.testing.assert_close(cast(dict[str, Tensor], torch.load(model_path, weights_only=True)), original)
    capture = capsys.readouterr()
    reports = [cast(dict[str, object], json.loads(line)) for line in capture.out.splitlines()]
    assert "ES held-out evaluation (before, iteration 0): starting 12 games on coordinator" in capture.err
    assert "ES held-out evaluation (after, iteration 2): finished in" in capture.err
    for line in capture.err.splitlines():
        if "ES " in line:
            assert line.startswith("[")
            assert datetime.fromisoformat(line[1:].split("]", 1)[0]).tzinfo == UTC
    assert all(datetime.fromisoformat(cast(str, row["timestamp"])).tzinfo == UTC for row in reports)
    assert [report["phase"] for report in reports] == ["before", "train", "train", "after"]
    assert reports[1]["objective"] == "efficiency"
    assert reports[1]["games"] == 8
    assert reports[1]["local_pair_workers"] == reports[1]["pair_workers"] == 1
    assert reports[1]["local_pairs"] == 1 and reports[1]["remote_pairs"] == 0
    assert reports[1]["inference_batch"] == 3
    assert reports[1]["batch_wait_ms"] == 2.5
    assert [report["forward_calls"] for report in reports] == [1, 3, 3, 2]
    assert reports[1]["forward_graphs"] == 8
    assert reports[1]["forward_seconds"] == pytest.approx(0.012)
    assert reports[1]["mean_forward_ms"] == pytest.approx(4.0)
    assert reports[1]["mean_forward_batch_size"] == pytest.approx(8 / 3)
    if wandb:
        assert lifecycle == ["opened", "closed"]
        assert definitions == [("iteration", None), ("train/*", "iteration"), ("eval/*", "iteration")]
        assert [row["iteration"] for row in logged] == [0, 1, 2, 2]
        assert logged[0]["eval/mean_efficiency"] == reports[0]["mean_efficiency"]
        assert logged[1]["train/remote_pairs"] == 0
        assert logged[1]["train/moves_per_second"] == reports[1]["moves_per_second"]
        assert logged[1]["train/mean_forward_ms"] == pytest.approx(4.0)
        assert logged[3]["eval/mean_efficiency"] == reports[3]["mean_efficiency"]
    else:
        assert not lifecycle and not logged


def test_concurrent_pairs_match_serial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run two pairs simultaneously with independent models and the same update as serial ES."""
    original = cast(dict[str, Tensor], ToyModel().state_dict())
    barrier = Barrier(2, timeout=5)
    lock = Lock()
    seen: dict[int, list[tuple[int, Tensor]]] = {}
    parallel = False

    def load_model(_config: object, _edges: object, _device: str, _weights: Path) -> GNNModel:
        model = ToyModel().eval()
        model.load_state_dict(original)
        return cast(GNNModel, cast(object, model))

    def load_config(_path: Path, _index: int, _map: str | None) -> tuple[dict[str, object], dict[str, object]]:
        return {}, {"ignored_edges": []}

    def run_arena(
        options: MatchOptions,
        _env: dict[str, object],
        candidate: GNNInference,
        baseline: GNNInference | None,
        _search: SearchConfig,
        _mode: str,
        *,
        prefix: str = "",
    ) -> dict[str, object]:
        assert not prefix and baseline is not None
        torch.testing.assert_close(baseline.model.state_dict(), original)
        vector = nn.utils.parameters_to_vector(candidate.model.policy_head.parameters()).detach()
        with lock:
            calls = seen.setdefault(id(candidate.model), [])
            calls.append((options.seed, vector))
            first = len(calls) == 1
        if parallel and first:
            barrier.wait()
        return {"win_rate": 0.0, "mean_efficiency": vector[0].item(), "moves": 8, "cutoffs": 0}

    monkeypatch.setattr(es, "load_config", load_config)
    monkeypatch.setattr(es, "load_model", load_model)
    monkeypatch.setattr(es, "run_arena", run_arena)
    checkpoints: list[dict[str, Tensor]] = []
    for workers in (1, 2):
        parallel = workers == 2
        seen.clear()
        output = tmp_path / str(workers)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "es.train",
                "--config",
                "config.json",
                "--weights",
                "initial.pt",
                "--output-dir",
                str(output),
                "--iterations",
                "1",
                "--directions",
                "2",
                "--eval-games",
                "0",
                "--pair-workers",
                str(workers),
            ],
        )
        es.main()
        checkpoints.append(cast(dict[str, Tensor], torch.load(output / "latest.pt", weights_only=True)))

    assert len(seen) == 2
    for calls in seen.values():
        (plus_seed, plus), (minus_seed, minus) = calls
        assert plus_seed == minus_seed == 1
        initial = torch.cat([original["policy_head.weight"].flatten(), original["policy_head.bias"]])
        torch.testing.assert_close((plus + minus) / 2, initial)
    torch.testing.assert_close(checkpoints[0], checkpoints[1], rtol=0, atol=0)


def test_resume_preserves_update_and_wandb_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Split training reproduces uninterrupted training and continues the same W&B axis."""
    initial = tmp_path / "initial.pt"
    original = cast(dict[str, Tensor], ToyModel().state_dict())
    torch.save(original, initial)
    logged: list[dict[str, int | float]] = []
    opens: list[tuple[object, object, object]] = []
    config_updates: list[dict[str, object]] = []
    seeds: list[int] = []

    class Config:
        """Record effective configs written to the resumed run."""

        def update(self, values: dict[str, object], *, allow_val_change: bool) -> None:
            """Check that runtime overrides may replace old config values."""
            assert allow_val_change
            config_updates.append(values)

    class Tracker:
        """In-memory W&B run."""

        id: str = "run-123"
        entity: str = "test-team"
        config: Config = Config()

        def define_metric(self, _name: str, *, step_metric: str | None = None) -> None:
            """Check custom iteration axes."""
            assert step_metric in (None, "iteration")

        def log(self, metrics: dict[str, int | float]) -> None:
            """Collect logged rows from both training segments."""
            logged.append(metrics)

    @contextmanager
    def open_wandb(**settings: object) -> Generator[Tracker]:
        opens.append((settings["run_id"], settings["entity"], settings["must_resume"]))
        yield Tracker()

    def load_model(_config: object, _edges: object, _device: str, weights: Path | None) -> GNNModel:
        model = ToyModel().eval()
        if weights is not None:
            assert weights == initial
            model.load_state_dict(original)
        return cast(GNNModel, cast(object, model))

    def load_config(_path: Path, _index: int, _map: str | None) -> tuple[dict[str, object], dict[str, object]]:
        return {}, {"ignored_edges": []}

    def run_arena(
        options: MatchOptions,
        _env: dict[str, object],
        candidate: GNNInference,
        baseline: GNNInference | None,
        _search: SearchConfig,
        _mode: str,
        *,
        prefix: str = "",
    ) -> dict[str, object]:
        assert baseline is not None
        assert bool(prefix) == (options.seed >= es.EVAL_SEED_OFFSET)
        torch.testing.assert_close(baseline.model.state_dict(), original)
        vector = nn.utils.parameters_to_vector(candidate.model.policy_head.parameters()).detach()
        seeds.append(options.seed)
        return {"win_rate": 0.0, "mean_efficiency": (vector[0] - 0.5 * vector[1]).item(), "moves": 8, "cutoffs": 0}

    monkeypatch.setattr(es, "load_config", load_config)
    monkeypatch.setattr(es, "load_model", load_model)
    monkeypatch.setattr(es, "run_arena", run_arena)
    monkeypatch.setattr(es, "open_wandb", open_wandb)

    def run(*flags: str) -> None:
        monkeypatch.setattr(sys, "argv", ["es.train", *flags])
        es.main()

    common = ["--config", "config.json", "--weights", str(initial), "--directions", "2", "--workers", "3"]
    full = tmp_path / "full"
    run(*common, "--output-dir", str(full), "--iterations", "3")
    full_seeds = [seed for seed in seeds if seed < es.EVAL_SEED_OFFSET]
    seeds.clear()
    split = tmp_path / "split"
    run(*common, "--output-dir", str(split), "--iterations", "1", "--wandb")
    (split / "latest.pt").unlink()
    run("--resume", str(split / "trainer.pt"), "--iterations", "2", "--eval-progress-interval", "5")

    assert len(config_updates) == 1
    updated = cast(dict[str, object], config_updates[0]["training"])
    assert updated["resume"] == str(split / "trainer.pt")
    assert updated["start_iteration"] == 1 and updated["iterations"] == 3
    assert updated["eval_progress_interval"] == 5
    assert opens == [(None, None, False), ("run-123", "test-team", True)]
    assert [row["iteration"] for row in logged] == [0, 1, 1, 2, 3, 3]
    assert [row["eval/seed"] for row in logged if "eval/seed" in row] == [es.EVAL_SEED_OFFSET + 1] * 3
    assert [seed for seed in seeds if seed < es.EVAL_SEED_OFFSET] == full_seeds
    expected = cast(es.TrainerState, torch.load(full / "trainer.pt", weights_only=True))
    actual = cast(es.TrainerState, torch.load(split / "trainer.pt", weights_only=True))
    assert actual["iteration"] == expected["iteration"] == 3
    assert actual["rng"] == expected["rng"]
    assert actual["wandb_run_id"] == "run-123" and actual["wandb_entity"] == "test-team"
    torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
    torch.testing.assert_close(actual["optimizer"], expected["optimizer"], rtol=0, atol=0)
    with pytest.raises(SystemExit) as exc:
        run("--resume", str(split / "trainer.pt"), "--workers", "2")
    assert exc.value.code == 2

    def until_interrupted(
        options: MatchOptions,
        env: dict[str, object],
        candidate: GNNInference,
        baseline: GNNInference | None,
        search: SearchConfig,
        mode: str,
        *,
        prefix: str = "",
    ) -> dict[str, object]:
        if options.seed == 31:  # First pair of generation 11.
            raise KeyboardInterrupt
        return run_arena(options, env, candidate, baseline, search, mode, prefix=prefix)

    monkeypatch.setattr(es, "run_arena", until_interrupted)
    logged.clear()
    with pytest.raises(SystemExit) as exc:
        run("--resume", str(split / "trainer.pt"))
    assert exc.value.code == 130
    assert [row["iteration"] for row in logged if "train/games" in row] == list(range(4, 11))
    assert [row["iteration"] for row in logged if "eval/mean_efficiency" in row] == [10]
    saved = cast(es.TrainerState, torch.load(split / "trainer.pt", weights_only=True))
    assert saved["iteration"] == 10


def test_distributed_training_overlaps_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Publish remote work before evaluation, then run only the remaining pairs locally."""
    config = tmp_path / "config.json"
    config.write_text("{}")
    weights = tmp_path / "initial.pt"
    original = cast(dict[str, Tensor], ToyModel().state_dict())
    torch.save(original, weights)
    queue: PairQueue[es.PairResult] | None = None
    events: list[str] = []
    fitness = es.Fitness(0, 0, 8, 0)

    @contextmanager
    def serve(
        _address: object, _token: str, broker: PairQueue[es.PairResult], *_args: object
    ) -> Generator[tuple[str, int]]:
        nonlocal queue
        queue = broker
        yield "127.0.0.1", 8765

    def load_model(_config: object, _edges: object, _device: str, _weights: Path) -> GNNModel:
        model = ToyModel().eval()
        model.load_state_dict(original)
        return cast(GNNModel, cast(object, model))

    def load_config(_path: Path, _index: int, _map: str | None) -> tuple[dict[str, object], dict[str, object]]:
        return {}, {"ignored_edges": []}

    def run_arena(
        options: MatchOptions,
        _env: dict[str, object],
        candidate: GNNInference,
        _baseline: GNNInference | None,
        _search: SearchConfig,
        _mode: str,
        *,
        prefix: str = "",
    ) -> dict[str, object]:
        assert queue is not None
        if options.seed < es.EVAL_SEED_OFFSET:
            assert options.seed == 1 and not prefix
            events.append("local")
        elif "after" in prefix:
            events.append("after")
            assert queue.claim() == (None, True)
        else:
            iteration = 1 if "before" in prefix else 2
            events.append(f"evaluation-{iteration - 1}")
            head = queue.head(iteration)
            assert head is not None
            snapshot = cast(dict[str, list[float]], json.loads(head))
            current = nn.utils.parameters_to_vector(candidate.model.policy_head.parameters()).detach()
            torch.testing.assert_close(torch.tensor(snapshot["weights"]), current)
            for index in range(iteration):
                job, done = queue.claim()
                assert not done and job is not None and (job.generation, job.index) == (iteration, index)
                assert queue.complete(job, es.PairResult(fitness, fitness, None))
                events.append(f"remote-{iteration}")
        return {"win_rate": 0.0, "mean_efficiency": 0.0, "moves": 8, "cutoffs": 0}

    monkeypatch.setenv("VCMI_ES_TOKEN", "test-token")
    monkeypatch.setattr(es, "serve", serve)
    monkeypatch.setattr(es, "load_config", load_config)
    monkeypatch.setattr(es, "load_model", load_model)
    monkeypatch.setattr(es, "run_arena", run_arena)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "es.train",
            "--listen",
            "127.0.0.1:8765",
            "--config",
            str(config),
            "--weights",
            str(weights),
            "--output-dir",
            str(tmp_path / "run"),
            "--iterations",
            "2",
            "--directions",
            "2",
            "--eval-every",
            "1",
        ],
    )
    es.main()

    assert events == ["evaluation-0", "remote-1", "local", "local", "evaluation-1", "remote-2", "remote-2", "after"]
    result = capsys.readouterr()
    reports = [cast(dict[str, object], json.loads(line)) for line in result.out.splitlines()]
    assert [row["phase"] for row in reports] == ["coordinator", "before", "train", "eval", "train", "after"]
    assert [row["local_pairs"] for row in reports if row["phase"] == "train"] == [1, 0]
    assert [row["remote_pairs"] for row in reports if row["phase"] == "train"] == [1, 2]
    assert "remote workers can train generation 2" in result.err
