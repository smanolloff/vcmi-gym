import json
import sys
from pathlib import Path
from threading import Barrier, Lock
from typing import cast

import pytest
import torch
from torch import Tensor, nn

from vcmi_gym.rl.v16.es import train as es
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


def test_cli_trains_only_policy_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check seed pairing, the frozen opponent, and the saved checkpoint end to end without VCMI."""
    original = cast(dict[str, Tensor], ToyModel().state_dict())
    model_path = tmp_path / "initial.pt"
    torch.save(original, model_path)
    output = tmp_path / "run"
    seeds: list[int] = []
    candidate_weights: list[Tensor] = []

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
    ) -> dict[str, object]:
        assert mode == "greedy"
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
        ],
    )
    es.main()

    assert seeds == [10, 4, 4, 7, 7, 10]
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
    reports = [cast(dict[str, object], json.loads(line)) for line in capsys.readouterr().out.splitlines()]
    assert [report["phase"] for report in reports] == ["before", "train", "train", "after"]
    assert reports[1]["objective"] == "efficiency"
    assert reports[1]["games"] == 8
    assert reports[1]["inference_batch"] == 3
    assert reports[1]["batch_wait_ms"] == 2.5
    assert [report["forward_calls"] for report in reports] == [1, 3, 3, 2]
    assert reports[1]["forward_graphs"] == 8
    assert reports[1]["forward_seconds"] == pytest.approx(0.012)
    assert reports[1]["mean_forward_ms"] == pytest.approx(4.0)
    assert reports[1]["mean_forward_batch_size"] == pytest.approx(8 / 3)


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
    ) -> dict[str, object]:
        assert baseline is not None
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
