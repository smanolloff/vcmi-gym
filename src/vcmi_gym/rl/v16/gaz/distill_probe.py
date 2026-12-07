"""Compare soft and hard search targets on one frozen self-play dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import torch
from numpy.typing import NDArray

from .actors import Sample, SearchMoves, collect_games, game_workers
from .inference import GNNInference, graph_batch
from .learning import policy_loss
from .model import load_config, load_model
from .train import atomic_save
from .tree import SearchConfig

if TYPE_CHECKING:
    from ..gnn_model import GNNModel


@dataclass(frozen=True)
class ProbeData:
    """Frozen data with whole battles assigned to each split."""

    teacher_sha256: str
    train: list[list[Sample]]
    holdout: list[list[Sample]]


def split_battles(battles: list[list[Sample]], teacher_sha256: str, *, holdout_games: int, seed: int) -> ProbeData:
    """Select held-out battles without splitting their trajectories."""
    assert 0 < holdout_games < len(battles), (holdout_games, len(battles))
    indices = set(cast(Iterable[np.intp], np.random.default_rng(seed).permutation(len(battles))[:holdout_games]))
    return ProbeData(
        teacher_sha256,
        [battle for i, battle in enumerate(battles) if i not in indices],
        [battle for i, battle in enumerate(battles) if i in indices],
    )


def search_moves(sample: Sample) -> SearchMoves:
    """Get the move slots saved during probe collection."""
    moves = sample.search_moves
    assert moves is not None, "Missing search moves in probe sample"
    return moves


def target_weights(sample: Sample, *, hard: bool) -> NDArray[np.float32]:
    """Use the stored soft target or a one-hot target for the played move."""
    if not hard:
        return sample.policy.astype(np.float32, copy=False)
    weights = np.zeros(sample.policy.size, dtype=np.float32)
    weights[search_moves(sample).played] = 1.0
    return weights


def fit_policy(
    model: GNNModel,
    samples: list[Sample],
    *,
    hard: bool,
    device: str,
    updates: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    """Run policy-only updates, using the same minibatch RNG in both arms."""
    assert samples, "No multi-action training positions"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
    optimizer: torch.optim.Optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    weights = [target_weights(sample, hard=hard) for sample in samples]
    model.train()
    for _ in range(updates):
        indices = list(
            cast(Iterable[np.intp], rng.choice(len(samples), size=min(batch_size, len(samples)), replace=False))
        )
        batch = graph_batch([samples[i].observation for i in indices], device)
        target = torch.as_tensor(np.concatenate([weights[i] for i in indices]), device=device)
        optimizer.zero_grad(set_to_none=True)
        logits, graph_index, _, graph_count = model.forward_action_logits(batch)
        assert logits.shape == target.shape, (logits.shape, target.shape)
        torch.autograd.backward(policy_loss(logits.float(), graph_index, target, graph_count))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]
    model.eval()


def score_policy(inference: GNNInference, samples: list[Sample], *, batch_size: int) -> dict[str, int | float]:
    """Score held-out argmax agreement separately on changed and unchanged moves."""
    counts = {"changed": 0, "unchanged": 0}
    matches = {"changed": 0, "unchanged": 0}
    for offset in range(0, len(samples), batch_size):
        batch = samples[offset : offset + batch_size]
        rows = cast(list[NDArray[np.float32]], inference("policy", [s.observation for s in batch]))
        for sample, logits in zip(batch, rows, strict=True):
            moves = search_moves(sample)
            group = "changed" if moves.greedy != moves.played else "unchanged"
            counts[group] += 1
            matches[group] += int(np.argmax(logits)) == moves.played
    metrics: dict[str, int | float] = {}
    for group, count in counts.items():
        metrics[f"{group}_positions"] = count
        metrics[f"{group}_matches"] = matches[group]
        if count:
            metrics[f"{group}_agreement"] = matches[group] / count
    return metrics


class Options(Protocol):
    """Resolved CLI settings for collection and both fits."""

    config: Path
    weights: Path
    output_dir: Path
    reuse_dataset: Path | None
    device: str
    env_index: int
    seed: int
    games: int
    holdout_games: int
    workers: int
    simulations: int
    root_actions: int
    depth: int
    updates: int
    train_batch: int
    learning_rate: float


def run_probe(options: Options) -> None:
    """Collect once or reload a trusted split, fit both arms, and save results."""
    torch.set_num_threads(1)
    model_config, env_kwargs = load_config(options.config, options.env_index, None)
    ignored_edges = cast(list[list[str]], env_kwargs["ignored_edges"])
    with options.weights.open("rb") as source:
        teacher_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    teacher = load_model(model_config, ignored_edges, options.device, options.weights)
    options.output_dir.mkdir(parents=True, exist_ok=False)
    metrics: dict[str, object] = {"teacher_sha256": teacher_sha256}
    if options.reuse_dataset is not None:
        with options.reuse_dataset.open("rb") as source:
            data = ProbeData(*cast(tuple[str, list[list[Sample]], list[list[Sample]]], pickle.load(source)))
        assert data.teacher_sha256 == teacher_sha256, "Dataset was collected from a different checkpoint"
    else:
        battles: list[list[Sample]] = []

        def record(battle: Iterable[Sample]) -> None:
            battles.append(list(battle))
            print(f"Collected {len(battles)}/{options.games} battles", file=sys.stderr, flush=True)

        search = SearchConfig(options.simulations, options.root_actions, options.depth, gumbel_scale=0.0)
        with game_workers(dict(env_kwargs, seed=options.seed), workers=options.workers, max_moves=0) as actors:
            metrics["selfplay"] = collect_games(
                actors,
                GNNInference(teacher, options.device),
                search,
                games=options.games,
                max_batch=64,
                batch_wait=0.001,
                record_moves=True,
                target_diagnostics=True,
                on_game=record,
            )
        data = split_battles(battles, teacher_sha256, holdout_games=options.holdout_games, seed=options.seed)
        with (options.output_dir / "dataset.pkl").open("xb") as destination:
            pickle.dump((data.teacher_sha256, data.train, data.holdout), destination, protocol=pickle.HIGHEST_PROTOCOL)

    train = [sample for battle in data.train for sample in battle if sample.policy.size > 1]
    holdout = [sample for battle in data.holdout for sample in battle if sample.policy.size > 1]
    assert train and holdout, (len(train), len(holdout))
    metrics.update(train_battles=len(data.train), holdout_battles=len(data.holdout), train_positions=len(train))
    metrics["warm_start"] = score_policy(GNNInference(teacher, options.device), holdout, batch_size=options.train_batch)
    del teacher
    for arm, hard in (("soft", False), ("hard", True)):
        print(f"Fitting {arm} targets: {options.updates} updates", file=sys.stderr, flush=True)
        student = load_model(model_config, ignored_edges, options.device, options.weights)
        fit_policy(
            student,
            train,
            hard=hard,
            device=options.device,
            updates=options.updates,
            batch_size=options.train_batch,
            learning_rate=options.learning_rate,
            seed=options.seed,
        )
        metrics[arm] = score_policy(GNNInference(student, options.device), holdout, batch_size=options.train_batch)
        atomic_save(student.state_dict(), options.output_dir / f"{arm}.pt")
        del student

    result = json.dumps(metrics, sort_keys=True)
    (options.output_dir / "metrics.json").write_text(result + "\n")
    print(result, flush=True)


def main() -> None:
    """Parse options for a one-shot policy distillation experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for probe artifacts")
    parser.add_argument("--reuse-dataset", type=Path, help="reuse a trusted dataset.pkl produced by this probe")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--holdout-games", type=int, default=6)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--root-actions", type=int, default=8)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--train-batch", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    options = cast(Options, cast(object, parser.parse_args()))
    if not (1 <= options.workers <= options.games and 1 <= options.holdout_games < options.games):
        parser.error("require 1 <= workers <= games and 1 <= holdout-games < games")
    if (
        min(
            options.seed, options.simulations, options.root_actions, options.depth, options.updates, options.train_batch
        )
        < 1
    ):
        parser.error("seed and search and update counts must be positive")
    if options.env_index < 0 or not (isfinite(options.learning_rate) and options.learning_rate > 0):
        parser.error("env-index must be nonnegative and learning-rate must be finite and positive")
    run_probe(options)


if __name__ == "__main__":
    main()
