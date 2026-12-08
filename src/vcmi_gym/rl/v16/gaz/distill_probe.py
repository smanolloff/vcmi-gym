"""Compare soft and hard search targets on one frozen self-play dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from functools import partial
from math import isfinite, log
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import torch
from numpy.typing import NDArray

from .actors import Sample, SearchMoves, collect_games, game_workers
from .inference import GNNInference, graph_batch
from .learning import policy_loss
from .model import load_config, load_model
from .rollouts import RolloutConfig, RolloutPair, battle_bootstrap, summarize_rollouts, summarize_teacher
from .train import atomic_save
from .tree import DEFAULT_Q_MIN_SPAN, SearchConfig, ValueTarget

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


def verified_teacher_slot(sample: Sample, min_gain: float) -> int | None:
    """Return the teacher action slot only when both branches finished and it beat greedy."""
    pair = sample.rollout_pair
    if pair is None or pair.greedy.cutoff or (teacher := pair.teacher) is None or teacher.outcome.cutoff:
        return None
    if teacher.outcome.efficiency - pair.greedy.efficiency < min_gain:
        return None
    ids = cast(NDArray[np.int64], sample.observation["active_action_ids"])
    return int(np.flatnonzero(np.equal(ids, teacher.action)).item())


def target_weights(
    sample: Sample,
    *,
    hard: bool,
    anchor_logits: NDArray[np.float32] | None = None,
    verified_gain: float | None = None,
) -> NDArray[np.float32]:
    """Build search labels or preserve the warm start on anchored positions."""
    moves = search_moves(sample)
    if verified_gain is not None:
        assert anchor_logits is not None, "Verified teacher fit requires warm-start logits"
        slot = verified_teacher_slot(sample, verified_gain)
    elif anchor_logits is not None and moves.played == moves.greedy:
        slot = None
    elif hard:
        slot = moves.played
    else:
        return sample.policy.astype(np.float32, copy=False)
    if slot is not None:
        weights = np.zeros(sample.policy.size, dtype=np.float32)
        weights[slot] = 1.0
        return weights
    assert anchor_logits is not None and anchor_logits.shape == sample.policy.shape
    weights = np.empty_like(anchor_logits)
    np.exp(anchor_logits - float(anchor_logits.max()), out=weights)
    weights /= float(weights.sum())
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
    on_update: Callable[[int], None] | None = None,
    anchor_logits: list[NDArray[np.float32]] | None = None,
    verified_gain: float | None = None,
) -> None:
    """Run policy-only updates with a minibatch RNG shared across arms."""
    assert samples, "No multi-action training positions"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
    optimizer: torch.optim.Optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    anchors = [None] * len(samples) if anchor_logits is None else anchor_logits
    weights = [
        target_weights(sample, hard=hard, anchor_logits=ref, verified_gain=verified_gain)
        for sample, ref in zip(samples, anchors, strict=True)
    ]
    model.train()
    for step in range(1, updates + 1):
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
        if on_update is not None:
            on_update(step)
    model.eval()


def policy_rows(inference: GNNInference, samples: list[Sample], *, batch_size: int) -> list[NDArray[np.float32]]:
    """Predict legal-action logits in sample order."""
    rows: list[NDArray[np.float32]] = []
    for offset in range(0, len(samples), batch_size):
        batch = samples[offset : offset + batch_size]
        rows.extend(cast(list[NDArray[np.float32]], inference("policy", [s.observation for s in batch])))
    return rows


def policy_kl(reference: NDArray[np.float32], student: NDArray[np.float32]) -> float:
    """Compute KL(warm start || student) over one state's legal actions."""
    assert reference.shape == student.shape, (reference.shape, student.shape)
    ref, pred = reference.astype(np.float64), student.astype(np.float64)
    ref -= float(ref.max())
    pred -= float(pred.max())
    ref_probs = np.empty_like(ref)
    pred_probs = np.empty_like(pred)
    np.exp(ref, out=ref_probs)
    np.exp(pred, out=pred_probs)
    ref_sum = float(ref_probs.sum())
    log_ratio = ref - pred + (log(float(pred_probs.sum())) - log(ref_sum))
    return float((ref_probs * log_ratio).sum()) / ref_sum


def score_policy(
    samples: list[Sample],
    rows: list[NDArray[np.float32]],
    reference: list[NDArray[np.float32]],
    *,
    verified_gain: float | None = None,
) -> dict[str, int | float]:
    """Score agreement and policy drift separately on changed and unchanged moves."""
    counts = {"changed": 0, "unchanged": 0}
    matches = dict.fromkeys(counts, 0)
    kl_sums = dict.fromkeys(counts, 0.0)
    verified_count = verified_matches = other_matches = 0
    for sample, logits, ref in zip(samples, rows, reference, strict=True):
        moves = search_moves(sample)
        group = "changed" if moves.greedy != moves.played else "unchanged"
        counts[group] += 1
        action = int(np.argmax(logits))
        matches[group] += action == moves.played
        if verified_gain is not None:
            if (slot := verified_teacher_slot(sample, verified_gain)) is not None:
                verified_count += 1
                verified_matches += action == slot
            else:
                other_matches += action == int(np.argmax(ref))
        if logits is not ref:
            kl_sums[group] += policy_kl(ref, logits)
    metrics: dict[str, int | float] = {}
    for group, count in counts.items():
        metrics[f"{group}_positions"] = count
        metrics[f"{group}_matches"] = matches[group]
        if count:
            metrics[f"{group}_agreement"] = matches[group] / count
            metrics[f"{group}_mean_kl_from_warm_start"] = kl_sums[group] / count
    if verified_gain is not None:
        metrics.update(verified_teacher_positions=verified_count, verified_teacher_matches=verified_matches)
        if verified_count:
            metrics["verified_teacher_agreement"] = verified_matches / verified_count
        if other_count := len(samples) - verified_count:
            metrics["other_warm_start_agreement"] = other_matches / other_count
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
    q_min_span: float
    value_target: ValueTarget
    updates: int
    measure_at: list[int]
    anchor_unchanged: bool
    verified_teacher_min_gain: float | None
    summarize_rollouts_only: bool
    rollout_pairs_per_game: int
    rollout_sample_rate: float
    rollout_max_plies: int
    rollout_teacher_simulations: int
    rollout_compare_legacy: bool
    train_batch: int
    learning_rate: float


def save_rollout_report(data: ProbeData, output_dir: Path, metrics: dict[str, object]) -> None:
    """Export paired results with indices into the saved dataset splits."""
    pairs: list[RolloutPair] = []
    rows: list[dict[str, object]] = []
    battle_pairs: list[list[RolloutPair]] = []
    heldout_pairs: list[list[RolloutPair]] = []
    margins: dict[str, list[tuple[float, RolloutPair]]] = {"train": [], "holdout": []}
    teacher_choices = {"greedy_action": 0, "search_action": 0, "different_action": 0}
    for split, battles in (("train", data.train), ("holdout", data.holdout)):
        for battle_index, battle in enumerate(battles):
            current: list[RolloutPair] = []
            for ply, sample in enumerate(battle):
                if (pair := sample.rollout_pair) is not None:
                    moves = search_moves(sample)
                    ids = cast(NDArray[np.int64], sample.observation["active_action_ids"])
                    pairs.append(pair)
                    current.append(pair)
                    margin = float(sample.policy.item(moves.played)) - float(sample.policy.item(moves.greedy))
                    margins[split].append((margin, pair))
                    greedy_action, search_action = int(ids.item(moves.greedy)), int(ids.item(moves.played))
                    if (teacher := pair.teacher) is not None:
                        if teacher.action == greedy_action:
                            teacher_choices["greedy_action"] += 1
                        elif teacher.action == search_action:
                            teacher_choices["search_action"] += 1
                        else:
                            teacher_choices["different_action"] += 1
                    rows.append(
                        {
                            "split": split,
                            "battle_index": battle_index,
                            "ply": ply,
                            "player": sample.player,
                            "greedy_action": greedy_action,
                            "search_action": search_action,
                            "target_probability_margin": margin,
                            **asdict(pair),
                        }
                    )
            if current:
                battle_pairs.append(current)
                if split == "holdout":
                    heldout_pairs.append(current)
    metrics["paired_rollouts"] = (
        summarize_rollouts(pairs) | {"sampled_battles": len(battle_pairs)} | battle_bootstrap(battle_pairs)
    )
    metrics["heldout_paired_rollouts"] = summarize_rollouts(
        [pair for battle in heldout_pairs for pair in battle]
    ) | battle_bootstrap(heldout_pairs)
    if any(teacher_choices.values()):
        comparisons = {
            "versus_greedy": summarize_teacher(battle_pairs, against_greedy=True),
            "versus_collection_search": summarize_teacher(battle_pairs, against_greedy=False),
            "heldout_versus_greedy": summarize_teacher(heldout_pairs, against_greedy=True),
            "heldout_versus_collection_search": summarize_teacher(heldout_pairs, against_greedy=False),
        }
        metrics["rollout_teacher"] = {"action_choices": teacher_choices, **comparisons}
    metrics["rollout_target_margin"] = {
        split: {
            "all": summarize_rollouts([pair for _, pair in entries]),
            **{
                f"margin_at_least_{threshold:g}": summarize_rollouts(
                    [pair for margin, pair in entries if margin >= threshold]
                )
                for threshold in (0.0, 0.1, 0.25)
            },
        }
        for split, entries in margins.items()
    }
    (output_dir / "rollout_pairs.json").write_text(json.dumps(rows, sort_keys=True) + "\n")
    save_metrics(output_dir, metrics)


def save_metrics(output_dir: Path, metrics: dict[str, object]) -> None:
    """Persist and print the probe's JSON summary."""
    result = json.dumps(metrics, sort_keys=True)
    (output_dir / "metrics.json").write_text(result + "\n")
    print(result, flush=True)


def run_probe(options: Options) -> None:
    """Collect once or reload a trusted split, fit students, and save results."""
    torch.set_num_threads(1)
    model_config, env_kwargs = load_config(options.config, options.env_index, None)
    ignored_edges = cast(list[list[str]], env_kwargs["ignored_edges"])
    with options.weights.open("rb") as source:
        teacher_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    options.output_dir.mkdir(parents=True, exist_ok=False)
    metrics: dict[str, object] = {"teacher_sha256": teacher_sha256}
    data: ProbeData | None = None
    if options.reuse_dataset is not None:
        with options.reuse_dataset.open("rb") as source:
            data = ProbeData(*cast(tuple[str, list[list[Sample]], list[list[Sample]]], pickle.load(source)))
        assert data.teacher_sha256 == teacher_sha256, "Dataset was collected from a different checkpoint"
    if options.summarize_rollouts_only:
        assert data is not None
        assert any(sample.rollout_pair is not None for battle in data.train + data.holdout for sample in battle), (
            "Dataset has no paired rollouts"
        )
        save_rollout_report(data, options.output_dir, metrics)
        return
    teacher = load_model(model_config, ignored_edges, options.device, options.weights)
    if data is None:
        battles: list[list[Sample]] = []

        def record(battle: Iterable[Sample]) -> None:
            battles.append(list(battle))
            print(f"Collected {len(battles)}/{options.games} battles", file=sys.stderr, flush=True)

        search = SearchConfig(
            options.simulations,
            options.root_actions,
            options.depth,
            gumbel_scale=0.0,
            q_min_span=options.q_min_span,
            value_target=options.value_target,
        )
        metrics["search_config"] = asdict(search)
        rollouts = (
            RolloutConfig(
                options.rollout_pairs_per_game,
                options.rollout_sample_rate,
                options.rollout_max_plies,
                options.seed,
                teacher_simulations=options.rollout_teacher_simulations,
                compare_legacy=options.rollout_compare_legacy,
            )
            if options.rollout_pairs_per_game
            else None
        )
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
                rollouts=rollouts,
            )
        data = split_battles(battles, teacher_sha256, holdout_games=options.holdout_games, seed=options.seed)
        with (options.output_dir / "dataset.pkl").open("xb") as destination:
            pickle.dump((data.teacher_sha256, data.train, data.holdout), destination, protocol=pickle.HIGHEST_PROTOCOL)
        if rollouts is not None:
            metrics["rollout_config"] = asdict(rollouts)
            save_rollout_report(data, options.output_dir, metrics)
            return

    train = [sample for battle in data.train for sample in battle if sample.policy.size > 1]
    holdout = [sample for battle in data.holdout for sample in battle if sample.policy.size > 1]
    assert train and holdout, (len(train), len(holdout))
    metrics.update(train_battles=len(data.train), holdout_battles=len(data.holdout), train_positions=len(train))
    splits = {"train": train, "holdout": holdout}
    inference = GNNInference(teacher, options.device)
    reference = {
        name: policy_rows(inference, samples, batch_size=options.train_batch) for name, samples in splits.items()
    }
    verified_gain = options.verified_teacher_min_gain
    warm_start = {
        name: score_policy(samples, reference[name], reference[name], verified_gain=verified_gain)
        for name, samples in splits.items()
    }
    if verified_gain is not None:
        assert warm_start["train"]["verified_teacher_positions"] > 0, (
            "No verified teacher improvements in training split"
        )
        metrics["verified_teacher_min_gain"] = verified_gain
    metrics.update(warm_start=warm_start["holdout"], learning_rate=options.learning_rate, updates=options.updates)
    del inference, teacher

    measure_at = {*options.measure_at, options.updates}
    curves: dict[str, dict[int, dict[str, dict[str, int | float]]]] = {}

    def measure(arm: str, student: GNNModel, step: int) -> None:
        if step not in measure_at:
            return
        student.eval()
        predictor = GNNInference(student, options.device)
        curves[arm][step] = {
            name: score_policy(
                samples,
                policy_rows(predictor, samples, batch_size=options.train_batch),
                reference[name],
                verified_gain=verified_gain,
            )
            for name, samples in splits.items()
        }
        if step != options.updates:
            atomic_save(student.state_dict(), options.output_dir / f"{arm}-u{step}.pt")
        student.train()

    arms = ["soft", "hard"]
    if options.anchor_unchanged:
        arms.append("anchored-soft")
    if verified_gain is not None:
        arms.append("verified-teacher")
    for arm in arms:
        print(f"Fitting {arm} targets: {options.updates} updates", file=sys.stderr, flush=True)
        student = load_model(model_config, ignored_edges, options.device, options.weights)
        curves[arm] = {0: warm_start}
        fit_policy(
            student,
            train,
            hard=arm == "hard",
            device=options.device,
            updates=options.updates,
            batch_size=options.train_batch,
            learning_rate=options.learning_rate,
            seed=options.seed,
            on_update=partial(measure, arm, student),
            anchor_logits=reference["train"] if arm in ("anchored-soft", "verified-teacher") else None,
            verified_gain=verified_gain if arm == "verified-teacher" else None,
        )
        metrics[arm] = curves[arm][options.updates]["holdout"]
        atomic_save(student.state_dict(), options.output_dir / f"{arm}.pt")
        del student

    metrics["learning_curves"] = curves
    save_metrics(options.output_dir, metrics)


def main() -> None:
    """Parse options for a one-shot policy distillation experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for probe artifacts")
    parser.add_argument("--reuse-dataset", type=Path, help="reuse a trusted dataset.pkl produced by this probe")
    parser.add_argument(
        "--summarize-rollouts-only", action="store_true", help="report saved pairs without inference or fitting"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--holdout-games", type=int, default=6)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--root-actions", type=int, default=8)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument(
        "--q-min-span", type=float, default=DEFAULT_Q_MIN_SPAN, help="Q normalization floor in efficiency units"
    )
    parser.add_argument(
        "--value-target",
        choices=("absolute", "remaining"),
        default="absolute",
        help="match the frozen critic's objective",
    )
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--measure-at", type=int, nargs="+", default=[], help="extra update steps to score and save")
    parser.add_argument(
        "--anchor-unchanged", action="store_true", help="add a soft arm that matches the warm start on unchanged moves"
    )
    parser.add_argument(
        "--rollout-pairs-per-game",
        type=int,
        default=0,
        help="collect up to this many paired continuations per game and skip fitting",
    )
    parser.add_argument(
        "--rollout-sample-rate",
        type=float,
        default=0.5,
        help="sample this fraction of eligible positions before the per-game cap",
    )
    parser.add_argument(
        "--rollout-max-plies", type=int, default=200, help="per-branch cap, including the forced root move"
    )
    parser.add_argument(
        "--rollout-teacher-simulations",
        type=int,
        default=0,
        help="also compare a higher-budget search action at the sampled rollout roots",
    )
    parser.add_argument(
        "--rollout-compare-legacy",
        action="store_true",
        help="compare greedy, current search, and the legacy search variant on the same sampled roots",
    )
    parser.add_argument(
        "--verified-teacher-min-gain",
        type=float,
        help="fit an extra anchored student using only completed teacher rollouts that beat greedy by this amount",
    )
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
    if any(not 1 <= step <= options.updates for step in options.measure_at):
        parser.error("--measure-at steps must be between 1 and --updates; step 0 is recorded automatically")
    if not (
        options.rollout_pairs_per_game >= 0 and 0 < options.rollout_sample_rate <= 1 and options.rollout_max_plies >= 1
    ):
        parser.error("rollout pairs must be nonnegative, sample rate in (0, 1], and max plies positive")
    if options.rollout_teacher_simulations and (
        not options.rollout_pairs_per_game or options.rollout_teacher_simulations <= options.simulations
    ):
        parser.error("--rollout-teacher-simulations requires paired collection and must exceed --simulations")
    if options.rollout_compare_legacy and (not options.rollout_pairs_per_game or options.rollout_teacher_simulations):
        parser.error("--rollout-compare-legacy requires paired collection and replaces the higher-budget teacher")
    if not isfinite(options.q_min_span) or options.q_min_span < 0:
        parser.error("Q minimum span must be finite and nonnegative")
    if options.summarize_rollouts_only and (options.reuse_dataset is None or options.anchor_unchanged):
        parser.error("--summarize-rollouts-only requires --reuse-dataset and does not fit an anchored student")
    if options.rollout_pairs_per_game and (options.reuse_dataset is not None or options.anchor_unchanged):
        parser.error(
            "paired rollouts collect fresh positions and cannot be combined with --reuse-dataset or --anchor-unchanged"
        )
    if (gain := options.verified_teacher_min_gain) is not None and (
        options.reuse_dataset is None or options.summarize_rollouts_only or not (isfinite(gain) and gain > 0)
    ):
        parser.error("--verified-teacher-min-gain requires fitting from --reuse-dataset and a finite positive gain")
    if options.env_index < 0 or not (isfinite(options.learning_rate) and options.learning_rate > 0):
        parser.error("env-index must be nonnegative and learning-rate must be finite and positive")
    run_probe(options)


if __name__ == "__main__":
    main()
