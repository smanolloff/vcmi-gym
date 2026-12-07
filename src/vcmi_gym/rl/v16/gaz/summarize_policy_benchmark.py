"""Summarize one-episode policy benchmark logs matched by seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import TypedDict, cast


class Episode(TypedDict):
    """Fields read from a policy benchmark result."""

    episodes: int
    mode: str
    wins: int
    truncations: int
    episode_return: float


def read_episode(path: Path) -> Episode:
    """Read the single policy result from a captured benchmark log."""
    records = [line for line in path.read_text().splitlines() if line.startswith("{")]
    assert len(records) == 1, (path, len(records))
    episode = cast(Episode, json.loads(records[0]))
    assert episode["mode"] == "policy" and episode["episodes"] == 1, path
    return episode


def summarize(episodes: list[Episode], baseline: list[Episode]) -> dict[str, int | float]:
    """Report absolute results and paired deltas in seed order."""
    pairs = list(zip(episodes, baseline, strict=True))
    deltas = [run["episode_return"] - ref["episode_return"] for run, ref in pairs]
    return {
        "seeds": len(episodes),
        "wins": sum(run["wins"] for run in episodes),
        "truncations": sum(run["truncations"] for run in episodes),
        "mean_return": mean(run["episode_return"] for run in episodes),
        "mean_paired_return_delta": mean(deltas),
        "better_return_seeds": sum(delta > 1e-9 for delta in deltas),
        "tied_return_seeds": sum(abs(delta) <= 1e-9 for delta in deltas),
        "worse_return_seeds": sum(delta < -1e-9 for delta in deltas),
        "wins_gained": sum(run["wins"] > ref["wins"] for run, ref in pairs),
        "wins_lost": sum(run["wins"] < ref["wins"] for run, ref in pairs),
    }


def main() -> None:
    """Read the requested seed range; fail rather than silently omit missing logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--seeds", type=int, default=32, help="last seed (inclusive), starting at 1")
    args = parser.parse_args()
    logs = cast(Path, args.logs)
    baseline = cast(str, args.baseline)
    candidates = cast(list[str], args.candidates)
    seeds = cast(int, args.seeds)
    if seeds < 1:
        parser.error("--seeds must be positive")
    results = {
        label: [read_episode(logs / f"{label}-seed{seed}.log") for seed in range(1, seeds + 1)]
        for label in [baseline, *candidates]
    }
    print(json.dumps({label: summarize(episodes, results[baseline]) for label, episodes in results.items()}, indent=2))


if __name__ == "__main__":
    main()
