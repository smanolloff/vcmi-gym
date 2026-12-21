"""W&B summaries of reward and advantage by starting army ratio."""

import math
from typing import cast

import numpy as np
from numpy.typing import NDArray

_LOWER = (0.5, 0.7, 0.8, 0.85, 0.9, 0.95)
MATCHUP_CUTOFFS = (*_LOWER, *(1 / ratio for ratio in reversed(_LOWER)))
_BUCKET_COUNT = len(MATCHUP_CUTOFFS) + 1


def matchup_buckets(ratios: NDArray[np.float64]) -> NDArray[np.intp]:
    """Assign own/enemy ratios to reciprocal buckets, breaking ties toward even."""
    lower = np.searchsorted(_LOWER, ratios, side="right")
    upper = np.searchsorted(MATCHUP_CUTOFFS[len(_LOWER) :], ratios, side="left") + len(_LOWER)
    return cast(NDArray[np.intp], np.where(ratios < 1, lower, upper))


def _bucket_name(index: int) -> str:
    if index == 0:
        return f"lt_{MATCHUP_CUTOFFS[0]:g}"
    if index == _BUCKET_COUNT - 1:
        return f"gt_{MATCHUP_CUTOFFS[-1]:g}"
    return f"{MATCHUP_CUTOFFS[index - 1]:.6g}_to_{MATCHUP_CUTOFFS[index]:.6g}"


class MatchupStats:
    """Accumulate episode and transition statistics over a W&B logging interval."""

    def __init__(self) -> None:
        self.episodes: NDArray[np.int64] = np.zeros(_BUCKET_COUNT, dtype=np.int64)
        self.wins: NDArray[np.float64] = np.zeros(_BUCKET_COUNT)
        self.truncations: NDArray[np.float64] = np.zeros(_BUCKET_COUNT)
        self.efficiency_sum: NDArray[np.float64] = np.zeros(_BUCKET_COUNT)
        self.efficiency_sq_sum: NDArray[np.float64] = np.zeros(_BUCKET_COUNT)
        self.transitions: NDArray[np.int64] = np.zeros(_BUCKET_COUNT, dtype=np.int64)
        self.abs_advantage_sum: NDArray[np.float64] = np.zeros(_BUCKET_COUNT)

    def add_episodes(
        self,
        buckets: NDArray[np.intp],
        efficiency: NDArray[np.float64],
        wins: NDArray[np.bool_],
        truncations: NDArray[np.bool_],
    ) -> None:
        """Record completed episodes in their starting buckets."""
        self.episodes += np.bincount(buckets, minlength=_BUCKET_COUNT)
        self.wins += np.bincount(buckets, weights=wins, minlength=_BUCKET_COUNT)
        self.truncations += np.bincount(buckets, weights=truncations, minlength=_BUCKET_COUNT)
        self.efficiency_sum += np.bincount(buckets, weights=efficiency, minlength=_BUCKET_COUNT)
        self.efficiency_sq_sum += np.bincount(buckets, weights=efficiency**2, minlength=_BUCKET_COUNT)

    def add_advantages(self, buckets: NDArray[np.intp], advantages: NDArray[np.float32]) -> None:
        """Record GAE advantages before PPO minibatch normalization."""
        self.transitions += np.bincount(buckets.ravel(), minlength=_BUCKET_COUNT)
        self.abs_advantage_sum += np.bincount(
            buckets.ravel(), weights=np.abs(advantages).ravel(), minlength=_BUCKET_COUNT
        )

    def wandb_metrics(self) -> dict[str, int | float]:
        """Summarize buckets without reporting means for empty samples."""
        metrics: dict[str, int | float] = {}
        total_transitions = int(self.transitions.sum())
        total_abs_advantage = float(self.abs_advantage_sum.sum())
        for i in range(_BUCKET_COUNT):
            prefix = f"matchup/{_bucket_name(i)}"
            episodes = int(cast(np.int64, self.episodes[i]))
            transitions = int(cast(np.int64, self.transitions[i]))
            metrics[f"{prefix}/episodes"] = episodes
            metrics[f"{prefix}/transitions"] = transitions
            if episodes:
                mean = float(cast(np.float64, self.efficiency_sum[i])) / episodes
                metrics[f"{prefix}/win_rate"] = float(cast(np.float64, self.wins[i])) / episodes
                metrics[f"{prefix}/truncation_rate"] = float(cast(np.float64, self.truncations[i])) / episodes
                metrics[f"{prefix}/efficiency_mean"] = mean
                if episodes > 1:
                    variance = float(cast(np.float64, self.efficiency_sq_sum[i])) / episodes - mean**2
                    metrics[f"{prefix}/efficiency_std"] = math.sqrt(max(0.0, variance))
            if total_transitions:
                metrics[f"{prefix}/transition_share"] = transitions / total_transitions
            abs_advantage = float(cast(np.float64, self.abs_advantage_sum[i]))
            if total_abs_advantage:
                metrics[f"{prefix}/abs_advantage_share"] = abs_advantage / total_abs_advantage
            if transitions:
                metrics[f"{prefix}/abs_advantage_mean"] = abs_advantage / transitions
        return metrics
