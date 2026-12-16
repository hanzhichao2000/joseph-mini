"""Pointwise uncertainty for aligned losses and overlap of their label windows."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PairedLossComparison:
    n: int
    mean_difference: float
    standard_error: float
    lower: float
    upper: float
    lag: int


def paired_loss_comparison(
    model_loss: ArrayLike, baseline_loss: ArrayLike, *, lag: int
) -> PairedLossComparison:
    """Compare model minus baseline loss with a Bartlett HAC normal 95% interval.

    Callers supply aligned observations in time order. A lag counts rows, so
    dropping missing pairs silently would change the meaning of the interval.
    Autocovariances use divisor n with no finite-sample correction.
    """
    if np.ma.is_masked(model_loss) or np.ma.is_masked(baseline_loss):
        raise ValueError("losses cannot contain masked values")
    model = np.asarray(model_loss, dtype=float)
    baseline = np.asarray(baseline_loss, dtype=float)
    if model.ndim != 1 or model.shape != baseline.shape or model.size < 2:
        raise ValueError("expected equal-length loss vectors with at least two pairs")
    n = len(model)
    if not isinstance(lag, int) or isinstance(lag, bool) or not 0 <= lag < n:
        raise ValueError("lag must be an integer between 0 and n - 1")
    if not np.isfinite(model).all() or not np.isfinite(baseline).all():
        raise ValueError("losses must be finite")
    with np.errstate(over="ignore"):
        differences = model - baseline
    if not np.isfinite(differences).all():
        raise ValueError("loss differences must be finite")
    # Scale before summing and squaring to keep large finite losses representable.
    scale = float(np.max(np.abs(differences))) or 1.0
    differences /= scale
    mean = float(differences.mean())
    # The full moving sums include each lag-k product lag+1-k times.
    # Squaring and dividing by lag+1 therefore gives Bartlett weights.
    sums = np.convolve(differences - mean, np.ones(lag + 1), mode="full")
    se = sqrt(float(sums @ sums) / (lag + 1)) / n * scale
    mean *= scale
    margin = NormalDist().inv_cdf(0.975) * se
    lower, upper = mean - margin, mean + margin
    if not isfinite(lower) or not isfinite(upper):
        raise ValueError("loss interval must be finite")
    return PairedLossComparison(n, mean, se, lower, upper, lag)


@dataclass(frozen=True)
class LabelOverlapSummary:
    n: int
    overlapping_pairs: int
    disjoint_count: int


def label_overlap_summary(starts: Sequence[date], ends: Sequence[date]) -> LabelOverlapSummary:
    """Count overlapping pairs and the maximum number of disjoint [start, end) windows.

    The disjoint count describes coverage only. It does not measure statistical independence.
    """
    if np.ma.is_masked(starts) or np.ma.is_masked(ends):
        raise ValueError("label windows cannot contain masked endpoints")
    windows = list(zip(starts, ends, strict=True))
    if any(not start < end for start, end in windows):
        raise ValueError("each label window must have positive duration")
    windows.sort(key=lambda window: window[1])
    ordered_ends = [end for _, end in windows]
    overlapping_pairs = disjoint_count = 0
    last_end = None
    for i, (start, end) in enumerate(windows):
        # Earlier windows overlap this one exactly when their ends exceed its start.
        overlapping_pairs += i - bisect_right(ordered_ends, start, hi=i)
        if last_end is None or start >= last_end:
            disjoint_count += 1
            last_end = end
    return LabelOverlapSummary(len(windows), overlapping_pairs, disjoint_count)
