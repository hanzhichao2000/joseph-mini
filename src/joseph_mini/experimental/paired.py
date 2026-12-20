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


@dataclass(frozen=True)
class MeanWindow:
    start: int
    end: int
    mean_difference: float
    stride: int = 1
    count: int = 0


@dataclass(frozen=True)
class PairedSensitivity:
    hac: tuple[PairedLossComparison, ...]
    offsets: tuple[MeanWindow, ...]
    bootstrap_lower: float
    bootstrap_upper: float
    block_length: int
    trials: int
    seed: int
    bootstrap_method: str
    subperiods: tuple[MeanWindow, ...]
    rolling: tuple[MeanWindow, ...]


def paired_sensitivity(
    model_loss: ArrayLike,
    baseline_loss: ArrayLike,
    *,
    lags: Sequence[int],
    horizon: int,
    block_length: int,
    trials: int,
    seed: int,
    subperiods: Sequence[tuple[int, int]],
    rolling_window: int,
) -> PairedSensitivity:
    """Summarize a complete ordered grid; windows use zero-based half-open indices.

    Offsets select every horizon-th row, starting at each possible offset. Bootstrap
    samples contiguous non-wrapping blocks jointly from paired differences, truncating
    the concatenation to n. Its percentile interval and HAC intervals are pointwise.
    """
    if not lags:
        raise ValueError("at least one predeclared lag is required")
    hac = tuple(paired_loss_comparison(model_loss, baseline_loss, lag=lag) for lag in lags)
    d = np.asarray(model_loss, dtype=float) - np.asarray(baseline_loss, dtype=float)
    n = len(d)
    for value, name in (
        (horizon, "horizon"),
        (block_length, "block_length"),
        (rolling_window, "rolling_window"),
    ):
        if type(value) is not int or not 1 <= value <= n:
            raise ValueError(f"{name} must be an integer between 1 and n")
    if block_length == n:
        raise ValueError("block_length must be less than n")
    if type(trials) is not int or trials < 2 or type(seed) is not int or seed < 0:
        raise ValueError("trials must be at least 2 and seed a nonnegative integer")
    scale = float(np.max(np.abs(d))) or 1.0
    scaled = d / scale

    def window(start: int, end: int) -> MeanWindow:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= n:
            raise ValueError("invalid subperiod")
        return MeanWindow(start, end, float(np.mean(scaled[start:end]) * scale), 1, end - start)

    offsets = tuple(
        MeanWindow(
            i, n, float(np.mean(scaled[i::horizon]) * scale), horizon, len(scaled[i::horizon])
        )
        for i in range(horizon)
    )
    periods = tuple(window(start, end) for start, end in subperiods)
    rolling = tuple(window(i, i + rolling_window) for i in range(n - rolling_window + 1))
    rng = np.random.default_rng(seed)
    blocks = (n + block_length - 1) // block_length
    means = np.empty(trials)
    for i in range(trials):
        starts = rng.integers(0, n - block_length + 1, size=blocks)
        indices = (starts[:, None] + np.arange(block_length)).ravel()[:n]
        means[i] = np.mean(scaled[indices])
    lower, upper = np.quantile(means, [0.025, 0.975]) * scale
    if not np.isfinite(
        [
            lower,
            upper,
            *(x.mean_difference for x in offsets),
            *(x.mean_difference for x in periods),
            *(x.mean_difference for x in rolling),
        ]
    ).all():
        raise ValueError("sensitivity summaries must be finite")
    return PairedSensitivity(
        hac,
        offsets,
        float(lower),
        float(upper),
        block_length,
        trials,
        seed,
        "moving-block percentile 95%",
        periods,
        rolling,
    )
