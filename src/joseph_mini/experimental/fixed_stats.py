"""Statistics for evaluating a fixed set of observations."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from math import erfc, floor, sqrt

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TsicResult:
    beta: float
    se_hac: float
    t_stat: float
    p_value: float
    lag: int
    lag_rule: str
    n: int


def tsic_regression(
    factor: NDArray[np.float64],
    forward_return: NDArray[np.float64],
    *,
    lag_rule: str = "nw1994",
    lag: int | None = None,
) -> TsicResult:
    """OLS with intercept and Bartlett HAC; two-sided p-values use the normal distribution."""
    x = np.asarray(factor, dtype=float)
    y = np.asarray(forward_return, dtype=float)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("inputs must be equally sized vectors")
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if lag_rule != "nw1994":
        raise ValueError("unsupported lag rule")
    selected = floor(4 * (n / 100) ** (2 / 9)) if lag is None else lag
    if selected < 0 or n < 3 or selected >= n:
        raise ValueError("insufficient observations for lag")
    design = np.column_stack((np.ones(n), x))
    if np.linalg.matrix_rank(design) < 2:
        raise ValueError("factor has no variation")
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ beta
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for k in range(1, selected + 1):
        cross = scores[k:].T @ scores[:-k]
        meat += (1 - k / (selected + 1)) * (cross + cross.T)
    bread = np.linalg.inv(design.T @ design)
    se = float(np.sqrt((bread @ meat @ bread)[1, 1]))
    t = float(beta[1] / se) if se else float("nan")
    return TsicResult(
        float(beta[1]),
        se,
        t,
        erfc(abs(t) / sqrt(2)),
        selected,
        "explicit" if lag is not None else lag_rule,
        n,
    )


@dataclass(frozen=True)
class MonthlyScores:
    monthly_ic: dict[str, float]
    valid_months: int
    hits: int
    n_low: int
    n_high: int
    dropped_months: int
    icir: float
    hit_rate: float
    zero_excluded: int
    high_minus_low: float
    horizon: str


def _ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2
        start = end
    return result


def monthly_scores(
    dates: Sequence[date],
    scores: Sequence[float],
    forward_returns: Sequence[float],
    *,
    horizon: str,
) -> MonthlyScores:
    """Summarize ranks and median halves.

    Hits and hit rate
    include zero observations; zero_excluded counts them diagnostically.
    """
    if not (len(dates) == len(scores) == len(forward_returns)):
        raise ValueError("inputs must be aligned")
    groups: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for day, score, ret in zip(dates, scores, forward_returns, strict=True):
        groups.setdefault((day.year, day.month), []).append((score, ret))
    correlations: dict[str, float] = {}
    dropped = 0
    for key in sorted(groups):
        data = np.asarray(groups[key], dtype=float)
        data = data[np.isfinite(data).all(axis=1)]
        if len(data) < 2:
            dropped += 1
            continue
        a, b = _ranks(data[:, 0]), _ranks(data[:, 1])
        if np.std(a) == 0 or np.std(b) == 0:
            dropped += 1
            continue
        correlations[f"{key[0]:04d}-{key[1]:02d}"] = float(np.corrcoef(a, b)[0, 1])
    sample = np.column_stack((scores, forward_returns)).astype(float)
    sample = sample[np.isfinite(sample).all(axis=1)]
    nonzero = (sample[:, 0] != 0) & (sample[:, 1] != 0)
    zero_excluded = int((~nonzero).sum())
    hits = int(np.sum((sample[:, 0] > 0) == (sample[:, 1] > 0)))
    hit_rate = hits / len(sample) if len(sample) else float("nan")
    order = np.argsort(sample[:, 0], kind="stable")
    ranks_min = np.empty(len(sample), dtype=int)
    ranks_max = np.empty(len(sample), dtype=int)
    start = 0
    while start < len(sample):
        end = start + 1
        while end < len(sample) and sample[order[end], 0] == sample[order[start], 0]:
            end += 1
        ranks_min[order[start:end]] = start + 1
        ranks_max[order[start:end]] = end
        start = end
    midpoint = (len(sample) + 1) / 2
    low = sample[ranks_max < midpoint, 1]
    high = sample[ranks_min > midpoint, 1]
    spread = float(np.mean(high) - np.mean(low)) if len(low) and len(high) else float("nan")
    values = np.asarray(list(correlations.values()))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    icir = float(np.mean(values) / std) if len(values) and std > 0 else float("nan")
    return MonthlyScores(
        correlations,
        len(correlations),
        hits,
        len(low),
        len(high),
        dropped,
        icir,
        hit_rate,
        zero_excluded,
        spread,
        horizon,
    )
