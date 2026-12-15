"""Research-side statistical summaries and multiple-testing controls."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from math import erfc, floor, sqrt
from typing import Literal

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

    Rank and split reference: research/ih-m0/signal_eval.py and ih_benchmark.py
    at da5d780a75f51a3c842285fb0b9f157f5aacda19. Hits and hit rate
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


@dataclass(frozen=True)
class FdrResult:
    reject: NDArray[np.bool_]
    adjusted: NDArray[np.float64]
    alpha: float
    method: Literal["bh", "by"]


def fdr(
    p_values: Sequence[float], *, method: Literal["bh", "by"], alpha: float = 0.05
) -> FdrResult:
    values = np.asarray(p_values, dtype=float)
    if (
        values.ndim != 1
        or not np.all(np.isfinite(values))
        or np.any((values < 0) | (values > 1))
        or not 0 < alpha < 1
        or method not in ("bh", "by")
    ):
        raise ValueError("invalid FDR inputs")
    n = len(values)
    order = np.argsort(values, kind="stable")
    ranks = np.arange(1, n + 1)
    correction = float(np.sum(1 / ranks)) if method == "by" else 1.0
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = np.minimum(
        1, np.minimum.accumulate((values[order] * n * correction / ranks)[::-1])[::-1]
    )
    return FdrResult(adjusted <= alpha, adjusted, alpha, method)


@dataclass(frozen=True)
class CandidateResult:
    candidate_id: str
    p_value: float
    t_stat: float


def select_survivors(
    candidates: Sequence[CandidateResult],
    *,
    alpha: float = 0.05,
    method: Literal["bh", "by"] = "bh",
    min_abs_t: float = 0.0,
    max_survivors: int = 5,
) -> list[CandidateResult]:
    if min_abs_t < 0 or max_survivors < 0:
        raise ValueError("invalid selection limits")
    if not candidates:
        return []
    rejected = fdr(
        [candidate.p_value for candidate in candidates], method=method, alpha=alpha
    ).reject
    selected = [
        candidate
        for candidate, reject in zip(candidates, rejected, strict=True)
        if reject and abs(candidate.t_stat) >= min_abs_t
    ]
    return sorted(selected, key=lambda candidate: abs(candidate.t_stat), reverse=True)[
        :max_survivors
    ]


@dataclass(frozen=True)
class RandomControlReport:
    per_round_survivors: tuple[tuple[str, ...], ...]
    per_round_passes: tuple[int, ...]
    rounds_with_pass: int
    rounds: int
    proportion: float


def random_control(
    *,
    rounds: int,
    candidates: int,
    selector: Callable[[Sequence[CandidateResult]], list[CandidateResult]] = select_survivors,
    null_returns: Callable[[np.random.Generator, int], NDArray[np.float64]],
    seed: int,
) -> RandomControlReport:
    if rounds <= 0 or candidates <= 0:
        raise ValueError("rounds and candidates must be positive")
    rng = np.random.default_rng(seed)
    survivors = []
    for _ in range(rounds):
        returns = np.asarray(null_returns(rng, candidates), dtype=float)
        if returns.ndim != 1 or len(returns) == 0:
            raise ValueError("null returns must be a non-empty vector")
        results = []
        for index in range(candidates):
            result = tsic_regression(rng.normal(size=len(returns)), returns)
            results.append(CandidateResult(str(index), result.p_value, result.t_stat))
        survivors.append(tuple(candidate.candidate_id for candidate in selector(results)))
    counts = tuple(len(selected) for selected in survivors)
    passed = sum(count > 0 for count in counts)
    return RandomControlReport(tuple(survivors), counts, passed, rounds, passed / rounds)
