"""Research-side statistical summaries and multiple-testing controls."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from joseph_mini.experimental.fixed_stats import MonthlyScores as MonthlyScores  # noqa: PLC0414
from joseph_mini.experimental.fixed_stats import TsicResult as TsicResult  # noqa: PLC0414
from joseph_mini.experimental.fixed_stats import _ranks as _ranks  # noqa: PLC0414
from joseph_mini.experimental.fixed_stats import monthly_scores as monthly_scores  # noqa: PLC0414
from joseph_mini.experimental.fixed_stats import tsic_regression as tsic_regression  # noqa: PLC0414
from joseph_mini.experimental.trials import TrialRecord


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
    formula_hash: str = ""


T = TypeVar("T", CandidateResult, TrialRecord)


def select_survivors(
    candidates: Sequence[T],
    *,
    stage: str = "discovery_screening",
    population: str = "distinct_trials_with_p",
    alpha: float = 0.05,
    method: Literal["bh", "by"] = "bh",
    min_abs_t: float = 0.0,
    dedup_by: str = "candidate_id",
    dedup_keep: str = "max_abs_t",
    rank_by: str = "abs_t_desc",
    tie_break: str = "trial_key_asc",
    max_survivors: int = 5,
) -> list[T]:
    if (
        stage != "discovery_screening"
        or population != "distinct_trials_with_p"
        or dedup_by not in ("candidate_id", "formula_hash")
        or dedup_keep != "max_abs_t"
        or rank_by != "abs_t_desc"
        or tie_break != "trial_key_asc"
        or min_abs_t < 0
        or max_survivors < 0
    ):
        raise ValueError("invalid selection rules")

    def key(item: T) -> str:
        return item.trial_key if isinstance(item, TrialRecord) else item.candidate_id

    def values(item: T) -> tuple[float | None, float | None]:
        return (
            (item.trial.p_value, item.trial.t_stat)
            if isinstance(item, TrialRecord)
            else (item.p_value, item.t_stat)
        )

    unique: dict[str, T] = {}
    for item in candidates:
        unique.setdefault(key(item), item)
    eligible = [item for item in unique.values() if values(item)[0] is not None]
    if not eligible:
        return []
    p_values = []
    t_stats = {}
    for item in eligible:
        p_value, t_stat = values(item)
        if p_value is None or t_stat is None or not np.isfinite(t_stat):
            raise ValueError("missing or invalid t_stat")
        p_values.append(p_value)
        t_stats[key(item)] = t_stat
    rejected = fdr(p_values, method=method, alpha=alpha).reject
    selected = [
        item
        for item, reject in zip(eligible, rejected, strict=True)
        if reject and abs(t_stats[key(item)]) >= min_abs_t
    ]
    selected.sort(key=lambda item: (-abs(t_stats[key(item)]), key(item)))
    deduped: dict[str, T] = {}
    for item in selected:
        group = key(item)
        if dedup_by == "formula_hash":
            group = (
                item.trial.formula_hash
                if isinstance(item, TrialRecord)
                else item.formula_hash or key(item)
            )
        deduped.setdefault(group, item)
    return list(deduped.values())[:max_survivors]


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
    selector: Callable[..., list[CandidateResult]] = select_survivors,
    null_returns: Callable[[np.random.Generator, int], NDArray[np.float64]],
    seed: int,
    rules: dict[str, object] | None = None,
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
            results.append(CandidateResult(str(index), result.p_value, result.t_stat, str(index)))
        selected = selector(results) if rules is None else selector(results, **rules)
        survivors.append(tuple(candidate.candidate_id for candidate in selected))
    counts = tuple(len(selected) for selected in survivors)
    passed = sum(count > 0 for count in counts)
    return RandomControlReport(tuple(survivors), counts, passed, rounds, passed / rounds)
