"""Small paired simulation of fixed and feedback-driven candidate searches."""

from dataclasses import dataclass
from importlib import import_module
from math import sqrt
from statistics import NormalDist
from typing import Any

import numpy as np
from numpy.typing import NDArray

from joseph_mini.experimental.stats import CandidateResult, select_survivors, tsic_regression


@dataclass(frozen=True)
class Rate:
    """Count of rounds with an event, proportion and marginal 95% Wilson limits."""

    count: int
    rate: float
    lower: float
    upper: float


@dataclass(frozen=True)
class SearchSummary:
    setting: str
    strategy: str
    rounds: int
    budget: int
    seed: int
    false_selection: Rate
    detection: Rate | None
    fresh: "FreshSummary | None" = None
    student: "StudentSummary | None" = None


@dataclass(frozen=True)
class FreshSummary:
    false_selection: Rate
    detection: Rate | None
    parents: tuple[int, ...]
    rescored: tuple[tuple[str, ...], ...]
    selected: tuple[tuple[str, ...], ...]
    seed: int | None = None


@dataclass(frozen=True)
class StudentSummary:
    discovery: Rate
    fresh: Rate
    discovery_selected: tuple[tuple[str, ...], ...]
    fresh_selected: tuple[tuple[str, ...], ...]


def _rate(count: int, rounds: int) -> Rate:
    p = count / rounds
    z = NormalDist().inv_cdf(0.975)
    center = (count + z * z / 2) / (rounds + z * z)
    half = z * sqrt(count * (1 - p) + z * z / 4) / (rounds + z * z)
    return Rate(
        count, p, 0.0 if count == 0 else center - half, 1.0 if count == rounds else center + half
    )


def _score(name: str, factor: NDArray[np.float64], target: NDArray[np.float64]) -> CandidateResult:
    result = tsic_regression(factor, target)
    return CandidateResult(name, result.p_value, result.t_stat)


def _student_distribution() -> Any:
    try:
        return import_module("scipy.stats").t
    except ImportError as exc:
        raise ImportError("Student controls require optional scipy") from exc


def _student_score(
    name: str, x: NDArray[np.float64], y: NDArray[np.float64], distribution: Any
) -> CandidateResult:
    xc, yc = x - x.mean(), y - y.mean()
    slope = float(xc @ yc / (xc @ xc))
    residual = yc - slope * xc
    se = sqrt(float(residual @ residual) / (len(x) - 2) / float(xc @ xc))
    t = slope / se
    return CandidateResult(name, float(2 * distribution.sf(abs(t), len(x) - 2)), t)


def search_simulation(
    *,
    rounds: int,
    budget: int,
    seed: int,
    fresh: bool = False,
    fresh_seed: int | None = None,
    student: bool = False,
) -> tuple[SearchSummary, ...]:
    """Compare the same two-batch screen with and without feedback.

    Each round shares 250 independent observations across four arms. The weak
    target adds 0.15 times the first factor to the null target. The first batch
    gets half the budget rounded up. Variants mix 0.8 times a parent with 0.6
    times independent noise. The fixed parent is drawn before scoring, while
    the adaptive parent has the largest first-batch absolute t statistic.

    Each arm calls the default survivor screen once on both batches together.
    Detection means selecting the planted factor or any of its variants.
    Selecting any unrelated candidate counts as a false selection, even when
    there is also a detection. Null arms have no detection opportunity.
    Rates describe this simulation only.
    """
    if type(rounds) is not int or rounds < 1 or type(budget) is not int or budget < 3:
        raise ValueError("expected positive integer rounds and integer budget >= 3")
    if type(seed) is not int or seed < 0:
        raise ValueError("expected a nonnegative integer seed")
    if type(fresh) is not bool:
        raise ValueError("fresh must be a bool")
    if type(student) is not bool or (student and not fresh):
        raise ValueError("student must be a bool and requires fresh=True")
    if fresh_seed is not None and (
        type(fresh_seed) is not int or fresh_seed < 0 or fresh_seed == seed or not fresh
    ):
        raise ValueError("fresh_seed must be distinct, nonnegative, and requires fresh=True")
    student_t = _student_distribution() if student else None
    rng = np.random.default_rng(seed)
    fresh_rng = (
        np.random.default_rng(
            fresh_seed if fresh_seed is not None else np.random.SeedSequence([seed, 1])
        )
        if fresh
        else None
    )
    size = (budget + 1) // 2
    false_counts = {(s, m): 0 for s in ("null", "weak") for m in ("fixed", "adaptive")}
    hits = false_counts.copy()
    fresh_false = false_counts.copy()
    fresh_hits = false_counts.copy()
    records: dict[tuple[str, str], list[tuple[int, tuple[str, ...], tuple[str, ...]]]] = {
        key: [] for key in false_counts
    }
    student_discovery: dict[str, list[tuple[str, ...]]] = {"fixed": [], "adaptive": []}
    student_fresh: dict[str, list[tuple[str, ...]]] = {"fixed": [], "adaptive": []}
    for _ in range(rounds):
        factors = rng.normal(size=(size, 250))
        innovations = rng.normal(size=(budget - size, 250))
        noise = rng.normal(size=250)
        fixed = int(rng.integers(size))
        if fresh_rng is not None:
            fresh_factors = fresh_rng.normal(size=(size, 250))
            fresh_innovations = fresh_rng.normal(size=(budget - size, 250))
            fresh_noise = fresh_rng.normal(size=250)
        for setting, target in (("null", noise), ("weak", noise + 0.15 * factors[0])):
            first = [_score(f"base:{i}", x, target) for i, x in enumerate(factors)]
            best = max(range(size), key=lambda i: abs(first[i].t_stat))
            for strategy, parent in (("fixed", fixed), ("adaptive", best)):
                variants = [
                    _score(f"variant:{parent}:{i}", 0.8 * factors[parent] + 0.6 * eps, target)
                    for i, eps in enumerate(innovations)
                ]
                selected = {c.candidate_id for c in select_survivors(first + variants)}
                if student_t is not None and setting == "null":
                    candidates = [(f"base:{i}", x) for i, x in enumerate(factors)]
                    candidates += [
                        (f"variant:{parent}:{i}", 0.8 * factors[parent] + 0.6 * eps)
                        for i, eps in enumerate(innovations)
                    ]
                    scores = [_student_score(name, x, target, student_t) for name, x in candidates]
                    student_discovery[strategy].append(
                        tuple(c.candidate_id for c in select_survivors(scores))
                    )
                signal = {"base:0"} if setting == "weak" else set()
                if parent == 0 and setting == "weak":
                    signal.update(c.candidate_id for c in variants)
                false_counts[setting, strategy] += bool(selected - signal)
                hits[setting, strategy] += bool(selected & signal)
                if fresh_rng is not None:
                    fresh_target = fresh_noise + (
                        0.15 * fresh_factors[0] if setting == "weak" else 0
                    )
                    rescored = [
                        _score(f"base:{i}", x, fresh_target) for i, x in enumerate(fresh_factors)
                    ]
                    rescored += [
                        _score(
                            f"variant:{parent}:{i}",
                            0.8 * fresh_factors[parent] + 0.6 * eps,
                            fresh_target,
                        )
                        for i, eps in enumerate(fresh_innovations)
                    ]
                    fresh_selected = tuple(c.candidate_id for c in select_survivors(rescored))
                    if student_t is not None and setting == "null":
                        fresh_candidates = [(f"base:{i}", x) for i, x in enumerate(fresh_factors)]
                        fresh_candidates += [
                            (f"variant:{parent}:{i}", 0.8 * fresh_factors[parent] + 0.6 * eps)
                            for i, eps in enumerate(fresh_innovations)
                        ]
                        scores = [
                            _student_score(name, x, fresh_target, student_t)
                            for name, x in fresh_candidates
                        ]
                        student_fresh[strategy].append(
                            tuple(c.candidate_id for c in select_survivors(scores))
                        )
                    fresh_false[setting, strategy] += bool(set(fresh_selected) - signal)
                    fresh_hits[setting, strategy] += bool(set(fresh_selected) & signal)
                    records[setting, strategy].append(
                        (parent, tuple(c.candidate_id for c in rescored), fresh_selected)
                    )
    return tuple(
        SearchSummary(
            setting,
            strategy,
            rounds,
            budget,
            seed,
            _rate(count, rounds),
            _rate(hits[setting, strategy], rounds) if setting == "weak" else None,
            FreshSummary(
                _rate(fresh_false[setting, strategy], rounds),
                _rate(fresh_hits[setting, strategy], rounds) if setting == "weak" else None,
                tuple(r[0] for r in records[setting, strategy]),
                tuple(r[1] for r in records[setting, strategy]),
                tuple(r[2] for r in records[setting, strategy]),
                fresh_seed,
            )
            if fresh
            else None,
            StudentSummary(
                _rate(sum(bool(x) for x in student_discovery[strategy]), rounds),
                _rate(sum(bool(x) for x in student_fresh[strategy]), rounds),
                tuple(student_discovery[strategy]),
                tuple(student_fresh[strategy]),
            )
            if student and setting == "null"
            else None,
        )
        for (setting, strategy), count in false_counts.items()
    )


@dataclass(frozen=True)
class NullCalibration:
    rounds: int
    observations: int
    seed: int
    hac: Rate
    student: Rate


def iid_null_calibration(*, rounds: int, observations: int, seed: int) -> NullCalibration:
    """Compare HAC normal and classical Student t rejection on iid Gaussian nulls.

    Requires the optional SciPy package. Each test uses the same independent x and y.
    """
    if (
        type(rounds) is not int
        or rounds < 1
        or type(observations) is not int
        or observations < 3
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("invalid calibration parameters")
    student_t = _student_distribution()
    rng = np.random.default_rng(seed)
    hac_count = student_count = 0
    for _ in range(rounds):
        x = rng.normal(size=observations)
        y = rng.normal(size=observations)
        hac_count += tsic_regression(x, y).p_value < 0.05
        xc, yc = x - x.mean(), y - y.mean()
        slope = float(xc @ yc / (xc @ xc))
        residual = yc - slope * xc
        se = sqrt(float(residual @ residual) / (observations - 2) / float(xc @ xc))
        student_count += float(2 * student_t.sf(abs(slope / se), observations - 2)) < 0.05
    return NullCalibration(
        rounds, observations, seed, _rate(hac_count, rounds), _rate(student_count, rounds)
    )
