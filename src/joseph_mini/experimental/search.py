"""Small paired simulation of fixed and feedback-driven candidate searches."""

from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist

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


def search_simulation(*, rounds: int, budget: int, seed: int) -> tuple[SearchSummary, ...]:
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
    rng = np.random.default_rng(seed)
    size = (budget + 1) // 2
    false_counts = {(s, m): 0 for s in ("null", "weak") for m in ("fixed", "adaptive")}
    hits = false_counts.copy()
    for _ in range(rounds):
        factors = rng.normal(size=(size, 250))
        innovations = rng.normal(size=(budget - size, 250))
        noise = rng.normal(size=250)
        fixed = int(rng.integers(size))
        for setting, target in (("null", noise), ("weak", noise + 0.15 * factors[0])):
            first = [_score(f"base:{i}", x, target) for i, x in enumerate(factors)]
            best = max(range(size), key=lambda i: abs(first[i].t_stat))
            for strategy, parent in (("fixed", fixed), ("adaptive", best)):
                variants = [
                    _score(f"variant:{parent}:{i}", 0.8 * factors[parent] + 0.6 * eps, target)
                    for i, eps in enumerate(innovations)
                ]
                selected = {c.candidate_id for c in select_survivors(first + variants)}
                signal = {"base:0"} if setting == "weak" else set()
                if parent == 0 and setting == "weak":
                    signal.update(c.candidate_id for c in variants)
                false_counts[setting, strategy] += bool(selected - signal)
                hits[setting, strategy] += bool(selected & signal)
    return tuple(
        SearchSummary(
            setting,
            strategy,
            rounds,
            budget,
            seed,
            _rate(count, rounds),
            _rate(hits[setting, strategy], rounds) if setting == "weak" else None,
        )
        for (setting, strategy), count in false_counts.items()
    )
