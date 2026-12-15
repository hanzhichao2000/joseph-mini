import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from joseph_mini.experimental.stats import fdr, monthly_scores, random_control, tsic_regression

ROOT = Path(__file__).parent / "fixtures" / "experimental" / "reference"


def load(name):
    return json.loads((ROOT / name).read_text())


def test_fixed_sample_matches_reference_statistic():
    inputs = load("inputs.json")
    reference = load("hac_reference.json")
    result = tsic_regression(np.array(inputs["factor"]), np.array(inputs["forward_return"]))
    assert result.lag_rule == "nw1994"
    assert result.lag == reference["lag"]
    for field in ("beta", "se_hac", "t_stat"):
        assert getattr(result, field) == pytest.approx(reference[field], abs=1e-9)


@pytest.mark.parametrize("method", ["bh", "by"])
def test_fixed_sample_matches_reference_values(method):
    result = fdr(load("inputs.json")["p_values"], method=method)
    reference = load("fdr_reference.json")[method]
    np.testing.assert_array_equal(result.reject, reference["reject"])
    np.testing.assert_allclose(result.adjusted, reference["adjusted"], rtol=0, atol=1e-12)


def test_monthly_scores_drops_short_month_and_computes_metrics():
    dates = (
        [date(2025, 1, d) for d in range(1, 4)]
        + [date(2025, 2, d) for d in range(1, 4)]
        + [date(2025, 3, 1)]
    )
    result = monthly_scores(dates, [-3, -2, -1, 1, 2, 3, 0], [-3, 2, -1, 3, -1, 2, 1], horizon="5d")
    assert result.dropped_months == 1
    assert result.hit_rate == pytest.approx(4 / 7)
    assert result.zero_excluded == 1
    assert result.high_minus_low == pytest.approx(2.0)


def test_median_split_omits_constant_and_midpoint_ties():
    dates = [date(2025, month, day) for month in (1, 2) for day in range(1, 4)]
    constant = monthly_scores(dates, [1] * 6, [1, 2, 3, 4, 5, 6], horizon="5d")
    assert np.isnan(constant.high_minus_low)
    assert (constant.n_low, constant.n_high) == (0, 0)
    scores = [1, 2, 3, 3, 4, 5]
    returns = [1, 2, 10, 20, 5, 6]
    result = monthly_scores(dates, scores, returns, horizon="5d")
    reverse = monthly_scores(dates[::-1], scores[::-1], returns[::-1], horizon="5d")
    assert result == reverse
    assert (result.n_low, result.n_high) == (2, 2)
    assert result.high_minus_low == pytest.approx(4.0)


def test_monthly_ic_uses_two_variable_observations_and_drops_singleton():
    result = monthly_scores(
        [date(2025, 1, 1), date(2025, 1, 2), date(2025, 2, 1)],
        [1, 2, 0],
        [2, 1, 1],
        horizon="1d",
    )
    assert result.valid_months == 1
    assert result.dropped_months == 1
    assert result.monthly_ic["2025-01"] == pytest.approx(-1.0)
    assert result.zero_excluded == 1
    assert result.hit_rate == pytest.approx(2 / 3)


def test_hit_rate_includes_zero_observations():
    result = monthly_scores(
        [date(2025, 1, i) for i in range(1, 5)],
        [1, 0, -1, 2],
        [1, 1, -1, 0],
        horizon="1d",
    )
    assert result.hits == 2
    assert result.zero_excluded == 2
    assert result.hit_rate == 0.5


def test_hac_rejects_insufficient_data():
    with pytest.raises(ValueError):
        tsic_regression(np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0]), lag=3)


def test_selection_applies_fdr_before_t_ranking():
    from joseph_mini.experimental import stats

    candidates = [
        stats.CandidateResult("a", 0.001, 2.0),
        stats.CandidateResult("b", 0.002, -4.0),
        stats.CandidateResult("c", 0.9, 10.0),
        stats.CandidateResult("d", 0.003, 0.5),
    ]
    selected = stats.select_survivors(candidates, min_abs_t=1, max_survivors=1)
    assert [candidate.candidate_id for candidate in selected] == ["b"]


def test_random_control_uses_whole_set_selector():
    from joseph_mini.experimental import stats

    rounds = []

    def selector(candidates):
        rounds.append(tuple(candidate.candidate_id for candidate in candidates))
        return stats.select_survivors(candidates, alpha=0.5)

    report = random_control(
        rounds=3,
        candidates=7,
        selector=selector,
        null_returns=lambda rng, n: rng.normal(size=n),
        seed=7,
    )
    assert len(rounds) == 3
    assert all(len(candidates) == 7 for candidates in rounds)
    for candidates, survivors, count in zip(
        rounds, report.per_round_survivors, report.per_round_passes, strict=True
    ):
        assert set(survivors) <= set(candidates)
        assert len(survivors) == count


def test_random_control_replays_frozen_rules_for_each_full_round():
    from joseph_mini.experimental import stats

    rules = {
        "stage": "discovery_screening",
        "population": "distinct_trials_with_p",
        "alpha": 0.05,
        "method": "bh",
        "min_abs_t": 1.0,
        "dedup_by": "formula_hash",
        "dedup_keep": "max_abs_t",
        "rank_by": "abs_t_desc",
        "tie_break": "trial_key_asc",
        "max_survivors": 5,
    }
    calls = []

    def selector(candidates, **kwargs):
        calls.append((len(candidates), kwargs))
        return stats.select_survivors(candidates, **kwargs)

    random_control(
        rounds=3,
        candidates=7,
        selector=selector,
        rules=rules,
        null_returns=lambda rng, n: rng.normal(size=n),
        seed=7,
    )
    assert calls == [(7, {**rules, "dedup_by": "candidate_id"})] * 3


def test_null_data_report():
    report = random_control(
        rounds=10,
        candidates=50,
        null_returns=lambda rng, n: rng.normal(size=n),
        seed=7,
    )
    assert len(report.per_round_passes) == 10
    assert report.rounds_with_pass == sum(count > 0 for count in report.per_round_passes)
    assert report.proportion == report.rounds_with_pass / 10


def test_zero_scores_are_reported_in_direction_diagnostics():
    result = monthly_scores(
        [date(2025, 1, i) for i in range(1, 5)], [1, 0, -1, 2], [1, 1, -1, 0], horizon="1d"
    )
    assert result.zero_excluded == 2
    assert result.hit_rate == 0.5
    assert result.hits == 2
