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
    assert result.hit_rate == pytest.approx(4 / 6)
    assert result.zero_excluded == 1
    assert result.high_minus_low == pytest.approx(1.0)


def test_hac_rejects_insufficient_data():
    with pytest.raises(ValueError):
        tsic_regression(np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0]), lag=3)


def test_null_data_report():
    report = random_control(
        rounds=10,
        candidates=50,
        acceptance=lambda s, r: bool(np.mean(s * r) > 0),
        null_returns=lambda rng, n: rng.normal(size=n),
        seed=7,
    )
    assert len(report.per_round_passes) == 10
    assert report.rounds_with_pass == sum(count > 0 for count in report.per_round_passes)
    assert report.proportion == report.rounds_with_pass / 10


def test_zero_scores_excluded_from_direction_hit_rate():
    result = monthly_scores(
        [date(2025, 1, i) for i in range(1, 5)], [1, 0, -1, 2], [1, 1, -1, 0], horizon="1d"
    )
    assert result.zero_excluded == 2
    assert result.hit_rate == 1.0
