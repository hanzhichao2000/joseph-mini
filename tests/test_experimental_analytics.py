from datetime import date

import numpy as np
import pytest

from joseph_mini.experimental.analytics import evaluate_factor, evaluate_nav, evaluate_portfolio


def test_factor_preserves_reviews_ties_and_late_listings():
    ic = evaluate_factor(
        [[1, 2, np.nan], [2, 1, 1], [1, 1, 1]], [[0, 3, np.nan], [1, 2, 3], [2, 3, 4]]
    )
    np.testing.assert_allclose(ic, [1, -np.sqrt(0.75), np.nan])
    with pytest.raises(ValueError):
        evaluate_factor([[1, 2]], [[np.nan, 3]])


def test_weight_timing_fractional_exposure_and_cash():
    nav = evaluate_portfolio(
        [[0.6, 0.3], [0, 1], [0, 0], [1, 0]], [[1, 1], [0.02, -0.01], [np.nan, 0.1], [1, 1]]
    )
    np.testing.assert_allclose(nav, [1, 1.009, 1.1099, 1.1099])


@pytest.mark.parametrize("weights", [[-1], [1.1], [np.nan]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        evaluate_portfolio([weights], [[0]])


def test_missing_held_return_and_misalignment():
    with pytest.raises(ValueError):
        evaluate_portfolio([[1], [0]], [[0], [np.nan]])
    with pytest.raises(ValueError):
        evaluate_portfolio([[1]], [[0, 1]])


def test_nav_includes_entry_fee_and_cross_year_returns():
    report = evaluate_nav([date(2023, 12, 31), date(2024, 1, 1)], [0.99, 1.089])
    assert report.annual == pytest.approx({2023: -0.01, 2024: 0.1})
    np.testing.assert_allclose(report.drawdown, [-0.01, 0])
    assert report.metrics["total"] == pytest.approx(0.089)
    assert report.metrics["max_drawdown"] == pytest.approx(-0.01)
    assert report.metrics["sharpe"] == pytest.approx(
        0.045 * np.sqrt(252) / np.std([-0.01, 0.1], ddof=1)
    )
    assert report.metrics["calmar"] == pytest.approx(report.metrics["cagr"] / 0.01)


def test_flat_nav_and_invalid_inputs():
    day = date(2024, 1, 1)
    report = evaluate_nav([day], [1])
    assert np.isnan(report.metrics["sharpe"]) and np.isnan(report.metrics["calmar"])
    with pytest.raises(ValueError):
        evaluate_nav([day, day], [1, 1])
    with pytest.raises(ValueError):
        evaluate_nav([day], [0])
