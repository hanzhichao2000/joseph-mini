from datetime import date

import numpy as np
import pytest

from joseph_mini.cash_batch import CashSession
from joseph_mini.cash_benchmark import run_equal_weight
from joseph_mini.cash_weights import CashAccountPlan, run_cash_weights
from joseph_mini.experimental.analytics import evaluate_equal_weight

A, B, C, D = [date(2024, 1, i) for i in range(1, 5)]


def session(day, x, y, **kwargs):
    return CashSession(day, {"X": x, "Y": y}, {"X": 0, "Y": 0}, {"X": 1, "Y": 1}, **kwargs)


def test_weights_drift_until_the_next_review():
    mask = [[True, True], [False, False], [True, True], [False, False]]
    prices = [[10, 10], [20, 10], [30, 10], [30, 20]]
    np.testing.assert_allclose(evaluate_equal_weight(mask, prices), [1, 1.5, 2, 3])
    rows = [session(d, *p) for d, p in zip((A, B, C, D), prices, strict=True)]
    result = run_equal_weight(rows, {A: ["X", "Y"], C: ["X", "Y"]}, capital=120, fee_bp=0)
    assert list(result.values()) == [120, 180, 240, 360]


def test_expansion_and_delayed_dividend_exclude_unavailable_cash():
    rows = [
        session(A, 10, 0),
        CashSession(B, {"X": 9, "Y": 10}, {"X": 1}, {"X": 1}, {"X": D}),
        session(C, 9, 20),
        session(D, 9, 20),
    ]
    result = run_equal_weight(rows, {A: ["X"], B: ["X", "Y"]}, capital=100, fee_bp=0)
    assert list(result.values()) == [100, 100, 140, 140]
    np.testing.assert_allclose(
        evaluate_equal_weight(
            [[True, False], [True, True], [False, False]], [[10, np.nan], [10, 10], [10, 20]]
        ),
        [1, 1, 1.5],
    )


def test_fees_and_suspension():
    rows = [session(A, 10, 10), session(B, 20, 10, suspended=frozenset(["Y"])), session(C, 30, 10)]
    result = run_equal_weight(rows, {A: ["X", "Y"], B: ["X", "Y"]}, capital=100, fee_bp=100)
    assert list(result.values()) == pytest.approx([99.2, 139.2, 179.2])


def test_unknown_calendar_and_missing_marks():
    with pytest.raises(ValueError):
        run_equal_weight([session(A, 1, 1)], {B: ["Y"]}, capital=10, fee_bp=0)
    with pytest.raises(ValueError):
        evaluate_equal_weight([[True], [False]], [[1], [np.nan]])


def test_single_member_review_reinvests_cash():
    rows = [session(A, 10, 10), session(B, 5, 10)]
    result = run_equal_weight(rows, {A: ["X"], B: ["X"]}, capital=100, fee_bp=100)
    # The benchmark reinvests residual cash on review; a repeated 100% target
    # in run_cash_weights deliberately preserves the original shares.
    assert result[B] == pytest.approx(54.05)
    plan = CashAccountPlan(date(2023, 12, 31), 100, 100, lambda previous, day: {"X": 1})
    assert run_cash_weights(rows, plan)[-1].nav == pytest.approx(54.1)
