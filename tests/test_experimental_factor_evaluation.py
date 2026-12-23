import math
import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from joseph_mini.experimental.factor_evaluation import evaluate_factor

SUMMARY_KEYS = [
    "events",
    "valid_periods",
    "rank_ic",
    "icir",
    "spread_bps",
    "directional_bps",
]
PERIOD_KEYS = ["period", "events", "directional_bps", "rank_ic", "spread_bps"]


def _records(frame):
    return frame.to_dict("records")


def test_three_modes_keys_and_hand_computed_values():
    cross = [
        {"timestamp": "2025-03-03", "symbol": s, "score": sc, "forward_return": r}
        for s, sc, r in [("AU", 1, 0.01), ("RB", 2, 0.02), ("ES", 3, 0.03)]
    ] + [
        {"timestamp": "2025-03-04", "symbol": s, "score": sc, "forward_return": r}
        for s, sc, r in [("AU", 3, -0.02), ("RB", 1, 0.01), ("ES", 2, 0.0)]
    ]
    res = evaluate_factor(cross, mode="cross_sectional")
    assert list(res.summary) == SUMMARY_KEYS
    assert res.non_finite_dropped == 0
    assert [list(p) for p in res.periods] == [PERIOD_KEYS, PERIOD_KEYS]
    assert [p["rank_ic"] for p in res.periods] == pytest.approx([1.0, -1.0])
    assert [p["spread_bps"] for p in res.periods] == pytest.approx([200.0, -300.0])
    assert res.summary["events"] == 6 and res.summary["valid_periods"] == 2
    assert res.summary["rank_ic"] == pytest.approx(0.0)
    assert res.summary["icir"] == pytest.approx(0.0)
    assert res.summary["spread_bps"] == pytest.approx(-50.0)
    assert res.summary["directional_bps"] == pytest.approx(
        (0.01 + 0.02 + 0.03 - 0.02 + 0.01 + 0.0) / 6 * 10000
    )

    ts = [
        {"timestamp": f"2025-01-{d:02d}", "score": s, "forward_return": r}
        for d, s, r in [(2, 1, 0.01), (3, 2, 0.02), (4, 3, 0.0)]
    ] + [
        {"timestamp": f"2025-02-{d:02d}", "score": s, "forward_return": r}
        for d, s, r in [(2, 3, 0.03), (3, 1, -0.01)]
    ]
    res_ts = evaluate_factor(ts, mode="time_series")
    assert [p["period"] for p in res_ts.periods] == ["2025-01", "2025-02"]
    assert [p["rank_ic"] for p in res_ts.periods] == pytest.approx([-0.5, 1.0])
    assert math.isnan(res_ts.periods[1]["spread_bps"]) is False  # n=2 low/high non-empty

    ev = [
        {"timestamp": "2025-01-02", "score": -2.0, "direction": -1, "forward_return": -0.01},
        {"timestamp": "2025-01-03", "score": 2.0, "direction": -1, "forward_return": 0.01},
        {"timestamp": "2025-01-06", "score": -1.0, "direction": 1, "forward_return": 0.03},
    ]
    res_ev = evaluate_factor(ev, mode="event_strength")
    # score' = [2, 2, 1], actual' = [0.01, -0.01, 0.03], signed = actual'
    assert res_ev.summary["directional_bps"] == pytest.approx((0.01 - 0.01 + 0.03) / 3 * 10000)
    assert res_ev.periods[0]["rank_ic"] == pytest.approx(
        float(pd.Series([2, 2, 1]).rank().corr(pd.Series([0.01, -0.01, 0.03]).rank()))
    )


def test_ties_match_pandas_reference_and_degenerate_periods():
    rows = []
    for month, triples in [
        ("2025-01", [(1, 0.01), (1, 0.02), (2, 0.02), (4, -0.01)]),
        ("2025-02", [(5, 0.1), (5, 0.2), (5, 0.3)]),
        (
            "2025-03",
            [(7, 0.1)],
        ),
        ("2025-04", [(1, 0.1), (2, 0.2), (3, 0.3)]),
    ]:
        for i, (sc, ret) in enumerate(triples):
            rows.append({"timestamp": f"{month}-{i + 1:02d}", "score": sc, "forward_return": ret})
    res = evaluate_factor(rows, mode="time_series")
    frame = pd.DataFrame(rows)
    ref_ics = {}
    for month, group in frame.groupby(frame.timestamp.str.slice(0, 7)):
        ic = group.score.rank().corr(group.forward_return.rank())
        ref_ics[month] = ic
    assert res.periods[0]["rank_ic"] == pytest.approx(ref_ics["2025-01"], abs=1e-12)
    assert math.isnan(res.periods[1]["rank_ic"])
    assert math.isnan(res.periods[2]["rank_ic"])
    assert res.summary["valid_periods"] == 2
    expected_valid = [ref_ics["2025-01"], ref_ics["2025-04"]]
    assert res.summary["rank_ic"] == pytest.approx(np.mean(expected_valid))
    assert res.summary["icir"] == pytest.approx(
        np.mean(expected_valid) / np.std(expected_valid, ddof=1)
    )
    assert [p["events"] for p in res.periods] == [4, 3, 1, 3]


def test_non_finite_drop_count_after_direction_check():
    rows = [
        {"timestamp": f"2025-05-{i + 1:02d}", "score": sc, "direction": d, "forward_return": r}
        for i, (sc, d, r) in enumerate(
            [(1, 1, 0.01), (2, 1, 0.02), (float("nan"), 1, 0.03), (4, -1, 0.01)]
        )
    ]
    for extra_sc, extra_r in [(5, 0.05), (6, float("inf"))]:
        rows.append(
            {
                "timestamp": f"2025-05-1{len(rows)}",
                "score": extra_sc,
                "direction": 1,
                "forward_return": extra_r,
            }
        )
    # Above list has 4 + 2 = 6 rows: indices 2 and 5 non-finite -> 2 dropped.
    res = evaluate_factor(rows, mode="event_strength")
    assert res.non_finite_dropped == 2 and res.summary["events"] == 4

    bad_direction = [dict(r, direction=0) if i == 2 else r for i, r in enumerate(rows)]
    with pytest.raises(ValueError, match="direction"):
        evaluate_factor(bad_direction, mode="event_strength")


def test_validation_order_duplicates_symbols_timestamps_and_unknown_mode():
    base = [
        {
            "timestamp": datetime(2025, 1, 2, 16, 30, tzinfo=UTC),
            "symbol": "AU",
            "score": 1.0,
            "forward_return": 0.01,
        },
        {
            "timestamp": datetime(2025, 1, 3, 16, 30, tzinfo=UTC),
            "symbol": "AU",
            "score": 2.0,
            "forward_return": 0.02,
        },
    ]
    cross_one = evaluate_factor(base, mode="cross_sectional")
    assert cross_one.periods[0]["period"] == datetime(2025, 1, 3, 0, 30)
    ts_tz = [dict(r, symbol=None) for r in base]
    del ts_tz
    ts_rows = [
        {"timestamp": r["timestamp"], "score": r["score"], "forward_return": r["forward_return"]}
        for r in base
    ]
    assert evaluate_factor(ts_rows, mode="time_series").periods[0]["period"] == "2025-01"

    with pytest.raises(ValueError):
        evaluate_factor(base, mode="bad-mode")
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_factor(base + [dict(base[0])], mode="cross_sectional")
    dup_ts = [dict(base[0]), dict(base[1], timestamp=base[0]["timestamp"])]
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_factor(dup_ts, mode="time_series")
    with pytest.raises(ValueError):
        evaluate_factor([dict(r, symbol=None) for r in base], mode="cross_sectional")
    with pytest.raises(ValueError):
        evaluate_factor(
            [dict(base[0], symbol="AU"), dict(base[1], symbol="RB")], mode="time_series"
        )
    with pytest.raises(ValueError, match="timestamps"):
        evaluate_factor([dict(base[0], timestamp=None)], mode="cross_sectional")
    with pytest.raises(ValueError, match="columns"):
        evaluate_factor([{"timestamp": "2025-01-02", "score": 1.0}], mode="time_series")


def test_empty_and_all_nonfinite_inputs_return_nan_summary():
    empty = evaluate_factor([], mode="event_strength")
    assert empty.summary["events"] == 0 and empty.summary["valid_periods"] == 0
    assert empty.periods == [] and math.isnan(empty.summary["directional_bps"])
    all_nan = evaluate_factor(
        [{"timestamp": "2025-01-01", "score": float("nan"), "forward_return": 0.1}],
        mode="time_series",
    )
    assert all_nan.non_finite_dropped == 1 and all_nan.summary["events"] == 0


def test_pure_modules_import_without_pandas():
    code = (
        "import sys; import joseph_mini.experimental.signal_evaluation, "
        "joseph_mini.experimental.factor_evaluation; assert 'pandas' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
