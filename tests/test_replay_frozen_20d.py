import json
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from fixtures import frozen_replay
from gateway_stub import gateway_engine
from replay_frozen_20d import intraday_parity
from test_frozen_capture_replay import capture, replay_capture_days

OLD, NEW = "CFFEX.IF2503", "CFFEX.IF2506"
FIRST, SECOND = date(2025, 1, 2), date(2025, 1, 3)


def snapshot(seq, day, clock, symbol, kind, capital, margin, count):
    return {
        "trace_type": "equity_snapshot",
        "event_sequence": seq,
        "trading_date": day.isoformat(),
        "timestamp": f"{day.isoformat()}T{clock}+08:00",
        "symbol": symbol,
        "snapshot_kind": kind,
        "capital": capital,
        "margin_occupied": margin,
        "unrealized_pnl": 0.0,
        "equity": capital,
        "position_count": count,
    }


def other(kind, seq, day, clock, symbol):
    return {
        "trace_type": kind,
        "event_sequence": seq,
        "trading_date": day.isoformat(),
        "timestamp": f"{day.isoformat()}T{clock}+08:00",
        "symbol": symbol,
    }


def baseline():
    """One opening fill, then a roll: values are computed by hand from the fixture."""
    return [
        snapshot(1, FIRST, "00:00:00", None, "initial", 10000.0, 0.0, 0),
        other("position", 2, FIRST, "10:00:00", OLD),
        snapshot(3, FIRST, "10:00:00", OLD, "intraday", 9999.9, 100.0, 1),
        other("fill", 4, FIRST, "10:00:00", OLD),
        snapshot(5, FIRST, "10:00:00", OLD, "intraday", 9999.9, 100.0, 1),
        other("settlement", 6, FIRST, "15:00:00", OLD),
        snapshot(7, FIRST, "15:00:00", None, "day_end", 10049.9, 105.0, 1),
        snapshot(1, SECOND, "09:30:00", None, "intraday", 10049.9, 105.0, 1),
        other("position", 2, SECOND, "10:00:00", OLD),
        snapshot(3, SECOND, "10:00:00", OLD, "intraday", 10099.79, 0.0, 0),
        other("fill", 4, SECOND, "10:00:00", OLD),
        other("position", 5, SECOND, "10:00:00", NEW),
        snapshot(6, SECOND, "10:00:00", NEW, "intraday", 10099.59, 300.0, 1),
        other("fill", 7, SECOND, "10:00:00", NEW),
        snapshot(8, SECOND, "10:00:00", NEW, "intraday", 10099.59, 300.0, 1),
        other("settlement", 9, SECOND, "15:00:00", NEW),
        snapshot(10, SECOND, "15:00:00", None, "day_end", 10199.59, 315.0, 1),
    ]


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setattr(frozen_replay, "TradingDayEngine", gateway_engine)
    return replay_capture_days(capture(), days=[FIRST, SECOND], notional_basis=10000)


def run(tmp_path, rows, results, fee_delta=None):
    (tmp_path / "traces").mkdir(parents=True)
    (tmp_path / "traces" / "traces.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    return intraday_parity(
        results,
        [FIRST, SECOND],
        tmp_path,
        closes={
            (datetime(2025, 1, 2, 10), OLD): 100.0,
            (datetime(2025, 1, 3, 10), OLD): 110.0,
            (datetime(2025, 1, 3, 10), NEW): 200.0,
        },
        multipliers={OLD: 10.0, NEW: 10.0},
        margin_rate=lambda day, symbol: 0.1 if day == FIRST else (0.15 if symbol == NEW else 0.2),
        settle_price=lambda day, symbol: {
            (FIRST, OLD): 105.0,
            (SECOND, OLD): 110.0,
            (SECOND, NEW): 210.0,
        }[day, symbol],
        fee_delta=fee_delta or {},
    )


def test_intraday_parity_matches_a_hand_computed_baseline(tmp_path, replay):
    frame, notes = run(tmp_path, baseline(), replay)
    deltas = [
        column
        for column in frame.columns
        if column.endswith("_delta") and column != "fee_rounding_delta"
    ]
    assert len(frame) == 9
    assert notes == []
    assert frame[deltas].abs().to_numpy().max() < 1e-9


def test_intraday_parity_attributes_cash_to_fee_and_reports_other_differences(tmp_path, replay):
    rows = baseline()
    new_fill = replay[1].fills[1].fill_id
    for row in rows[12:]:
        if row["trace_type"] == "equity_snapshot":
            row["capital"] -= 0.004
            row["equity"] -= 0.004
    frame, _ = run(tmp_path, rows, replay, fee_delta={new_fill: -0.004})
    after = frame[
        frame["event_sequence"].isin([6, 8, 10]) & (frame["trading_date"] == SECOND.isoformat())
    ]
    assert after["capital_delta"].tolist() == pytest.approx([0.004] * 3)
    assert after["equity_delta"].tolist() == pytest.approx([0.004] * 3)
    assert frame["capital_unexplained"].abs().max() < 1e-9

    rows = baseline()
    rows[2]["capital"] = 9999.0
    rows[2]["equity"] = 9999.0
    frame, _ = run(tmp_path / "other", rows, replay)
    assert frame["capital_delta"].abs().max() == pytest.approx(0.9)
    assert frame["capital_unexplained"].abs().max() == pytest.approx(0.9)


def test_intraday_parity_reports_a_different_execution_order(tmp_path, replay):
    rows = baseline()[8:]
    reordered = [
        rows[0],
        other("position", 2, SECOND, "10:00:00", NEW),
        snapshot(3, SECOND, "10:00:00", NEW, "intraday", 10099.59, 300.0, 1),
        other("fill", 4, SECOND, "10:00:00", NEW),
        other("position", 5, SECOND, "10:00:00", OLD),
        snapshot(6, SECOND, "10:00:00", OLD, "intraday", 10099.79, 0.0, 0),
        other("fill", 7, SECOND, "10:00:00", OLD),
        rows[-2],
        rows[-1],
    ]
    frame, notes = run(tmp_path, baseline()[:8] + reordered, replay)
    assert len(frame) == 8
    assert len(notes) == 1
    assert "baseline" in notes[0] and "Mini" in notes[0]


def test_intraday_parity_rejects_a_snapshot_without_a_bar(tmp_path, replay):
    (tmp_path / "traces").mkdir(parents=True)
    (tmp_path / "traces" / "traces.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in baseline())
    )
    with pytest.raises(ValueError, match="no bar to mark"):
        intraday_parity(
            replay,
            [FIRST, SECOND],
            tmp_path,
            closes={(datetime(2025, 1, 3, 10), OLD): 110.0, (datetime(2025, 1, 3, 10), NEW): 200.0},
            multipliers={OLD: 10.0, NEW: 10.0},
            margin_rate=lambda day, symbol: 0.1,
            settle_price=lambda day, symbol: 105.0,
            fee_delta={},
        )
