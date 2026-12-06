import sys
from copy import deepcopy

import pytest
from test_batch_next_open import engine_bar, engine_day, make_engine

from joseph_mini.trading import day_engine
from joseph_mini.trading.simulator import NextBarOpenFillSimulator

A, B, C = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"


def test_recheck_between_fill_timestamps():
    a, b = engine_bar(2, "09:30", A), engine_bar(2, "09:30", B)
    result = engine_day(
        make_engine(200),
        2,
        [(A, 1, {A}, {A: a}), (B, 1, {B}, {B: b})],
        [{A: engine_bar(2, "10:00", A, 150)}, {B: engine_bar(2, "10:30", B)}],
    )
    assert [(o.symbol, o.status) for o in result.orders] == [(A, "FILLED"), (B, "CANCELLED")]
    assert result.actions[0].timestamp == engine_bar(2, "10:00", A).timestamp
    assert [fill.symbol for fill in result.fills] == [A]


def test_same_timestamp_fills_before_recheck():
    engine = make_engine(300)
    engine_day(
        engine,
        1,
        [(C, 1, {C}, {C: engine_bar(1, "09:30", C)})],
        [{C: engine_bar(1, "10:00", C)}],
        symbols=(A, B, C),
    )
    a, b, c = (engine_bar(2, "09:30", symbol) for symbol in (A, B, C))
    result = engine_day(
        engine,
        2,
        [(A, 1, {A}, {A: a}), (C, 0, {C}, {C: c}), (B, 1, {B}, {B: b})],
        [
            {A: engine_bar(2, "10:00", A, 150)},
            {C: engine_bar(2, "10:00", C)},
            {B: engine_bar(2, "10:30", B)},
        ],
        symbols=(A, B, C),
    )
    assert not result.actions
    assert [(f.symbol, f.timestamp.hour, f.timestamp.minute) for f in result.fills] == [
        (A, 10, 0),
        (C, 10, 0),
        (B, 10, 30),
    ]


def test_margin_records_for_marks_and_admission(monkeypatch):
    records = []
    original = day_engine.opening_margin

    def capture(*args):
        record = original(*args)
        records.append(record)
        return record

    monkeypatch.setattr(day_engine, "opening_margin", capture)
    a, b = engine_bar(2, "09:30", A), engine_bar(2, "09:30", B)
    mark = engine_bar(2, "10:00", A, 150)
    engine_day(
        make_engine(300),
        2,
        [(A, 1, {A}, {A: a}), (B, 1, {B}, {B: b}), (A, 1, {A}, {A: mark})],
        [{A: None}, {B: None}, {A: None}],
    )
    assert any(
        r.order_id.endswith("0-0")
        and (r.reserved_margin, r.required_margin, r.available_margin) == (100, 150, 200)
        for r in records
    )
    assert any(
        r.order_id.endswith("1-0")
        and (r.reserved_margin, r.required_margin, r.available_margin) == (100, 100, 200)
        for r in records
    )


@pytest.mark.parametrize("mark_time,kept", [("11:00", True), (None, False), ("11:30", False)])
def test_release_recheck_uses_only_known_batch_marks(mark_time, kept):
    a = engine_bar(2, "09:35", A)
    b = engine_bar(2, "09:35", B)
    later = {C: engine_bar(2, "11:00" if mark_time != "11:30" else "11:30", C)}
    if mark_time is not None:
        later[A] = engine_bar(2, mark_time, A, 50)
    result = engine_day(
        make_engine(200),
        2,
        [(A, 1, {A}, {A: a}), (B, 1, {B}, {B: b}), (C, 0, {C}, later)],
        [{A: None}, {B: engine_bar(2, "11:00", B, 150)}, {C: None}],
        symbols=(A, B, C),
    )
    a_actions = [action for action in result.actions if action.order_id.endswith("0-0")]
    if kept:
        assert not a_actions
    else:
        assert len(a_actions) == 1
        assert a_actions[0].timestamp == engine_bar(2, "11:00", B).timestamp
        assert a_actions[0].required_margin == 100
        assert a_actions[0].available_margin == 50


def test_waiting_margin_records_follow_order_lifecycle():
    snapshots = []
    old_trace = sys.gettrace()

    def trace(frame, event, arg):
        if frame.f_code.co_name == "execution_events" and event == "line":
            state = frame.f_locals
            if "waiting_margins" in state:
                snapshots.append(
                    (
                        tuple(e[0].order_id for e in state["waiting"] if e[0].offset == "OPEN"),
                        dict(state["waiting_margins"]),
                    )
                )
        return trace

    a, b = engine_bar(2, "09:30", A), engine_bar(2, "09:30", B)
    try:
        sys.settrace(trace)
        engine_day(
            make_engine(300),
            2,
            [
                (A, 1, {A}, {A: a}),
                (B, 1, {B}, {B: b}),
                (A, 1, {A}, {A: engine_bar(2, "10:00", A, 150)}),
            ],
            [{A: None}, {B: None}, {A: None}],
        )
    finally:
        sys.settrace(old_trace)
    complete = [records for ids, records in snapshots if len(ids) == 2 and set(ids) == set(records)]
    assert complete
    assert any(
        sorted((r.reserved_margin, r.required_margin, r.available_margin) for r in records.values())
        == [(100, 100, 200), (100, 150, 200)]
        for records in complete
    )
    assert snapshots[-1] == ((), {})


def test_cancellation_refreshes_remaining_record(monkeypatch):
    checked = []
    original = day_engine.SimpleMarginChecker.check_margin

    def check(self, order, account, *args):
        checked.append((order.order_id, order.price, account.available_cash))
        return original(self, order, account, *args)

    monkeypatch.setattr(day_engine.SimpleMarginChecker, "check_margin", check)
    a, b, c = (engine_bar(2, "09:30", symbol) for symbol in (A, B, C))
    result = engine_day(
        make_engine(300),
        2,
        [(A, 1, {A}, {A: a}), (B, 1, {B}, {B: b}), (C, 1, {C}, {C: c})],
        [{A: engine_bar(2, "10:00", A, 150)}, {B: None}, {C: None}],
        symbols=(A, B, C),
    )
    assert [action.order_id for action in result.actions] == ["target-2025-01-02-2-0"]
    assert ("target-2025-01-02-1-0", 100, 150) in checked


def test_late_cancelled_fill_fails_day_without_changing_engine():
    class LateFill(NextBarOpenFillSimulator):
        def simulate(self, order, bar, next_bar=None):
            fills = super().simulate(order, bar, next_bar)
            if order.symbol == C:
                fills.append(
                    fills[0].model_copy(
                        update={"order_id": "target-2025-01-02-2-0", "fill_id": "late"}
                    )
                )
            return fills

    engine = make_engine(300)
    engine_day(
        engine, 1, [(C, 0, {C}, {C: engine_bar(1, "09:30", C)})], [{C: None}], symbols=(A, B, C)
    )
    before = deepcopy(engine.__dict__)
    engine._fill_policy = LateFill()
    before["_fill_policy"] = engine._fill_policy
    a, b, c = (engine_bar(2, "09:30", symbol) for symbol in (A, B, C))
    with pytest.raises(ValueError, match="order cannot receive fills"):
        engine_day(
            engine,
            2,
            [(A, 1, {A}, {A: a}), (C, 1, {C}, {C: c}), (B, 1, {B}, {B: b})],
            [
                {A: engine_bar(2, "10:00", A, 150)},
                {C: engine_bar(2, "11:00", C)},
                {B: engine_bar(2, "10:30", B)},
            ],
            symbols=(A, B, C),
        )
    assert engine.__dict__["_date"] == before["_date"]
    assert engine.__dict__["_order_ids"] == before["_order_ids"]
    assert engine._ledger.entries() == before["_ledger"].entries()
    assert engine._positions.get_all_positions() == before["_positions"].get_all_positions()
