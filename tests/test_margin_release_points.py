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
