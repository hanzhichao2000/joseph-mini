import pytest
from cost_stub import Costs
from gateway_stub import gateway_engine
from test_batch_next_open import engine_bar

from joseph_mini.experimental import hard_risk as experimental_hard_risk
from joseph_mini.trading import day_engine, reference_owner

A, B, C = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"


def make_engine(capital=100):
    return gateway_engine(
        initial_capital=capital,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        gateway_inputs={"fill_timing": "next_open"},
    )


def engine_day(engine, day, opportunities, fill_bars, finalize=False, symbols=(A, B)):
    from datetime import date, datetime

    dummy = "CFFEX.IM2502"
    moments = {}
    for bars in fill_bars:
        for bar in bars.values():
            if bar is not None:
                moments.setdefault(bar.timestamp, {})[bar.symbol] = bar
    entries = list(opportunities)
    for stamp, bars in moments.items():
        matches = [
            i for i, entry in enumerate(entries) if next(iter(entry[3].values())).timestamp == stamp
        ]
        if matches:
            i = matches[0]
            symbol, quantity, managed, existing = entries[i]
            entries[i] = (symbol, quantity, managed, {**bars, **existing})
        else:
            dummy_bar = engine_bar(day, stamp.strftime("%H:%M"), dummy)
            entries.append((dummy, 0, {dummy}, {dummy: dummy_bar, **bars}))
    entries.sort(key=lambda entry: next(iter(entry[3].values())).timestamp)
    all_symbols = (*symbols, dummy)
    return engine.replay_target_day(
        trading_date=date(2025, 1, day),
        opportunities=entries,
        settlement_price=dict.fromkeys(all_symbols, 100),
        margin_rates=dict.fromkeys(all_symbols, 1),
        settlement_timestamp=datetime(2025, 1, day, 15),
        next_open=True,
        finalize=finalize,
    )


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

    monkeypatch.setattr(reference_owner, "opening_margin", capture)
    a, b = engine_bar(2, "09:30", A), engine_bar(2, "09:30", B)
    mark = engine_bar(2, "09:30", A, 150)
    engine_day(
        make_engine(300),
        2,
        [
            (A, 1, {A}, {A: a}),
            (B, 1, {B}, {B: b}),
            (C, 0, {C}, {C: engine_bar(2, "09:30", C), A: mark}),
        ],
        [],
        symbols=(A, B, C),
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
    engine = make_engine(300)
    a, b = engine_bar(2, "09:30", A), engine_bar(2, "09:30", B)
    engine_day(engine, 2, [(A, 1, {A}, {A: a}), (B, 1, {B}, {B: b})], [{A: None}])
    assert sorted(
        record.reserved_margin for record in engine.order_owner._reserved_margins.values()
    ) == [
        100,
        100,
    ]
    next_a = engine_bar(3, "10:00", A, 150)
    engine_day(engine, 3, [(A, 1, {A}, {A: next_a})], [{A: None}])
    assert len(engine.order_owner._reserved_margins) == 1
    assert next(iter(engine.order_owner._reserved_margins.values())).reserved_margin == 100


def test_cancellation_refreshes_remaining_record(monkeypatch):
    checked = []
    original = experimental_hard_risk.SimpleMarginChecker.check_margin

    def check(self, order, account, *args):
        checked.append((order.order_id, order.price, account.available_cash))
        return original(self, order, account, *args)

    monkeypatch.setattr(experimental_hard_risk.SimpleMarginChecker, "check_margin", check)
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


def test_held_opening_reservation_survives_day_end():
    engine = make_engine(150)
    a = engine_bar(1, "10:00", A)
    first = engine_day(engine, 1, [(A, 1, {A}, {A: a})], [{A: None}])
    assert not first.fills
    assert len(engine.order_owner._reserved_margins) == 1
    b = engine_bar(2, "10:00", B)
    second = engine_day(engine, 2, [(B, 1, {B}, {B: b})], [{B: None}])
    assert second.allocations[0].admitted_quantity == 0.5
