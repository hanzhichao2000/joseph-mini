import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from test_margin_release_points import engine_bar, engine_day, make_engine

A = "CFFEX.IF2502"
B = "CFFEX.IH2502"


def test_recheck_later_mark_releases_reservation():
    a = engine_bar(2, "10:00", A)
    marked = engine_bar(2, "10:00", A, 200)
    b = engine_bar(2, "10:10", B)
    engine = make_engine(150)
    result = engine_day(
        engine,
        2,
        [
            (A, 1, {A}, {A: a, B: engine_bar(2, "10:00", B)}),
            (B, 0, {B}, {B: engine_bar(2, "10:00", B), A: marked}),
            (B, 1, {B}, {B: b}),
        ],
        [{B: engine_bar(2, "11:00", B)}],
    )
    assert [(o.symbol, o.status) for o in result.orders] == [(B, "FILLED"), (A, "CANCELLED")]
    action = result.actions[0]
    assert (action.required_margin, action.available_margin) == (200, 100)
    assert action.reason.startswith("Insufficient margin:")
    assert result.orders[1].reason == action.reason
    assert action.timestamp == engine_bar(2, "11:00", B).timestamp


def test_recheck_keeps_decision_price_when_no_new_bar():
    a = engine_bar(2, "10:00", A)
    b = engine_bar(2, "10:30", B)
    result = engine_day(
        make_engine(150),
        2,
        [(A, 1, {A}, {A: a}), (B, 1, {B}, {B: b})],
        [{A: None}, {B: None}],
    )
    assert not result.actions
    assert result.allocations[1].admitted_quantity == 0.5
    assert all(o.reason == None for o in result.orders)


def test_reverse_decision_order_and_reserved_decision_price():
    a = engine_bar(2, "10:00", A)
    b = engine_bar(2, "10:00", B)
    c = "CFFEX.IC2502"
    b_mark = engine_bar(2, "10:00", B, 130)
    engine = make_engine(200)
    result = engine_day(
        engine,
        2,
        [
            (A, 1, {A}, {A: a}),
            (B, 1, {B}, {B: b}),
            (c, 0, {c}, {c: engine_bar(2, "10:00", c, 50), B: b_mark}),
            (c, 1, {c}, {c: engine_bar(2, "10:10", c, 50)}),
        ],
        [{c: engine_bar(2, "10:20", c, 50)}],
        symbols=(A, B, c),
    )
    assert len(result.actions) == 1
    action = result.actions[0]
    assert action.order_id == "target-2025-01-02-1-0"
    assert (action.required_margin, action.available_margin) == (130, 100)
    assert [(o.order_id, o.reason) for o in result.orders] == [(action.order_id, action.reason)]
    remaining = engine.order_owner._oms.snapshot("target-2025-01-02-0-0")
    assert remaining.status == "ACCEPTED"
    assert remaining.reason is None
    assert engine.order_owner._reserved_margins[remaining.order_id].reserved_margin == 100


def test_recheck_leaves_closing_order_alone():
    engine = make_engine(200)
    engine_day(
        engine, 1, [(A, 1, {A}, {A: engine_bar(1, "10:00", A)})], [{A: engine_bar(1, "11:00", A)}]
    )
    result = engine_day(engine, 2, [(A, 0, {A}, {A: engine_bar(2, "10:00", A)})], [{A: None}])
    assert not result.actions
    assert not result.fills
    assert [
        (order.offset, order.symbol) for order, _, _ in engine.order_owner._held_orders.values()
    ] == [("CLOSE", A)]


def test_cancelled_order_rejects_fill():
    from joseph_mini.trading.models import Fill, Order
    from joseph_mini.trading.oms import OrderManager

    bar = engine_bar(2, "10:00", A)
    order = Order(
        order_id="order", timestamp=bar.timestamp, symbol=A, side="BUY", offset="OPEN", quantity=1
    )
    oms = OrderManager()
    oms.submit(order)
    oms.accept(order.order_id)
    oms.cancel(order.order_id, "risk")
    fill = Fill(
        timestamp=bar.timestamp,
        symbol=A,
        side="BUY",
        offset="OPEN",
        fill_id="fill",
        order_id="order",
        fill_price=100,
        fill_quantity=1,
        trading_date=bar.trading_date,
    )
    with pytest.raises(ValueError):
        oms.apply_fill(fill)
    assert oms.snapshot(order.order_id).filled_quantity == 0


def test_day_end_recheck_before_session_end(monkeypatch):
    from joseph_mini.experimental.hard_risk import MarginCheckResult, SimpleMarginChecker

    original = SimpleMarginChecker.check_margin
    calls = 0

    def check(self, *args):
        nonlocal calls
        calls += 1
        if calls == 2:
            return MarginCheckResult(False, 100, 100, "end risk")
        return original(self, *args)

    monkeypatch.setattr(SimpleMarginChecker, "check_margin", check)
    bar = engine_bar(2, "10:00", A)
    result = engine_day(make_engine(), 2, [(A, 1, {A}, {A: bar})], [{A: None}])
    assert result.orders[0].reason == "end risk"
    assert result.actions[0].reason == "end risk"
    assert result.actions[0].timestamp.hour == 15
    assert calls == 2


def test_batch_publishes_margin_cancellation(tmp_path, monkeypatch):
    import weight_stub
    from test_batch_next_open import NextOpenStub
    from test_batch_weights import env_builder, rows, run, shanghai
    from test_prepare_only_selector_deferred import install_v2_bundle

    def bar_edit(day, symbol, row):
        if day == "2025-01-02" and symbol == "CFFEX.IF2503":
            row["open_interest"] = 9000.0

    def terms_edit(day, symbol, row):
        if day in ("2025-01-02", "2025-01-03"):
            rate = 0.95 if symbol == "CFFEX.IF2503" else 0.5
            for field in (
                "margin_rate_long",
                "margin_rate_short",
                "hedge_margin_rate_long",
                "hedge_margin_rate_short",
            ):
                row[field] = rate

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    bundle_plugin, sources = install_v2_bundle(
        monkeypatch, bar_edit=bar_edit, terms_edit=terms_edit
    )
    build = env_builder(tmp_path, monkeypatch)
    data = rows()
    extra_minutes = [{**row, "subject": row["symbol"]} for row in data["future-bar-minute"]]
    data["future-bar-minute"].extend(extra_minutes)
    stamp = shanghai("2025-01-03", "11:00")
    data["example-bars"].append(
        {"day": "2025-01-03", "subject": "IF", "symbol": "IF", "timestamp": stamp, "close": 3000.0}
    )
    data["future-bar-minute"].append(
        {
            "day": "2025-01-03",
            "subject": "IF",
            "symbol": A,
            "timestamp": stamp,
            "open": 100.0,
            "high": 3000.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 100.0,
        }
    )
    data["future-bar-minute"].append({**data["future-bar-minute"][-1], "subject": A})
    config_path = build(data, sources=sources, universe=None)
    config = yaml.safe_load(config_path.read_text())
    config["plugins"].insert(0, bundle_plugin)
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    config["universe"] = {"plugins": ["futures"], "filters": {}}
    config["accounts"][0]["initial_capital"] = 100_000
    config_path.write_text(yaml.safe_dump(config))
    tables = run(tmp_path, config_path).instances["strategy-1"].tables
    actions = tables["actions"].to_pylist()
    assert len(actions) == 1
    action = actions[0]
    order = next(
        row for row in tables["orders"].to_pylist() if row["order_id"] == action["order_id"]
    )
    assert order["symbol"] == "CFFEX.IF2503" and order["status"] == "CANCELLED"
    assert order["reason"] == action["reason"]
    assert action["action"] == "cancel"
    assert action["timestamp"] == "2025-01-03T11:00:00"
    assert action["reason"] == (
        "Insufficient margin: required 57000.00, available 41993.80, shortfall 15006.20"
    )
    assert (action["required_margin"], action["available_margin"]) == (57000.0, 41993.8)
    closing = next(row for row in tables["orders"].to_pylist() if row["offset"] == "CLOSE")
    assert closing["symbol"] == A and closing["status"] == "FILLED"
    assert closing["average_fill_price"] == 100.0
