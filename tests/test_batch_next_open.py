import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_batch_weights import (
    _decision_rows,
    env_builder,
    rows,
    run,
    shanghai,
    trading_days,
)
from weight_stub import WeightStub

from joseph_mini.batch import BatchError


class NextOpenStub(WeightStub):
    decision_timing = "next_open"


@pytest.fixture
def env(tmp_path, monkeypatch):
    return env_builder(tmp_path, monkeypatch)


@pytest.fixture
def next_open(monkeypatch):
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)


def data_at(*clocks):
    data = rows()
    data["example-bars"] = [row for row in data["example-bars"] if row["timestamp"] in clocks]
    return data


def test_same_weights_use_selected_timing(tmp_path, env, monkeypatch):
    import weight_stub

    data = rows()
    same = run(tmp_path, env(data), output="same")
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    later = run(tmp_path, env(data), output="next")
    assert same.manifest["instances"][0]["look_ahead_sensitive"] is True
    assert later.manifest["instances"][0]["look_ahead_sensitive"] is False
    assert _decision_rows(same, "2025-01-02#0")[3][0]["timestamp"].endswith("09:35:00")
    assert _decision_rows(later, "2025-01-02#0")[3][0]["timestamp"].endswith("15:00:00")


def test_cross_session_pending_fills_at_first_open(tmp_path, env, next_open):
    data = data_at(
        shanghai("2025-01-02", "15:00"),
        shanghai("2025-01-03", "09:35"),
        shanghai("2025-01-03", "15:00"),
    )
    result = run(tmp_path, env(data))
    _, allocations, orders, fills = _decision_rows(result, "2025-01-02#0")
    assert len(orders) == len(fills) == 1
    assert orders[0]["trading_date"].isoformat() == "2025-01-03"
    assert orders[0]["decision_id"] == "2025-01-02#0"
    assert orders[0]["submitted_at"] == orders[0]["filled_at"] == fills[0]["filled_at"]
    assert fills[0]["submitted_at"] == fills[0]["filled_at"]
    assert fills[0]["fill_price"] == 3000.0
    assert allocations[0]["requested_quantity"] == 2.0
    assert fills[0]["timestamp"].startswith("2025-01-03T09:35")


def test_window_end_reports_unsubmitted_intent(tmp_path, env, next_open):
    data = data_at(shanghai("2025-01-02", "15:00"), shanghai("2025-01-03", "15:00"))
    # The last decision raises the weight, so its top-up order has no next bar.
    result = run(tmp_path, env(data, weights_by_day={"2025-01-03": 0.9}))
    _, allocations, orders, fills = _decision_rows(result, "2025-01-03#0")
    assert not orders and not fills
    assert allocations[0]["admitted_quantity"] is None
    assert allocations[0]["reason"] == "not submitted: no next session in the window"


def test_open_change_does_not_change_submission_or_prior_ledger(tmp_path, env, next_open):
    data = data_at(
        shanghai("2025-01-02", "09:55"),
        shanghai("2025-01-03", "09:35"),
        shanghai("2025-01-03", "15:00"),
    )
    data["example-bars"].append(
        {
            "day": "2025-01-02",
            "subject": "IF",
            "symbol": "IF",
            "timestamp": shanghai("2025-01-02", "09:55"),
            "close": 3000.0,
        }
    )
    for symbol in ("CFFEX.IF2502", "CFFEX.IF2503"):
        for clock in ("09:55", "10:05"):
            data["contract-bars-5m"].append(
                {
                    "day": "2025-01-02",
                    "subject": "IF",
                    "symbol": symbol,
                    "timestamp": shanghai("2025-01-02", clock),
                    "open": 3000.0,
                    "high": 3200.0,
                    "low": 2800.0,
                    "close": 3000.0,
                    "volume": 100.0,
                }
            )
    altered = deepcopy(data)
    for row in altered["contract-bars-5m"]:
        if row["symbol"] == "CFFEX.IF2502" and row["timestamp"] == shanghai("2025-01-02", "10:05"):
            row["open"] = 3100.0
    left = run(tmp_path, env(data), output="base")
    right = run(tmp_path, env(altered), output="altered")
    order1 = _decision_rows(left, "2025-01-02#0")[2][0]
    order2 = _decision_rows(right, "2025-01-02#0")[2][0]
    for field in ("decision_id", "symbol", "side", "quantity", "submitted_at"):
        assert order1[field] == order2[field]
    for name in ("ledger",):
        a = left.instances["strategy-1"].tables[name].to_pylist()
        b = right.instances["strategy-1"].tables[name].to_pylist()
        assert [r for r in a if r["timestamp"] <= "2025-01-02T10:00"] == [
            r for r in b if r["timestamp"] <= "2025-01-02T10:00"
        ]
    assert (
        _decision_rows(left, "2025-01-02#0")[3][0]["fill_price"]
        != _decision_rows(right, "2025-01-02#0")[3][0]["fill_price"]
    )


def test_importing_the_package_registers_nothing():
    import subprocess
    import sys

    from joseph_mini.trading import fill_policy

    code = (
        "import joseph_mini.trading as t, joseph_mini.trading.fill_policy as f\n"
        "print(sorted(n for n in vars(f) if 'default' in n or 'register' in n))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "['default_fill_policy']"
    assert not hasattr(fill_policy, "_default")
    assert not hasattr(fill_policy, "set_default_fill_policy")
    assert fill_policy.default_fill_policy() is not fill_policy.default_fill_policy()


def with_ih(data):
    ih = "CFFEX.IH2502"
    for day in trading_days():
        data["contract-day"].append(
            {
                "day": day,
                "subject": "IH",
                "product": "IH",
                "symbol": ih,
                "listing_date": "2024-06-01",
                "timestamp": shanghai(day, "15:00"),
                "known_at": shanghai(day, "15:00"),
                "open_interest": 1500.0,
                "volume": 10.0,
                "multiplier": 300.0,
                "margin_rate": 0.1,
                "settle": 3000.0,
                "maturity_date": "2025-02-21",
            }
        )
    for day in ("2025-01-02", "2025-01-03"):
        for clock in ("09:35", "15:00"):
            stamp = shanghai(day, clock)
            data["example-bars"].append(
                {"day": day, "subject": "IH", "symbol": "IH", "timestamp": stamp, "close": 3000.0}
            )
            data["contract-bars-5m"].append(
                {
                    "day": day,
                    "subject": "IH",
                    "symbol": ih,
                    "timestamp": stamp,
                    "open": 3000.0,
                    "high": 3000.0,
                    "low": 3000.0,
                    "close": 3000.0,
                    "volume": 100.0,
                }
            )
    return data


def test_two_products_at_one_timestamp_fill_before_the_later_decision(tmp_path, env, next_open):
    data = with_ih(rows())
    result = run(
        tmp_path,
        env(data, initial={"IF": "CFFEX.IF2502", "IH": "CFFEX.IH2502"}, products=("IF", "IH")),
    )
    tables = result.instances["strategy-1"].tables
    sized = [r for r in tables["allocations"].to_pylist() if r["requested_quantity"] is not None]
    # Two products at each of the two timestamps of the two days, all sized and admitted.
    assert len(sized) == 8
    assert {(r["requested_quantity"], r["admitted_quantity"]) for r in sized} == {(2.0, 2.0)}
    fills = tables["fills"].to_pylist()
    decision_fills = [r for r in fills if r["order_id"].startswith("target-")]
    # Both morning orders fill at the afternoon bar's open; the afternoon decisions find the
    # positions already at target and order nothing.
    assert sorted(r["timestamp"][11:19] for r in decision_fills) == ["15:00:00", "15:00:00"]
    orders = [r for r in tables["orders"].to_pylist() if r["kind"] == "decision"]
    assert len(orders) == 2 and all(r["status"] == "FILLED" for r in orders)


def test_a_carried_order_fills_before_the_first_decision_of_the_day(tmp_path, env, next_open):
    data = data_at(
        shanghai("2025-01-02", "15:00"),
        shanghai("2025-01-03", "09:35"),
        shanghai("2025-01-03", "15:00"),
    )
    result = run(tmp_path, env(data))
    orders = [r for r in result.instances["strategy-1"].tables["orders"].to_pylist()]
    decision_orders = [r for r in orders if r["kind"] == "decision"]
    assert [(r["decision_id"], r["filled_at"][11:19]) for r in decision_orders] == [
        ("2025-01-02#0", "09:35:00")
    ]
    # The 10:00 decision on IH finds its position already at target and orders nothing.
    assert len(orders) == 2


def test_a_carried_order_needs_todays_contract_row(tmp_path, env, next_open):
    data = data_at(
        shanghai("2025-01-02", "15:00"),
        shanghai("2025-01-03", "09:35"),
        shanghai("2025-01-03", "15:00"),
    )
    data["contract-day"] = [
        row
        for row in data["contract-day"]
        if not (row["day"] == "2025-01-03" and row["symbol"] == "CFFEX.IF2502")
    ]
    with pytest.raises(BatchError, match="missing contract-day row for CFFEX.IF2502 on 2025-01-03"):
        run(tmp_path, env(data))


def test_a_carried_opening_is_admitted_again_at_the_fill_price(tmp_path, env, next_open):
    data = data_at(
        shanghai("2025-01-02", "15:00"),
        shanghai("2025-01-03", "09:35"),
        shanghai("2025-01-03", "15:00"),
    )
    for row in data["contract-day"]:
        if row["day"] == "2025-01-03" and row["symbol"] == "CFFEX.IF2502":
            row["margin_rate"] = 0.95
    # The market gaps fivefold overnight: the fill price needs more margin than the share.
    for row in data["contract-bars-5m"]:
        if (
            row["day"] == "2025-01-03"
            and row["symbol"] == "CFFEX.IF2502"
            and row["timestamp"].endswith("01:35:00+00:00")
        ):
            row.update(open=15000.0, high=15000.0, low=15000.0, close=15000.0)
    result = run(tmp_path, env(data))
    orders = [r for r in result.instances["strategy-1"].tables["orders"].to_pylist()]
    carried = [r for r in orders if r["decision_id"] == "2025-01-02#0"]
    assert len(carried) == 1 and carried[0]["status"] == "REJECTED"
    assert not [
        r
        for r in result.instances["strategy-1"].tables["fills"].to_pylist()
        if r["order_id"] == carried[0]["order_id"]
    ]


class WrongQuantityStub(NextOpenStub):
    def build_targets(self, as_of, weights, context):
        targets = super().build_targets(as_of, weights, context)
        for target in targets:
            if getattr(target, "quantity", None) is not None:
                target.quantity += 1.0
        return targets


def test_a_builder_cannot_set_its_own_quantity(tmp_path, env, next_open, monkeypatch):
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", WrongQuantityStub)
    with pytest.raises(BatchError, match="quantity must come from the injected allocation"):
        run(tmp_path, env(rows()))


class SwappingStub(NextOpenStub):
    def build_targets(self, as_of, weights, context):
        targets = super().build_targets(as_of, weights, context)
        for target in targets:
            if getattr(target, "contract", None):
                target.contract = "CFFEX.IF2503"
        return targets


class SuppressingStub(NextOpenStub):
    def build_targets(self, as_of, weights, context):
        return [
            type("Target", (), {"contract": None, "quantity": None, "reason": None})()
            for _ in weights
        ]


def test_a_builder_cannot_choose_its_own_contract(tmp_path, env, next_open, monkeypatch):
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", SwappingStub)
    with pytest.raises(BatchError, match="contract must be the one the host resolved"):
        run(tmp_path, env(rows()))


def test_a_builder_cannot_suppress_a_resolvable_target(tmp_path, env, next_open, monkeypatch):
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", SuppressingStub)
    # A suppressed target carries no contract, which the host reads as a swapped contract.
    with pytest.raises(BatchError, match="contract must be the one the host resolved"):
        run(tmp_path, env(rows()))


def sparse(data, symbol, day, keep):
    """Drop a contract's bars of one day except the given Shanghai clocks."""
    kept = {shanghai(day, clock) for clock in keep}
    data["contract-bars-5m"] = [
        row
        for row in data["contract-bars-5m"]
        if not (row["day"] == day and row["symbol"] == symbol) or row["timestamp"] in kept
    ]


def test_a_fill_whose_bar_is_later_waits_for_the_earlier_decision(tmp_path, env, next_open):
    # IF has no bar between 09:35 and 10:30, so its morning order fills at 10:30; IH's
    # 10:00 decision is planned before that fill lands.
    data = with_ih(rows())
    sparse(data, "CFFEX.IF2502", "2025-01-02", {"09:35", "10:30", "15:00"})
    stamp = shanghai("2025-01-02", "10:00")
    for subject in ("IF", "IH"):
        data["example-bars"].append(
            {
                "day": "2025-01-02",
                "subject": subject,
                "symbol": subject,
                "timestamp": stamp,
                "close": 3000.0,
            }
        )
    for symbol in ("CFFEX.IF2503", "CFFEX.IH2502"):
        data["contract-bars-5m"].append(
            {
                "day": "2025-01-02",
                "subject": symbol[6:8],
                "symbol": symbol,
                "timestamp": stamp,
                "open": 3000.0,
                "high": 3000.0,
                "low": 3000.0,
                "close": 3000.0,
                "volume": 100.0,
            }
        )
    data["contract-bars-5m"].append(
        {
            "day": "2025-01-02",
            "subject": "IF",
            "symbol": "CFFEX.IF2502",
            "timestamp": shanghai("2025-01-02", "10:30"),
            "open": 3000.0,
            "high": 3000.0,
            "low": 3000.0,
            "close": 3000.0,
            "volume": 100.0,
        }
    )
    result = run(
        tmp_path,
        env(data, initial={"IF": "CFFEX.IF2502", "IH": "CFFEX.IH2502"}, products=("IF", "IH")),
    )
    tables = result.instances["strategy-1"].tables
    orders = [r for r in tables["orders"].to_pylist() if r["kind"] == "decision"]
    # IH's morning order fills at 10:00 and is recorded first; IF's waits for its 10:30 bar.
    assert [r["order_id"] for r in orders] == ["target-2025-01-02-1-0", "target-2025-01-02-0-0"]
    assert [r["filled_at"][11:19] for r in orders] == ["10:00:00", "10:30:00"]
    # The 10:00 decision on IH finds its position already at target and orders nothing;
    # the one on IF has no IF bar to price and stays visible as a gap.
    assert len(orders) == 2
    gap = [r for r in tables["allocations"].to_pylist() if r["decision_id"] == "2025-01-02#2"]
    assert [(r["requested_quantity"], r["reason"]) for r in gap] == [
        (None, "no contract bar for CFFEX.IF2502 at the decision time")
    ]


def test_a_carried_order_with_a_late_first_bar_fills_after_the_earlier_decision(
    tmp_path, env, next_open
):
    data = with_ih(
        data_at(
            shanghai("2025-01-02", "15:00"),
            shanghai("2025-01-03", "09:35"),
            shanghai("2025-01-03", "15:00"),
        )
    )
    # On the second day IF's first bar is at 10:00; both products decide at 09:35, and
    # IF's own decision is skipped while its carried order waits.
    sparse(data, "CFFEX.IF2502", "2025-01-03", {"10:00", "15:00"})
    data["contract-bars-5m"].append(
        {
            "day": "2025-01-03",
            "subject": "IF",
            "symbol": "CFFEX.IF2502",
            "timestamp": shanghai("2025-01-03", "10:00"),
            "open": 3000.0,
            "high": 3000.0,
            "low": 3000.0,
            "close": 3000.0,
            "volume": 100.0,
        }
    )
    result = run(
        tmp_path,
        env(data, initial={"IF": "CFFEX.IF2502", "IH": "CFFEX.IH2502"}, products=("IF", "IH")),
    )
    orders = [
        r
        for r in result.instances["strategy-1"].tables["orders"].to_pylist()
        if r["kind"] == "decision"
    ]
    carried = next(
        r
        for r in orders
        if r["symbol"] == "CFFEX.IF2502" and r["order_id"].startswith("target-2025-01-02")
    )
    assert carried["filled_at"][11:19] == "10:00:00"
    allocations = result.instances["strategy-1"].tables["allocations"].to_pylist()
    # IF's own 09:35 decision has no IF bar to price and stays visible as a gap.
    if_gap = next(r for r in allocations if r["decision_id"] == "2025-01-03#0")
    assert if_gap["requested_quantity"] is None
    assert "no contract bar" in if_gap["reason"]
    ih = next(r for r in allocations if r["decision_id"] == "2025-01-03#1")
    assert ih["admitted_quantity"] == 2.0


class PoisonedAllocationStub(NextOpenStub):
    def build_targets(self, as_of, weights, context):
        for product, weight in weights:
            contract = context.main(product, as_of)
            if contract:
                context.allocation.target(
                    product, contract, weight, 1.0, context.multiplier(contract, as_of)
                )
        return super().build_targets(as_of, weights, context)


def test_builder_cannot_poison_allocation_cache(tmp_path, env, monkeypatch):
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", PoisonedAllocationStub)
    with pytest.raises(BatchError, match="quantity must come from the injected allocation"):
        run(tmp_path, env(rows()))


def engine_bar(day, clock, symbol, price=100.0):
    from datetime import datetime

    from joseph_mini.trading.models import Bar

    stamp = datetime.fromisoformat(f"2025-01-{day:02}T{clock}:00")
    return Bar(
        timestamp=stamp,
        open_time=stamp,
        trading_date=stamp.date(),
        symbol=symbol,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=1000,
    )


def make_engine(capital=100):
    from joseph_mini.trading.day_engine import TradingDayEngine
    from joseph_mini.trading.economics import ProductCommissionConfig
    from joseph_mini.trading.simulator import NextBarOpenFillSimulator

    return TradingDayEngine(
        initial_capital=capital,
        multiplier=1,
        margin_rate=1,
        commission_config=ProductCommissionConfig(rate=0),
        fill_policy=NextBarOpenFillSimulator(),
    )


def engine_day(
    engine,
    day,
    opportunities,
    fill_bars,
    open_bars=None,
    finalize=False,
    symbols=("CFFEX.IF2502", "CFFEX.IH2502"),
):
    from datetime import date, datetime

    return engine.replay_target_day(
        trading_date=date(2025, 1, day),
        opportunities=opportunities,
        settlement_price=dict.fromkeys(symbols, 100),
        margin_rates=dict.fromkeys(symbols, 1),
        settlement_timestamp=datetime(2025, 1, day, 15),
        fill_bars=fill_bars,
        open_bars=open_bars,
        next_open=True,
        finalize=finalize,
    )


def test_deferred_hold_limits_other_product_without_affecting_settlement():
    a, b = "CFFEX.IF2502", "CFFEX.IH2502"
    engine = make_engine()
    first = engine_bar(2, "10:00", a)
    later = engine_bar(2, "11:00", b)
    result = engine_day(
        engine, 2, [(a, 0.75, {a}, {a: first}), (b, 1, {b}, {b: later})], [{a: None}, {b: None}]
    )
    assert result.allocations[1].admitted_quantity == pytest.approx(0.25)
    assert result.capital == 100 and result.settlement_pnl == 0 and result.account_margin == 0
    assert not result.orders and not result.fills


def test_rejected_intent_releases_hold_for_later_admission():
    a, b = "CFFEX.IF2502", "CFFEX.IH2502"
    engine = make_engine()
    first = engine_bar(2, "10:00", a)
    engine_day(engine, 2, [(a, 0.75, {a}, {a: first})], [{a: None}])
    opening = engine_bar(3, "09:35", a, 200)
    later = engine_bar(3, "10:00", b)
    result = engine_day(engine, 3, [(b, 1, {b}, {b: later})], [{b: None}], {a: opening})
    assert result.orders[0].status == "REJECTED"
    assert "Insufficient margin" in result.orders[0].reason
    assert result.allocations[0].admitted_quantity == 1
    assert engine.pending_symbols() == (b,)


def test_intent_waits_through_session_without_contract_bar():
    a = "CFFEX.IF2502"
    engine = make_engine()
    first = engine_bar(2, "10:00", a)
    engine_day(engine, 2, [(a, 0.75, {a}, {a: first})], [{a: None}])
    middle = engine_day(engine, 3, [], [], {})
    assert not middle.orders and not middle.fills and engine.pending_symbols() == (a,)
    opening = engine_bar(4, "09:35", a)
    result = engine_day(engine, 4, [], [], {a: opening})
    assert result.orders[0].status == "FILLED" and result.fills[0].timestamp == opening.timestamp
    assert not engine.pending_symbols()


def test_skipped_intraday_order_is_not_enqueued():
    from datetime import datetime

    from joseph_mini.trading.day_engine import replay_day
    from joseph_mini.trading.economics import ProductCommissionConfig
    from joseph_mini.trading.simulator import NextBarOpenFillSimulator

    a = "CFFEX.IF2502"
    first, later = engine_bar(2, "10:00", a), engine_bar(2, "11:00", a)
    pending = []
    result = replay_day(
        trading_date=first.trading_date,
        events=[],
        initial_capital=100,
        multiplier=1,
        margin_rate=1,
        commission_config=ProductCommissionConfig(rate=0),
        settlement_price={a: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={a: 1},
        should_submit=lambda *_: False,
        _target=([(a, 1, {a}, {a: first})], set()),
        _next_open=True,
        _fill_bars=[{a: later}],
        _pending=pending,
        _fill_policy=NextBarOpenFillSimulator(),
    )
    assert not result.orders and not result.fills and not pending


def test_rejected_intraday_order_is_not_enqueued(monkeypatch):
    from datetime import datetime

    from joseph_mini.trading.day_engine import replay_day
    from joseph_mini.trading.economics import ProductCommissionConfig
    from joseph_mini.trading.hard_risk import MarginCheckResult, SimpleMarginChecker
    from joseph_mini.trading.simulator import NextBarOpenFillSimulator

    monkeypatch.setattr(
        SimpleMarginChecker,
        "check_margin",
        lambda *args: MarginCheckResult(False, 1, 0, "rejected"),
    )
    a = "CFFEX.IF2502"
    first, later = engine_bar(2, "10:00", a), engine_bar(2, "11:00", a)
    pending = []
    result = replay_day(
        trading_date=first.trading_date,
        events=[],
        initial_capital=100,
        multiplier=1,
        margin_rate=1,
        commission_config=ProductCommissionConfig(rate=0),
        settlement_price={a: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={a: 1},
        _target=([(a, 1, {a}, {a: first})], set()),
        _next_open=True,
        _fill_bars=[{a: later}],
        _pending=pending,
        _fill_policy=NextBarOpenFillSimulator(),
    )
    assert len(result.orders) == 1 and result.orders[0].status == "REJECTED"
    assert not result.fills and not pending


def test_two_deferred_intents_are_submitted_in_decision_order(tmp_path, env, next_open):
    data = with_ih(
        data_at(
            shanghai("2025-01-02", "15:00"),
            shanghai("2025-01-03", "09:35"),
            shanghai("2025-01-03", "15:00"),
        )
    )
    # Without IH's morning bars both products first decide at the last bar of 2025-01-02.
    morning = shanghai("2025-01-02", "09:35")
    for name in ("example-bars", "contract-bars-5m"):
        data[name] = [row for row in data[name] if row["timestamp"] != morning]
    result = run(
        tmp_path,
        env(data, initial={"IF": "CFFEX.IF2502", "IH": "CFFEX.IH2502"}, products=("IF", "IH")),
    )
    tables = result.instances["strategy-1"].tables
    assert not [
        r for r in tables["orders"].to_pylist() if r["trading_date"].isoformat() == "2025-01-02"
    ]
    opened = [
        r
        for r in tables["orders"].to_pylist()
        if r["trading_date"].isoformat() == "2025-01-03" and r["kind"] == "decision"
    ]
    assert [r["order_id"] for r in opened] == [
        "target-2025-01-02-0-0",
        "target-2025-01-02-1-0",
    ]
    assert {(r["submitted_at"], r["filled_at"], r["status"]) for r in opened} == {
        ("2025-01-03T09:35:00", "2025-01-03T09:35:00", "FILLED")
    }


def test_a_roll_target_submits_both_legs_at_the_decision_bar(tmp_path, env, next_open):
    from test_batch_weights import _after_cut_rows

    # IF2503 becomes the main contract on 2025-01-03: the morning target rolls the position.
    result = run(tmp_path, env(_after_cut_rows()))
    orders = [
        r
        for r in result.instances["strategy-1"].tables["orders"].to_pylist()
        if r["decision_id"] == "2025-01-03#0"
    ]
    assert [(r["order_id"], r["symbol"], r["side"], r["offset"]) for r in orders] == [
        ("target-2025-01-03-0-0", "CFFEX.IF2502", "SELL", "CLOSE"),
        ("target-2025-01-03-0-1", "CFFEX.IF2503", "BUY", "OPEN"),
    ]
    assert {(r["submitted_at"], r["filled_at"], r["status"]) for r in orders} == {
        ("2025-01-03T09:35:00", "2025-01-03T15:00:00", "FILLED")
    }


def test_a_deferred_roll_closes_then_opens_at_the_next_session_open():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock):
        return {name: engine_bar(day, clock, name) for name in (old, new)}

    engine = make_engine(capital=1000)
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00"))], [bars(1, "11:00")])
    held = engine_day(engine, 2, [(new, 1, {old, new}, bars(2, "15:00"))], [{old: None, new: None}])
    assert not held.orders and not held.fills
    assert engine.pending_symbols() == (old, new)
    result = engine_day(engine, 3, [], [], bars(3, "09:35"))
    assert [(o.symbol, o.side, o.offset, o.status) for o in result.orders] == [
        (old, "SELL", "CLOSE", "FILLED"),
        (new, "BUY", "OPEN", "FILLED"),
    ]
    assert all(order.filled_at == result.fills[0].timestamp for order in result.orders)
    assert [(p.symbol, p.direction, p.quantity) for p in result.positions] == [(new, "LONG", 1)]
    assert not engine.pending_symbols()


def test_a_roll_waits_whole_when_one_leg_has_no_later_bar():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock):
        return {name: engine_bar(day, clock, name) for name in (old, new)}

    engine = make_engine(capital=1000)
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00"))], [bars(1, "11:00")])
    # The old contract has no later bar while the new one has: the roll is not split
    # across the session boundary, which would hold both contracts overnight.
    held = engine_day(
        engine,
        2,
        [(new, 1, {old, new}, bars(2, "14:55"))],
        [{old: None, new: engine_bar(2, "15:00", new)}],
    )
    assert not held.orders and not held.fills
    assert engine.pending_symbols() == (old, new)
    result = engine_day(engine, 3, [], [], bars(3, "09:35"))
    assert [(o.symbol, o.side, o.offset, o.status) for o in result.orders] == [
        (old, "SELL", "CLOSE", "FILLED"),
        (new, "BUY", "OPEN", "FILLED"),
    ]
    assert [(p.symbol, p.direction, p.quantity) for p in result.positions] == [(new, "LONG", 1)]


def test_a_deferred_roll_leaves_together_in_a_later_session():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock):
        return {name: engine_bar(day, clock, name) for name in (old, new)}

    engine = make_engine(capital=1000)
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00"))], [bars(1, "11:00")])
    engine_day(engine, 2, [(new, 1, {old, new}, bars(2, "15:00"))], [{old: None, new: None}])
    # Only the new contract trades: the opening leg does not leave ahead of the closing leg.
    alone = engine_day(engine, 3, [], [], {new: engine_bar(3, "09:35", new)})
    assert not alone.orders and engine.pending_symbols() == (old, new)
    # Both trade but the new contract opens first: the closing leg leaves at its own bar and
    # the opening leg, which would then fill before it, waits for a later session.
    skewed = engine_day(
        engine, 4, [], [], {new: engine_bar(4, "09:30", new), old: engine_bar(4, "09:35", old)}
    )
    assert [(o.symbol, o.side, o.offset, o.status) for o in skewed.orders] == [
        (old, "SELL", "CLOSE", "FILLED")
    ]
    assert engine.pending_symbols() == (new,)
    result = engine_day(engine, 5, [], [], {new: engine_bar(5, "09:35", new)})
    assert [(o.symbol, o.side, o.offset, o.status) for o in result.orders] == [
        (new, "BUY", "OPEN", "FILLED")
    ]
    assert not engine.pending_symbols()


def test_window_end_reports_each_unsubmitted_leg():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    engine = make_engine(capital=1000)
    engine_day(
        engine,
        1,
        [(old, 1, {old}, {old: engine_bar(1, "10:00", old)})],
        [{old: engine_bar(1, "11:00", old)}],
    )
    last_old, last_new = engine_bar(2, "15:00", old), engine_bar(2, "15:00", new)
    result = engine_day(
        engine,
        2,
        [(new, 1, {old, new}, {old: last_old, new: last_new})],
        [{old: None, new: None}],
        finalize=True,
    )
    assert not [order for order in result.orders if order.order_id.startswith("target-")]
    assert [
        (a.symbol, a.admitted_quantity, a.reason) for a in result.allocations if a.decision_day
    ] == [
        (old, None, "not submitted: no next session in the window"),
        (new, None, "not submitted: no next session in the window"),
    ]
    assert not engine.pending_symbols()


def test_a_later_opportunity_cannot_manage_a_contract_with_a_leg_waiting():
    old, new, other = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"

    def bars(day, clock, names):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00", (old,)))], [bars(1, "11:00", (old,))])
    # The roll to the new contract waits as a whole; a later decision on the same product
    # names a third contract and still manages the position the closing leg is waiting for.
    held = engine_day(
        engine,
        2,
        [
            (new, 1, {old, new}, bars(2, "14:55", (old, new))),
            (other, 1, {other, old}, bars(2, "15:00", (other, old))),
        ],
        [{old: None, new: engine_bar(2, "15:00", new)}, {other: None, old: None}],
        symbols=(old, new, other),
    )
    assert [(a.symbol, a.admitted_quantity, a.reason) for a in held.allocations] == [
        (new, 1, None),
        (other, None, "order pending"),
    ]
    assert engine.pending_symbols() == (old, new)


def test_a_closing_leg_does_not_wait_for_the_opening_legs_bar():
    from datetime import datetime

    old, new, third = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"

    def bars(day, clock, names):
        return {name: engine_bar(day, clock, name) for name in names}

    def third_day(open_bars):
        engine = make_engine(capital=1000)
        engine_day(
            engine, 1, [(old, 1, {old}, bars(1, "10:00", (old,)))], [bars(1, "11:00", (old,))]
        )
        engine_day(
            engine,
            2,
            [(new, 1, {old, new}, bars(2, "15:00", (old, new)))],
            [{old: None, new: None}],
        )
        # Another product decides at 09:35 and 10:05; the opening leg's contract opens at 10:05.
        result = engine_day(
            engine,
            3,
            [
                (third, 1, {third}, bars(3, "09:35", (third,))),
                (third, 1, {third}, bars(3, "10:05", (third,))),
            ],
            [bars(3, "09:40", (third,)), bars(3, "10:10", (third,))],
            open_bars,
            symbols=(old, new, third),
        )
        return engine, result

    engine, with_bar = third_day(
        {old: engine_bar(3, "09:35", old), new: engine_bar(3, "10:05", new)}
    )
    _, without = third_day({old: engine_bar(3, "09:35", old)})
    # Removing a bar that only arrives at 10:05 changes nothing about the 09:35 closing leg.
    closing = [
        [
            (o.order_id, o.status, o.submitted_at, o.filled_at)
            for o in result.orders
            if o.symbol == old
        ]
        for result in (with_bar, without)
    ]
    assert closing[0] == closing[1]
    assert closing[0] == [
        (
            "target-2025-01-02-0-0",
            "FILLED",
            datetime(2025, 1, 3, 9, 35),
            datetime(2025, 1, 3, 9, 35),
        )
    ]
    assert [(o.status, o.submitted_at) for o in with_bar.orders if o.symbol == new] == [
        ("FILLED", datetime(2025, 1, 3, 10, 5))
    ]
    assert not [o for o in without.orders if o.symbol == new]
    assert engine.pending_symbols() == ()


def test_an_opening_leg_that_misses_its_bar_waits_for_a_later_session():
    old, new, third = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"
    symbols = (old, new, third)

    def bars(day, clock, names):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00", (old,)))], [bars(1, "11:00", (old,))])
    engine_day(
        engine, 2, [(new, 1, {old, new}, bars(2, "15:00", (old, new)))], [{old: None, new: None}]
    )
    # The opening leg's contract opens at 09:30, the closing leg's at 09:35, and a decision
    # falls at 09:30: a fill given later would be one that decision never saw.
    skewed = engine_day(
        engine,
        3,
        [(third, 1, {third}, bars(3, "09:30", (third,)))],
        [bars(3, "09:40", (third,))],
        {old: engine_bar(3, "09:35", old), new: engine_bar(3, "09:30", new)},
        symbols=symbols,
    )
    assert sorted(
        (o.symbol, o.status, o.submitted_at.hour, o.submitted_at.minute) for o in skewed.orders
    ) == sorted([(third, "FILLED", 9, 30), (old, "FILLED", 9, 35)])
    assert engine.pending_symbols() == (new,)
    result = engine_day(engine, 4, [], [], {new: engine_bar(4, "09:35", new)}, symbols=symbols)
    assert [(o.symbol, o.status) for o in result.orders] == [(new, "FILLED")]
    assert not engine.pending_symbols()


def make_volume_limited_engine(capital=1000):
    from joseph_mini.trading.day_engine import TradingDayEngine
    from joseph_mini.trading.economics import ProductCommissionConfig
    from joseph_mini.trading.simulator import NextBarOpenFillSimulator

    return TradingDayEngine(
        initial_capital=capital,
        multiplier=1,
        margin_rate=1,
        commission_config=ProductCommissionConfig(rate=0),
        fill_policy=NextBarOpenFillSimulator(volume_limit_ratio=0.1),
    )


def test_an_unfilled_deferred_close_drops_the_opening_leg():
    from datetime import date

    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock):
        return {name: engine_bar(day, clock, name) for name in (old, new)}

    engine = make_volume_limited_engine()
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00"))], [bars(1, "11:00")])
    engine_day(engine, 2, [(new, 1, {old, new}, bars(2, "15:00"))], [{old: None, new: None}])
    # The old contract's first bar has no volume: its closing leg is cancelled at the open.
    quiet = engine_bar(3, "09:35", old).model_copy(update={"volume": 0})
    result = engine_day(engine, 3, [], [], {old: quiet, new: engine_bar(3, "09:35", new)})
    assert [(o.symbol, o.side, o.status, o.reason) for o in result.orders] == [
        (old, "SELL", "CANCELLED", "unfilled at day end")
    ]
    assert [
        (a.symbol, a.admitted_quantity, a.reason, a.decision_day) for a in result.allocations
    ] == [(new, None, "not submitted: a closing leg was not filled", date(2025, 1, 2))]
    assert [(p.symbol, p.direction, p.quantity) for p in result.positions] == [(old, "LONG", 1)]
    assert not engine.pending_symbols()


def test_an_unfilled_intraday_close_cancels_the_opening_leg():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock):
        return {name: engine_bar(day, clock, name) for name in (old, new)}

    engine = make_volume_limited_engine()
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00"))], [bars(1, "11:00")])
    quiet = engine_bar(2, "15:00", old).model_copy(update={"volume": 0})
    result = engine_day(
        engine,
        2,
        [(new, 1, {old, new}, bars(2, "14:55"))],
        [{old: quiet, new: engine_bar(2, "15:00", new)}],
    )
    assert sorted((o.symbol, o.status, o.reason) for o in result.orders) == sorted(
        [
            (old, "CANCELLED", "unfilled at day end"),
            (new, "CANCELLED", "a closing leg was not filled"),
        ]
    )
    assert [(p.symbol, p.direction) for p in result.positions] == [(old, "LONG")]
    assert not engine.pending_symbols()


def test_a_skipped_closing_leg_keeps_the_opening_leg_from_leaving():
    from datetime import date, datetime

    from joseph_mini.trading.day_engine import replay_day
    from joseph_mini.trading.economics import ProductCommissionConfig
    from joseph_mini.trading.models import Fill
    from joseph_mini.trading.position import PositionManager
    from joseph_mini.trading.simulator import NextBarOpenFillSimulator

    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    held = PositionManager()
    held.update(
        Fill(
            timestamp=datetime(2025, 1, 1, 11),
            symbol=old,
            side="BUY",
            offset="OPEN",
            fill_id="f",
            order_id="o",
            fill_price=100,
            fill_quantity=1,
            trading_date=date(2025, 1, 1),
        ),
        multiplier=1,
    )
    decision = {name: engine_bar(2, "14:55", name) for name in (old, new)}
    later = {name: engine_bar(2, "15:00", name) for name in (old, new)}
    result = replay_day(
        trading_date=decision[old].trading_date,
        events=[],
        initial_capital=1000,
        multiplier=1,
        margin_rate=1,
        commission_config=ProductCommissionConfig(rate=0),
        settlement_price={old: 100, new: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={old: 1, new: 1},
        should_submit=lambda order, *_: order.offset == "OPEN",
        _target=([(new, 1, {old, new}, decision)], set()),
        _next_open=True,
        _fill_bars=[later],
        _positions=held,
        _fill_policy=NextBarOpenFillSimulator(),
    )
    assert not result.orders and not result.fills
    assert [(a.symbol, a.admitted_quantity, a.reason) for a in result.allocations] == [
        (new, 1, None),
        (new, None, "not submitted: a closing leg was not placed"),
    ]
    assert [(p.symbol, p.direction) for p in result.positions] == [(old, "LONG")]


def test_an_opening_leg_whose_bar_precedes_its_closing_leg_is_cancelled():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock):
        return {name: engine_bar(day, clock, name) for name in (old, new)}

    engine = make_engine(capital=1000)
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00"))], [bars(1, "11:00")])
    # The new contract has a bar at 14:59 and the old one only at 15:00: the opening leg's
    # bar arrives while the closing leg still waits, so it is cancelled, not filled late.
    result = engine_day(
        engine,
        2,
        [(new, 1, {old, new}, bars(2, "14:55"))],
        [{old: engine_bar(2, "15:00", old), new: engine_bar(2, "14:59", new)}],
    )
    assert sorted((o.symbol, o.side, o.status) for o in result.orders) == sorted(
        [(old, "SELL", "FILLED"), (new, "BUY", "CANCELLED")]
    )
    assert [o.reason for o in result.orders if o.symbol == new] == [
        "a closing leg had not filled at its bar"
    ]
    assert not result.positions
    assert not engine.pending_symbols()


def test_submission_does_not_read_the_order_of_later_bars():
    from datetime import datetime

    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock):
        return {name: engine_bar(day, clock, name) for name in (old, new)}

    def roll_day(opening_bar):
        engine = make_engine(capital=1000)
        engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00"))], [bars(1, "11:00")])
        # The 09:35 decision rolls; the closing leg's fill bar is 10:05 in both runs.
        return engine_day(
            engine,
            2,
            [(new, 1, {old, new}, bars(2, "09:35"))],
            [{old: engine_bar(2, "10:05", old), new: opening_bar}],
        )

    late = roll_day(engine_bar(2, "10:10", new))
    early = roll_day(engine_bar(2, "10:00", new))
    # Moving the opening leg's bar from 10:10 to 10:00 changes nothing about what leaves at 09:35.
    for result in (late, early):
        assert sorted((o.order_id, o.submitted_at) for o in result.orders) == [
            ("target-2025-01-02-0-0", datetime(2025, 1, 2, 9, 35)),
            ("target-2025-01-02-0-1", datetime(2025, 1, 2, 9, 35)),
        ]
    assert sorted((o.symbol, o.status) for o in late.orders) == sorted(
        [(old, "FILLED"), (new, "FILLED")]
    )
    # The opening leg is cancelled when its 10:00 bar passes, before the closing leg fills.
    assert [(o.symbol, o.status) for o in early.orders] == [(new, "CANCELLED"), (old, "FILLED")]


def test_a_passed_opening_leg_is_cancelled_before_a_later_admission():
    old, new, third = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"
    symbols = (old, new, third)

    def bars(day, clock, names, price=100.0):
        return {name: engine_bar(day, clock, name, price) for name in names}

    engine = make_engine(capital=450)
    # The old contract is opened in the morning; a third contract's target waits in the
    # afternoon for a contract bar, so it is deferred.
    engine_day(
        engine,
        1,
        [
            (old, 1, {old}, bars(1, "10:00", (old,))),
            (third, 1, {third}, bars(1, "14:55", (third,))),
        ],
        [{old: engine_bar(1, "11:00", old)}, {third: None}],
        symbols=symbols,
    )
    assert engine.pending_symbols() == (third,)
    # The next session submits a roll at 09:55: the opening leg's bar is 10:00, the closing
    # leg's 10:05, and the third contract's first bar opens at 10:03.
    result = engine_day(
        engine,
        2,
        [(new, 1, {old, new}, bars(2, "09:55", (old, new)))],
        [{old: engine_bar(2, "10:05", old), new: engine_bar(2, "10:00", new)}],
        bars(2, "10:03", (third,), 300.0),
        symbols=symbols,
    )
    # The opening leg is cancelled at its bar, so the 10:03 admission reserves nothing for it.
    assert [(o.order_id, o.status) for o in result.orders] == [
        ("target-2025-01-02-0-1", "CANCELLED"),
        ("target-2025-01-01-1-0", "FILLED"),
        ("target-2025-01-02-0-0", "FILLED"),
    ]
    assert not engine.pending_symbols()
