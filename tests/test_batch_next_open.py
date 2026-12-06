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
        next_open=True,
        finalize=finalize,
    )


def test_skipped_intraday_order_is_not_enqueued():
    from datetime import datetime

    from joseph_mini.trading.day_engine import replay_day
    from joseph_mini.trading.economics import ProductCommissionConfig
    from joseph_mini.trading.simulator import NextBarOpenFillSimulator

    a = "CFFEX.IF2502"
    first, later = engine_bar(2, "10:00", a), engine_bar(2, "11:00", a)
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
        _fill_policy=NextBarOpenFillSimulator(),
    )
    assert not result.orders and not result.fills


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
        _fill_policy=NextBarOpenFillSimulator(),
    )
    assert len(result.orders) == 1 and result.orders[0].status == "REJECTED"
    assert not result.fills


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


def test_a_later_opportunity_cannot_manage_a_contract_with_a_leg_waiting():
    old, new, other = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"

    def bars(day, clock, names):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    engine_day(engine, 1, [(old, 1, {old}, bars(1, "10:00", (old,)))], [bars(1, "11:00", (old,))])
    # The roll waits; a later decision on the same product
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
            (old, "CANCELLED", "unfilled at session end"),
            (new, "CANCELLED", "a closing leg was not filled"),
        ]
    )
    assert [(p.symbol, p.direction) for p in result.positions] == [(old, "LONG")]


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
    engine_day(
        engine,
        1,
        [(old, 1, {old}, bars(1, "10:00", (old,)))],
        [{old: engine_bar(1, "11:00", old)}],
        symbols=symbols,
    )
    result = engine_day(
        engine,
        2,
        [
            (new, 1, {old, new}, bars(2, "09:55", (old, new))),
            (third, 1, {third}, bars(2, "10:03", (third,), 300.0)),
        ],
        [
            {old: engine_bar(2, "10:05", old), new: engine_bar(2, "10:00", new)},
            {third: engine_bar(2, "10:04", third, 300.0)},
        ],
        symbols=symbols,
    )
    assert [(o.order_id, o.status) for o in result.orders] == [
        ("target-2025-01-02-0-1", "CANCELLED"),
        ("target-2025-01-02-1-0", "FILLED"),
        ("target-2025-01-02-0-0", "FILLED"),
    ]


def test_unfilled_order_cancelled_at_session_end():
    symbol = "CFFEX.IF2502"
    decision = engine_bar(2, "15:00", symbol)
    result = engine_day(
        make_engine(), 2, [(symbol, 1, {symbol}, {symbol: decision})], [{symbol: None}]
    )
    assert [(o.status, o.reason) for o in result.orders] == [
        ("CANCELLED", "unfilled at session end")
    ]
    assert not result.fills


def test_last_bar_roll_cancels_both_legs():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    engine = make_engine(capital=1000)
    engine_day(
        engine,
        1,
        [(old, 1, {old}, {old: engine_bar(1, "10:00", old)})],
        [{old: engine_bar(1, "11:00", old)}],
    )
    result = engine_day(
        engine,
        2,
        [(new, 1, {old, new}, {s: engine_bar(2, "15:00", s) for s in (old, new)})],
        [{old: None, new: None}],
    )
    assert [(o.symbol, o.status, o.reason) for o in result.orders] == [
        (old, "CANCELLED", "unfilled at session end"),
        (new, "CANCELLED", "a closing leg was not filled"),
    ]
    assert [(p.symbol, p.quantity) for p in result.positions] == [(old, 1)]


def test_submission_is_identical_with_or_without_later_bar():
    symbol = "CFFEX.IF2502"
    decision = engine_bar(2, "10:00", symbol)

    def replay(later):
        return engine_day(
            make_engine(), 2, [(symbol, 1, {symbol}, {symbol: decision})], [{symbol: later}]
        )

    a = replay(engine_bar(2, "11:00", symbol)).orders[0]
    b = replay(None).orders[0]
    assert (a.order_id, a.symbol, a.side, a.offset, a.quantity, a.submitted_at) == (
        b.order_id,
        b.symbol,
        b.side,
        b.offset,
        b.quantity,
        b.submitted_at,
    )
