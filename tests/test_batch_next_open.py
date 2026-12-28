import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from cost_stub import Costs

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

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config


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
            data["future-bar-minute"].append(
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
    for row in altered["future-bar-minute"]:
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
    # No decision happens at 10:05: the held order still fills at its contract's next bar there.
    for result in (left, right):
        assert _decision_rows(result, "2025-01-02#0")[2][0]["filled_at"].endswith("10:05:00")
    assert (
        _decision_rows(left, "2025-01-02#0")[3][0]["fill_price"]
        != _decision_rows(right, "2025-01-02#0")[3][0]["fill_price"]
    )


def with_ih(data):
    ih = "CFFEX.IH2502"
    for day in trading_days():
        data["future-bar"].append(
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
                "margin_rate_long": 0.1,
                "margin_rate_short": 0.1,
                "hedge_margin_rate_long": 0.1,
                "hedge_margin_rate_short": 0.1,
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
            data["future-bar-minute"].append(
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


def test_two_instances_at_one_timestamp_fill_before_the_later_decision(tmp_path, env, next_open):
    data = with_ih(rows())
    config_path = env(data)
    config = yaml.safe_load(config_path.read_text())
    other = deepcopy(config["strategies"][0])
    other["params"].update(products=["IH"], primary_instrument="CFFEX.IH2502")
    config["strategies"].append(dict(other, id="strategy-2"))
    config_path.write_text(yaml.safe_dump(config))
    result = run(tmp_path, config_path)
    for instance_id in ("strategy-1", "strategy-2"):
        tables = result.instances[instance_id].tables
        sized = [
            r for r in tables["allocations"].to_pylist() if r["requested_quantity"] is not None
        ]
        assert len(sized) == 4
        assert {(r["requested_quantity"], r["admitted_quantity"]) for r in sized} == {(1.0, 1.0)}
        fills = tables["fills"].to_pylist()
        decision_fills = [r for r in fills if r["order_id"].startswith("target-")]
        # Each morning order fills at the afternoon bar's open; afternoon decisions find the
        # positions already at target and order nothing.
        assert [r["timestamp"][11:19] for r in decision_fills] == ["15:00:00"]
        orders = [r for r in tables["orders"].to_pylist() if r["kind"] == "decision"]
        assert len(orders) == 1 and orders[0]["status"] == "FILLED"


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
    data["future-bar-minute"] = [
        row
        for row in data["future-bar-minute"]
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
        data["future-bar-minute"].append(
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
    data["future-bar-minute"].append(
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
    data["example-bars"].append(
        {
            "day": "2025-01-02",
            "subject": "IF",
            "symbol": "IF",
            "timestamp": shanghai("2025-01-02", "10:30"),
            "close": 3000.0,
        }
    )
    result = run(
        tmp_path,
        env(data, initial={"IF": "CFFEX.IF2502", "IH": "CFFEX.IH2502"}, products=("IF", "IH")),
    )
    tables = result.instances["strategy-1"].tables
    orders = [r for r in tables["orders"].to_pylist() if r["kind"] == "decision"]
    # IF's morning order waits for its 10:30 bar; IH is not mapped by this IF-only instance.
    assert [r["order_id"] for r in orders] == ["target-2025-01-02-0-0"]
    assert [r["filled_at"][11:19] for r in orders] == ["10:30:00"]
    # The 10:00 IF decision has no IF bar to price and stays visible as a gap.
    assert len(orders) == 1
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


def make_engine(capital=100, **gateway_inputs):
    from gateway_stub import gateway_engine as TradingDayEngine

    inputs = gateway_inputs.pop("gateway_inputs", {})
    inputs.setdefault("fill_timing", "next_open")
    return TradingDayEngine(
        initial_capital=capital,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        gateway_inputs=inputs,
        **gateway_inputs,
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

    opportunities = list(opportunities)
    for mapping in fill_bars:
        grouped = {}
        for bar in mapping.values():
            if bar is not None:
                grouped.setdefault(bar.timestamp, {})[bar.symbol] = bar
        for stamp, observed in grouped.items():
            if any(next(iter(item[3].values())).timestamp == stamp for item in opportunities):
                continue
            target, quantity, managed, _ = opportunities[0]
            if target in observed:
                opportunities.append((target, quantity, managed, observed))
    opportunities.sort(key=lambda item: next(iter(item[3].values())).timestamp)
    return engine.replay_target_day(
        trading_date=date(2025, 1, day),
        opportunities=opportunities,
        settlement_price=dict.fromkeys(symbols, 100),
        margin_rates=dict.fromkeys(symbols, 1),
        settlement_timestamp=datetime(2025, 1, day, 15),
        next_open=True,
        finalize=finalize,
    )


def test_skipped_intraday_order_is_not_enqueued():
    from datetime import datetime

    from gateway_stub import gateway_replay as replay_day

    a = "CFFEX.IF2502"
    first = engine_bar(2, "10:00", a)
    result = replay_day(
        trading_date=first.trading_date,
        events=[],
        initial_capital=100,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        settlement_price={a: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={a: 1},
        should_submit=lambda *_: False,
        _target=([(a, 1, {a}, {a: first})], set()),
        _next_open=True,
    )
    assert not result.orders and not result.fills


def test_rejected_intraday_order_is_not_enqueued(monkeypatch):
    from datetime import datetime

    from gateway_stub import gateway_replay as replay_day

    from joseph_mini.experimental.hard_risk import MarginCheckResult, SimpleMarginChecker

    monkeypatch.setattr(
        SimpleMarginChecker,
        "check_margin",
        lambda *args: MarginCheckResult(False, 1, 0, "rejected"),
    )
    a = "CFFEX.IF2502"
    first = engine_bar(2, "10:00", a)
    result = replay_day(
        trading_date=first.trading_date,
        events=[],
        initial_capital=100,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        settlement_price={a: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={a: 1},
        _target=([(a, 1, {a}, {a: first})], set()),
        _next_open=True,
    )
    assert len(result.orders) == 1 and result.orders[0].status == "REJECTED"
    assert not result.fills


def test_a_roll_target_submits_both_legs_at_the_decision_bar(tmp_path, env, next_open, monkeypatch):
    from test_batch_universe_wiring import _selector_config, _selector_data_with_null_on

    data = _selector_data_with_null_on(None)
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["open_interest"] = 9000.0
    # IF2503 becomes the main contract on 2025-01-03: the morning target rolls the position.
    result = run(tmp_path, _selector_config(env, data))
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
    engine_day(
        engine,
        1,
        [(old, 1, {old}, bars(1, "10:00", (old,))), (old, 1, {old}, bars(1, "11:00", (old,)))],
        [],
    )
    # The roll waits: neither contract has a bar after the decision. A later decision on the same
    # product names a third contract and still manages the contract the closing leg waits for.
    later = {other: engine_bar(2, "15:00", other)}
    held = engine_day(
        engine,
        2,
        [(new, 1, {old, new}, bars(2, "14:55", (old, new))), (other, 1, {other, old}, later)],
        [],
        symbols=(old, new, other),
    )
    assert [(a.symbol, a.admitted_quantity, a.reason) for a in held.allocations] == [
        (new, 1, None),
        (other, None, "order pending"),
    ]
    assert not held.orders


def test_an_unfilled_intraday_close_cancels_the_opening_leg():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock, names=(old, new)):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000, gateway_inputs={"participation": 0.5})
    engine_day(
        engine,
        1,
        [(old, 1, {old}, bars(1, "10:00", (old,))), (old, 1, {old}, bars(1, "11:00", (old,)))],
        [],
    )
    # A volume cap makes the old contract's next bar, which has no volume, unfilled.
    quiet = engine_bar(2, "15:00", old).model_copy(update={"volume": 0})
    result = engine_day(
        engine,
        2,
        [
            (new, 1, {old, new}, bars(2, "14:55")),
            (new, 0, {new}, {old: quiet, new: bars(2, "15:00")[new]}),
        ],
        [],
    )
    assert sorted((o.symbol, o.status, o.reason) for o in result.orders) == sorted(
        [(old, "CANCELLED", "no fill at the bar"), (new, "CANCELLED", "dependency unfilled")]
    )
    assert [(p.symbol, p.direction) for p in result.positions] == [(old, "LONG")]


def test_a_skipped_closing_leg_keeps_the_opening_leg_from_leaving():
    from datetime import date, datetime

    from gateway_stub import gateway_replay as replay_day

    from joseph_mini.trading.models import Fill
    from joseph_mini.trading.position import PositionManager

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
    result = replay_day(
        trading_date=decision[old].trading_date,
        events=[],
        initial_capital=1000,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        settlement_price={old: 100, new: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={old: 1, new: 1},
        should_submit=lambda order, *_: order.offset == "OPEN",
        _target=([(new, 1, {old, new}, decision)], set()),
        _next_open=True,
        _positions=held,
    )
    assert not result.orders and not result.fills
    assert [(a.symbol, a.admitted_quantity, a.reason) for a in result.allocations] == [
        (new, 1, None),
        (new, None, "not submitted: a closing leg was not placed"),
    ]
    assert [(p.symbol, p.direction) for p in result.positions] == [(old, "LONG")]


def test_an_opening_leg_whose_bar_precedes_its_closing_leg_is_cancelled():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock, names=(old, new)):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    engine_day(
        engine,
        1,
        [(old, 1, {old}, bars(1, "10:00", (old,))), (old, 1, {old}, bars(1, "11:00", (old,)))],
        [],
    )
    # The new contract has a bar at 14:59 and the old one only at 15:00: the opening leg's bar
    # arrives while the closing leg still waits, so it is cancelled and never fills later.
    result = engine_day(
        engine,
        2,
        [
            (new, 1, {old, new}, bars(2, "14:55")),
            (new, 0, {new}, {new: engine_bar(2, "14:59", new)}),
            (old, 0, {old}, {old: engine_bar(2, "15:00", old)}),
        ],
        [],
    )
    assert sorted((o.symbol, o.side, o.status) for o in result.orders) == sorted(
        [(old, "SELL", "FILLED"), (new, "BUY", "CANCELLED")]
    )
    assert [o.reason for o in result.orders if o.symbol == new] == ["dependency unfilled"]
    assert not result.positions


def test_a_roll_whose_opening_leg_bar_comes_first_still_fills_both_legs():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock, names=(old, new)):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    engine_day(
        engine,
        1,
        [(old, 1, {old}, bars(1, "10:00", (old,))), (old, 1, {old}, bars(1, "11:00", (old,)))],
        [],
    )
    # Both contracts trade at 15:00 and the opening leg's bar is pushed first.
    result = engine_day(
        engine,
        2,
        [
            (new, 1, {old, new}, bars(2, "14:55")),
            (new, 0, {new}, {new: engine_bar(2, "15:00", new), old: engine_bar(2, "15:00", old)}),
        ],
        [],
    )
    assert [(o.symbol, o.status) for o in result.orders] == [(old, "FILLED"), (new, "FILLED")]
    assert [(p.symbol, p.direction) for p in result.positions] == [(new, "LONG")]


def test_submission_does_not_read_the_order_of_later_bars():
    from datetime import datetime

    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock, names=(old, new)):
        return {name: engine_bar(day, clock, name) for name in names}

    def roll_day(opening_bar):
        engine = make_engine(capital=1000)
        engine_day(
            engine,
            1,
            [(old, 1, {old}, bars(1, "10:00", (old,))), (old, 1, {old}, bars(1, "11:00", (old,)))],
            [],
        )
        # The 09:35 decision rolls; the closing leg's next bar is 10:05 in both runs.
        return engine_day(
            engine,
            2,
            [
                (new, 1, {old, new}, bars(2, "09:35")),
                (new, 0, {new}, {new: opening_bar}),
                (old, 0, {old}, {old: engine_bar(2, "10:05", old)}),
            ],
            [],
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
        [(old, 1, {old}, bars(1, "10:00", (old,))), (old, 1, {old}, bars(1, "11:00", (old,)))],
        [],
        symbols=symbols,
    )
    result = engine_day(
        engine,
        2,
        [
            (new, 1, {old, new}, bars(2, "09:55", (old, new))),
            (new, 0, {new}, {new: engine_bar(2, "10:00", new)}),
            (third, 1, {third}, bars(2, "10:03", (third,), 300.0)),
            (third, 1, {third}, bars(2, "10:04", (third,), 300.0)),
            (old, 0, {old}, {old: engine_bar(2, "10:05", old)}),
        ],
        [],
        symbols=symbols,
    )
    # The opening leg is cancelled at 10:00, which releases its reservation, so the 10:03
    # decision on a third contract is admitted and fills before the closing leg does.
    assert [(o.order_id, o.status) for o in result.orders] == [
        ("target-2025-01-02-0-1", "CANCELLED"),
        ("target-2025-01-02-2-0", "FILLED"),
        ("target-2025-01-02-0-0", "FILLED"),
    ]


def test_unfilled_order_cancelled_at_window_end():
    symbol = "CFFEX.IF2502"
    decision = engine_bar(2, "15:00", symbol)
    result = engine_day(
        make_engine(),
        2,
        [(symbol, 1, {symbol}, {symbol: decision})],
        [{symbol: None}],
        finalize=True,
    )
    assert [(o.status, o.reason, o.placed_at) for o in result.orders] == [
        ("CANCELLED", "window end", None)
    ]
    assert not result.fills


def test_a_last_bar_roll_is_held_and_fills_at_the_next_days_first_bar():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock, names=(old, new)):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    engine_day(
        engine,
        1,
        [(old, 1, {old}, bars(1, "10:00", (old,))), (old, 1, {old}, bars(1, "11:00", (old,)))],
        [],
    )
    decided = engine_day(engine, 2, [(new, 1, {old, new}, bars(2, "15:00"))], [])
    assert not decided.orders
    filled = engine_day(engine, 3, [(old, 0, {old}, bars(3, "09:30"))], [])
    assert [(o.symbol, o.status, o.placed_at.isoformat()) for o in filled.orders] == [
        (old, "FILLED", "2025-01-03T09:30:00"),
        (new, "FILLED", "2025-01-03T09:30:00"),
    ]
    assert [(o.order_id, o.submitted_at.isoformat()) for o in filled.orders] == [
        ("target-2025-01-02-0-0", "2025-01-02T15:00:00"),
        ("target-2025-01-02-0-1", "2025-01-02T15:00:00"),
    ]
    assert [(p.symbol, p.direction) for p in filled.positions] == [(new, "LONG")]


def test_a_roll_on_the_windows_last_day_is_cancelled_at_the_window_end():
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"

    def bars(day, clock, names=(old, new)):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    engine_day(
        engine,
        1,
        [(old, 1, {old}, bars(1, "10:00", (old,))), (old, 1, {old}, bars(1, "11:00", (old,)))],
        [],
    )
    result = engine_day(engine, 2, [(new, 1, {old, new}, bars(2, "15:00"))], [], finalize=True)
    assert [(o.symbol, o.status, o.reason) for o in result.orders] == [
        (old, "CANCELLED", "window end"),
        (new, "CANCELLED", "window end"),
    ]
    assert not result.fills
    assert result.positions[0].symbol == old


def test_submission_is_identical_with_or_without_later_bar(tmp_path, env, next_open):
    data = rows()
    without = deepcopy(data)
    sparse(without, "CFFEX.IF2502", "2025-01-02", {"09:35"})
    with_bar = run(tmp_path, env(data), output="with-bar")
    without_bar = run(tmp_path, env(without), output="without-bar")
    a = _decision_rows(with_bar, "2025-01-02#0")[2]
    b = _decision_rows(without_bar, "2025-01-02#0")[2]
    fields = ("order_id", "symbol", "side", "offset", "quantity", "submitted_at")
    assert len(a) == len(b) == 1
    assert tuple(a[0][field] for field in fields) == tuple(b[0][field] for field in fields)
    assert a[0]["filled_at"] == "2025-01-02T15:00:00"
    assert b[0]["filled_at"] == "2025-01-03T09:35:00"
    assert b[0]["placed_at"] == "2025-01-03T09:35:00"


def test_a_held_order_fills_on_a_day_with_no_decision_for_it():
    from datetime import date, datetime

    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    engine = make_engine(capital=1000)
    engine_day(engine, 1, [(old, 1, {old}, {old: engine_bar(1, "10:00", old)})], [])
    filled = engine.replay_target_day(
        trading_date=date(2025, 1, 3),
        opportunities=[],
        settlement_price={old: 100, new: 100},
        margin_rates={old: 1, new: 1},
        settlement_timestamp=datetime(2025, 1, 3, 15),
        next_open=True,
        contract_bars=[{old: engine_bar(3, "09:30", old)}],
    )
    assert [(o.symbol, o.status, o.filled_at.isoformat()) for o in filled.orders] == [
        (old, "FILLED", "2025-01-03T09:30:00")
    ]
    assert [(p.symbol, p.direction) for p in filled.positions] == [(old, "LONG")]


@pytest.mark.parametrize("clock,day", [("15:30", 2), ("10:00", 1)])
def test_a_contract_bar_beyond_the_day_is_refused(clock, day):
    from datetime import date, datetime

    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    with pytest.raises(ValueError, match="precede settlement"):
        make_engine().replay_target_day(
            trading_date=date(2025, 1, 2),
            opportunities=[],
            settlement_price={old: 100, new: 100},
            margin_rates={old: 1, new: 1},
            settlement_timestamp=datetime(2025, 1, 2, 15),
            contract_bars=[{old: engine_bar(day, clock, old)}],
        )


def test_execution_receives_its_own_strategy_view(tmp_path, env, monkeypatch):
    import joseph_exec
    import weight_stub
    from joseph_exec_immediate import Immediate

    decisions = {}
    probes = []
    original = weight_stub.WeightStub.decide

    def decide(self, as_of, view):
        decisions.setdefault(self.products[0], []).append(view)
        return original(self, as_of, view)

    class Probe(Immediate):
        capabilities = ("example-bars",)

        def on_order(self, order, context):
            probes.append((order.command.symbol, context.data))
            super().on_order(order, context)

    monkeypatch.setattr(weight_stub.WeightStub, "decide", decide)
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Probe()))
    path = env(with_ih(rows()))
    config = yaml.safe_load(path.read_text())
    other = deepcopy(config["strategies"][0])
    other["params"].update(products=["IH"], primary_instrument="CFFEX.IH2502")
    config["strategies"].append(dict(other, id="strategy-2"))
    path.write_text(yaml.safe_dump(config))
    run(tmp_path, path)
    assert {symbol[6:8] for symbol, _ in probes} == {"IF", "IH"}
    for symbol, view in probes:
        own = symbol[6:8]
        other = "IH" if own == "IF" else "IF"
        assert any(view is candidate for candidate in decisions[own])
        assert all(view is not candidate for candidate in decisions[other])


def test_weight_preparation_cannot_relabel_execution(tmp_path, env, monkeypatch):
    import weight_stub

    class ChangingTiming(NextOpenStub):
        def demands(self, start, end):
            self.decision_timing = "same_close"
            return super().demands(start, end)

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", ChangingTiming)
    result = run(tmp_path, env(rows()), output="timing")
    assert result.manifest["instances"][0]["decision_timing"] == "next_open"
    assert _decision_rows(result, "2025-01-02#0")[3][0]["timestamp"].endswith("15:00:00")


@pytest.mark.parametrize("declared", [None, "daily"])
@pytest.mark.parametrize("no_signal", [False, True])
def test_minute_execution_next_close_fails_without_summary(
    tmp_path, env, next_open, monkeypatch, declared, no_signal
):
    if no_signal:
        monkeypatch.setattr(NextOpenStub, "decide", lambda self, as_of, view: [])
    path = env(rows())
    config = yaml.safe_load(path.read_text())
    params = config["trading_gateway"]["params"]
    params["fill_timing"] = "next_close"
    if declared is not None:
        params["bar_class"] = declared
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="invalid trading gateway execution"):
        run_batch(
            load_config(path, start="2025-01-02", end="2025-01-03"),
            base_dir=tmp_path / "prepare",
            prepare_only=True,
        )
    with pytest.raises(BatchError, match="invalid trading gateway execution"):
        run(tmp_path, path)
    assert not (tmp_path / "out" / "run.json").exists()


def test_changed_execution_binding_aborts_without_summary(tmp_path, env, next_open, monkeypatch):
    from joseph_mini.batch_weight_replay import WeightReplayPlanner

    original = WeightReplayPlanner.prepare_futures_day

    def changed(self, *args, **kwargs):
        request = original(self, *args, **kwargs)
        self.inputs.minute_interval += 1
        return request

    monkeypatch.setattr(WeightReplayPlanner, "prepare_futures_day", changed)
    path = env(rows())
    config = yaml.safe_load(path.read_text())
    config["trading_gateway"]["params"]["fill_timing"] = "next_open"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="execution input binding changed"):
        run(tmp_path, path)
    assert not (tmp_path / "out" / "run.json").exists()


@pytest.mark.parametrize("decision_timing", ["same_close", "next_open"])
@pytest.mark.parametrize("no_signal", [False, True])
def test_execution_minute_rows_cannot_claim_opening_point(
    tmp_path, env, monkeypatch, decision_timing, no_signal
):
    import weight_stub

    strategy = weight_stub.WeightStub if decision_timing == "same_close" else NextOpenStub
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", strategy)
    if no_signal:
        monkeypatch.setattr(strategy, "decide", lambda self, as_of, view: [])
    data = rows()
    for row in data["future-bar-minute"]:
        row["_point_observation"] = True
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["trading_gateway"]["params"]["fill_timing"] = "next_open"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="invalid execution bar source"):
        run(tmp_path, path)
    assert not (tmp_path / "out" / "run.json").exists()


def test_false_opening_point_field_preserves_minute_replay(tmp_path, env, monkeypatch):
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", weight_stub.WeightStub)
    data = rows()
    for row in data["future-bar-minute"]:
        row["_point_observation"] = False
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["trading_gateway"]["params"]["fill_timing"] = "next_open"
    path.write_text(yaml.safe_dump(config))
    result = run(tmp_path, path)
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0


def test_unknown_execution_next_open_without_signal_is_disclosed(
    tmp_path, env, next_open, monkeypatch
):
    import joseph_mini.batch_weight_replay as weight_replay

    binding = weight_replay._execution_input_binding

    def unknown(planner):
        return (None, *binding(planner)[1:])

    monkeypatch.setattr(weight_replay, "_execution_input_binding", unknown)
    monkeypatch.setattr(NextOpenStub, "decide", lambda self, as_of, view: [])
    path = env(rows())
    config = yaml.safe_load(path.read_text())
    config["trading_gateway"]["params"]["fill_timing"] = "next_open"
    path.write_text(yaml.safe_dump(config))
    instance = run(tmp_path, path).instances["strategy-1"]
    assert instance.tables["orders"].num_rows == 0
    codes = {warning["code"] for warning in instance.summary["warnings"]}
    assert {"execution_class_unverified", "execution_source_continuity_unverified"} <= codes
