import math
from datetime import date, datetime

import pytest
from cost_stub import Costs
from gateway_stub import gateway_engine
from test_margin_release_points import A, B, engine_bar, engine_day

from joseph_mini.trading.models import Bar, Order
from joseph_mini.trading.sizing import WholeLots

DAY = date(2025, 1, 2)
STAMP = datetime(2025, 1, 2, 10)
END = datetime(2025, 1, 2, 15)
SYMBOL = "CFFEX.IF2503"


@pytest.mark.parametrize("second_volume", [0, 100])
def test_post_settlement_decision_uses_only_next_close(second_volume):
    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
        },
    )
    first = engine_bar(2, "15:00", SYMBOL, 100)
    result = host.replay_batch_day(
        trading_date=first.trading_date,
        opportunities=[(SYMBOL, 1, {SYMBOL}, {SYMBOL: first})],
        contract_bars=[{SYMBOL: first}],
        settlement_price={SYMBOL: 100},
        margin_rates={SYMBOL: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 17),
        next_open=False,
        next_close=True,
        decision_bars_to_feed=False,
        post_settlement_decision_times=[datetime(2025, 1, 2, 18)],
    )
    assert result.fills == ()
    assert host.unfinished_contracts == {SYMBOL}
    second = engine_bar(3, "15:00", SYMBOL, 101).model_copy(update={"volume": second_volume})
    result = host.replay_batch_day(
        trading_date=second.trading_date,
        opportunities=[],
        contract_bars=[{SYMBOL: second}],
        settlement_price={SYMBOL: 101},
        margin_rates={SYMBOL: 0.1},
        settlement_timestamp=datetime(2025, 1, 3, 15),
        next_open=False,
        next_close=True,
        decision_bars_to_feed=False,
        post_settlement_decision_times=[],
    )
    if second_volume:
        assert len(result.fills) == 1
        assert result.fills[0].timestamp == second.timestamp
        assert result.fills[0].fill_price == 101
        assert result.orders[0].submitted_at == datetime(2025, 1, 2, 18)
    else:
        assert result.fills == ()
        assert result.positions == ()


def test_next_open_feedback_observes_settled_account_before_targets():
    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "participation": 1},
    )
    snapshots = []

    def run(n, price, settle):
        mark = engine_bar(n, "15:00", SYMBOL, price)
        first = engine_bar(n, "09:30", SYMBOL, price)
        return host.replay_batch_day(
            trading_date=mark.trading_date,
            opportunities=[(SYMBOL, 2, {SYMBOL}, {SYMBOL: mark})],
            contract_bars=[{SYMBOL: first}],
            settlement_price={SYMBOL: settle},
            margin_rates={SYMBOL: 0.1},
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[datetime(2025, 1, n, 18)],
            on_settled=snapshots.append,
        )

    assert not run(2, 100, 100).fills
    result = run(3, 110, 115)
    initial, after = snapshots
    assert initial.net_equity == initial.available_funds == 1000
    assert not initial.positions and not initial.pending_orders and not initial.fills
    assert after.as_of == datetime(2025, 1, 3, 18)
    assert after.fills[0].price == 110
    assert after.positions[0].quantity == 2
    assert after.net_equity == result.capital == 1010
    assert after.occupied_margin == 23 and after.frozen_margin == 0
    # Risk also reserves the loss from the settled basis 115 to the visible mark 110.
    assert after.available_funds == 977
    with pytest.raises(AttributeError):
        after.positions[0].quantity = 1


def test_settled_feedback_uses_settlement_not_higher_opening_mark():
    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "participation": 1},
    )
    snapshots = []
    for n, opening, settlement in [(2, 100, 100), (3, 150, 110)]:
        mark = engine_bar(n, "15:00", SYMBOL, opening)
        host.replay_batch_day(
            trading_date=mark.trading_date,
            opportunities=[(SYMBOL, 2, {SYMBOL}, {SYMBOL: mark})],
            contract_bars=[{SYMBOL: engine_bar(n, "09:30", SYMBOL, opening)}],
            settlement_price={SYMBOL: settlement},
            margin_rates={SYMBOL: 0.1},
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[datetime(2025, 1, n, 18)],
            on_settled=snapshots.append,
        )
    account = snapshots[-1]
    assert account.net_equity == 920
    assert account.occupied_margin == 22
    assert account.frozen_margin == 0
    # Admission uses the higher visible mark as a conservative collateral floor.
    assert account.available_funds == 890


def test_settled_callback_failure_after_gateway_contact_requires_new_engine():
    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "participation": 1},
    )

    def run(n, callback):
        mark = engine_bar(n, "15:00", SYMBOL, 100)
        return host.replay_batch_day(
            trading_date=mark.trading_date,
            opportunities=[(SYMBOL, 1, {SYMBOL}, {SYMBOL: mark})],
            contract_bars=[{SYMBOL: engine_bar(n, "09:30", SYMBOL, 100)}],
            settlement_price={SYMBOL: 100},
            margin_rates={SYMBOL: 0.1},
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[datetime(2025, 1, n, 18)],
            on_settled=callback,
        )

    run(2, lambda account: None)

    def fail(account):
        assert account.positions[0].quantity == 1
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        run(3, fail)
    with pytest.raises(ValueError, match="new engine"):
        run(3, lambda account: None)


@pytest.mark.parametrize("symbol", [SYMBOL, "SHFE.RB2503"])
@pytest.mark.parametrize("fee", [0, 5])
def test_pending_cancel_keeps_only_unfilled_reservation(symbol, fee, monkeypatch):
    host = gateway_engine(
        initial_capital=1000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=10, fixed_per_lot=fee),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "participation": 1},
    )
    snapshots = []

    def run(n, volume):
        mark = engine_bar(n, "15:00", symbol, 100)
        opening = (
            []
            if volume is None
            else [
                {symbol: engine_bar(n, "09:30", symbol, 100).model_copy(update={"volume": volume})}
            ]
        )
        return host.replay_batch_day(
            trading_date=mark.trading_date,
            opportunities=[(symbol, 2, {symbol}, {symbol: mark})],
            contract_bars=opening,
            settlement_price={symbol: 100},
            margin_rates={symbol: 0.1},
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[datetime(2025, 1, n, 18)],
            on_settled=snapshots.append,
        )

    run(2, 100)
    owner = host.order_owner
    order_id = owner.working_orders()[0].order_id
    run(3, None)
    before_cancel = snapshots[-1]
    assert before_cancel.pending_orders[0].filled_quantity == 0
    assert not before_cancel.pending_cancellations
    assert (
        before_cancel.net_equity,
        before_cancel.occupied_margin,
        before_cancel.frozen_margin,
    ) == (
        1000,
        0,
        200,
    )
    assert before_cancel.available_funds == 800 - 2 * fee
    monkeypatch.setattr(owner.session, "cancel", lambda order_id: None)
    reports = owner.session.reports
    delayed = []

    def delay_terminal():
        for report in reports():
            if report.order_id == order_id and report.kind.value == "cancel":
                delayed.append(report)
            else:
                yield report

    monkeypatch.setattr(owner.session, "reports", delay_terminal)
    owner.cancel_order(order_id, reason="test", at=datetime(2025, 1, 3, 19))
    run(4, 1)
    account = snapshots[-1]
    assert account.positions[0].quantity == 1
    assert account.pending_orders[0].filled_quantity == 1
    assert account.pending_cancellations == (order_id,)
    assert (account.net_equity, account.occupied_margin, account.frozen_margin) == (
        1000 - fee,
        100,
        100,
    )
    assert account.available_funds == 800 - 2 * fee
    assert len(delayed) == 1

    def confirm_terminal():
        yield from delayed
        delayed.clear()
        yield from reports()

    monkeypatch.setattr(owner.session, "reports", confirm_terminal)
    run(5, 0)
    account = snapshots[-1]
    assert not account.pending_orders
    assert not account.pending_cancellations
    assert (account.occupied_margin, account.frozen_margin, account.available_funds) == (
        100,
        0,
        900 - fee,
    )


@pytest.mark.parametrize(
    ("volume", "direction", "quantity"), [(100, "SHORT", 1), (0, "LONG", 2), (1, "LONG", 1)]
)
def test_next_open_reversal_closes_before_opening(volume, direction, quantity):
    host = gateway_engine(
        initial_capital=10000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "participation": 1},
    )

    def run(n, target, capacity):
        mark = engine_bar(n, "15:00", SYMBOL, 100)
        opening = engine_bar(n, "09:30", SYMBOL, 100).model_copy(update={"volume": capacity})
        return host.replay_batch_day(
            trading_date=mark.trading_date,
            opportunities=[(SYMBOL, target, {SYMBOL}, {SYMBOL: mark})],
            contract_bars=[{SYMBOL: opening}],
            settlement_price={SYMBOL: 100},
            margin_rates={SYMBOL: 0.1},
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[datetime(2025, 1, n, 18)],
        )

    run(2, 2, 100)
    run(3, -1, 100)
    result = run(4, -1, volume)
    assert [(p.direction, p.quantity) for p in result.positions] == [(direction, quantity)]
    if volume < 2:
        assert all(fill.offset != "OPEN" for fill in result.fills)
    else:
        assert [(fill.offset, fill.fill_quantity) for fill in result.fills] == [
            ("CLOSE", 2),
            ("OPEN", 1),
        ]


def test_daily_opening_point_roll_gap_and_costs_are_booked_once():
    old, new = SYMBOL, "CFFEX.IF2506"
    host = gateway_engine(
        initial_capital=10000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1, fixed_per_lot=1),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open", "bar_class": "daily", "slippage_bp": 100},
    )

    def run(n, target, prices, opening_prices):
        marks = {symbol: engine_bar(n, "15:00", symbol, price) for symbol, price in prices.items()}
        openings = {
            symbol: engine_bar(n, "09:30", symbol, price).model_copy(
                update={"is_opening_point": True, "volume": 0}
            )
            for symbol, price in opening_prices.items()
        }
        return host.replay_batch_day(
            trading_date=date(2025, 1, n),
            opportunities=[(target, 1, {old, new}, marks)],
            contract_bars=[openings],
            settlement_price=prices,
            margin_rates=dict.fromkeys(prices, 0.1),
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[datetime(2025, 1, n, 18)],
        )

    run(2, old, {old: 100, new: 120}, {})
    first = run(3, new, {old: 100, new: 120}, {old: 100})
    assert first.capital == pytest.approx(9998)
    assert [(f.timestamp.hour, f.fill_price, f.fee) for f in first.fills] == [(9, 101, 1)]
    result = run(4, new, {old: 110, new: 120}, {old: 110, new: 120})
    assert [(f.symbol, f.offset, f.fill_price, f.fee) for f in result.fills] == [
        (old, "CLOSE", 108.9, 1),
        (new, "OPEN", 121.2, 1),
    ]
    assert result.capital == pytest.approx(10003.7)
    assert [(p.symbol, p.quantity) for p in result.positions] == [(new, 1)]
    assert all(f.timestamp == datetime(2025, 1, 4, 9, 30) for f in result.fills)


def test_daily_next_open_gateway_rejects_participation_capacity():
    with pytest.raises(ValueError, match="participation requires trustworthy opening volume"):
        gateway_engine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=0.1,
            cost_inputs=Costs(multiplier=1),
            gateway_inputs={"fill_timing": "next_open", "bar_class": "daily", "participation": 1},
        )


def test_post_settlement_decision_sizes_from_settled_equity():
    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
        },
    )
    seen = []

    def day(n, price, target, *, resize=None):
        mark = engine_bar(n, "15:00", SYMBOL, price)
        return host.replay_batch_day(
            trading_date=mark.trading_date,
            opportunities=[] if target is None else [(SYMBOL, target, {SYMBOL}, {SYMBOL: mark})],
            contract_bars=[{SYMBOL: mark}],
            settlement_price={SYMBOL: price},
            margin_rates={SYMBOL: 0.1},
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=False,
            next_close=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[] if target is None else [datetime(2025, 1, n, 18)],
            post_settlement_resize_target=resize,
        )

    day(2, 100, 1)
    day(3, 100, None)

    def resize(index, symbol, quantity, active, pending, settled_equity):
        sized = math.floor(settled_equity * 0.2355 / 120)
        seen.append((settled_equity, sized))
        return sized

    result = day(6, 120, 2, resize=resize)
    assert result.settlement_pnl == 20
    assert math.floor(1000 * 0.2355 / 120) == 1
    assert seen == [(1020, 2)]
    assert host.unfinished_contracts == {SYMBOL}


def test_post_settlement_roll_waits_for_old_contract_exit():
    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
        },
    )
    new = "CFFEX.IF2506"

    def day(n, old_volume, *, target=None):
        old = engine_bar(n, "15:00", SYMBOL, 100).model_copy(update={"volume": old_volume})
        replacement = engine_bar(n, "15:00", new, 100)
        marks = {SYMBOL: old, new: replacement}
        return host.replay_batch_day(
            trading_date=old.trading_date,
            opportunities=[] if target is None else [(target, 1, set(marks), marks)],
            contract_bars=[marks],
            settlement_price={SYMBOL: 100, new: 100},
            margin_rates={SYMBOL: 0.1, new: 0.1},
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=False,
            next_close=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[] if target is None else [datetime(2025, 1, n, 18)],
        )

    day(2, 100, target=SYMBOL)
    day(3, 100)
    day(6, 100, target=new)
    result = day(7, 0)
    assert result.fills == ()
    assert [(position.symbol, position.quantity) for position in result.positions] == [(SYMBOL, 1)]


def test_post_settlement_batch_uses_one_equity_snapshot():
    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
        },
    )
    second = "CFFEX.IH2503"
    seen = []

    def day(n, prices, decide):
        marks = {symbol: engine_bar(n, "15:00", symbol, price) for symbol, price in prices.items()}

        def resize(index, symbol, quantity, active, pending, equity):
            seen.append((symbol, equity))
            return quantity

        return host.replay_batch_day(
            trading_date=date(2025, 1, n),
            opportunities=([(symbol, 1, {symbol}, marks) for symbol in marks] if decide else []),
            contract_bars=[marks],
            settlement_price=prices,
            margin_rates=dict.fromkeys(marks, 0.1),
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=False,
            next_close=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[datetime(2025, 1, n, 18)]
            * (len(marks) if decide else 0),
            post_settlement_resize_target=resize if decide else None,
        )

    day(2, {SYMBOL: 100, second: 100}, True)
    day(3, {SYMBOL: 100, second: 100}, False)
    seen.clear()
    result = day(6, {SYMBOL: 120, second: 100}, True)
    assert result.settlement_pnl == 20
    assert seen == [(SYMBOL, 1020), (second, 1020)]


def test_post_settlement_margin_change_does_not_precede_settlement():
    host = gateway_engine(
        initial_capital=25,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
        },
    )

    def day(n, target, post_rate):
        mark = engine_bar(n, "15:00", SYMBOL, 100)
        return host.replay_batch_day(
            trading_date=mark.trading_date,
            opportunities=[(SYMBOL, target, {SYMBOL}, {SYMBOL: mark})],
            contract_bars=[{SYMBOL: mark}],
            settlement_price={SYMBOL: 100},
            margin_rates={SYMBOL: 0.1},
            settlement_timestamp=datetime(2025, 1, n, 17),
            next_open=False,
            next_close=True,
            decision_bars_to_feed=False,
            post_settlement_decision_times=[datetime(2025, 1, n, 18)],
            post_settlement_margin_rates={SYMBOL: post_rate},
        )

    day(2, 1, 0.1)
    result = day(3, 2, 0.2)
    assert len(result.fills) == 1
    assert result.fills[0].timestamp == datetime(2025, 1, 3, 15)
    assert result.positions[0].margin == 10
    assert result.allocations[0].admitted_quantity == 1
    assert not host.unfinished_contracts


def bar(symbol, hour=10):
    return Bar(
        timestamp=STAMP.replace(hour=hour),
        open_time=STAMP.replace(hour=hour - 1),
        trading_date=DAY,
        symbol=symbol,
        open=100,
        high=104,
        low=96,
        close=100,
        volume=100,
    )


def engine(capital, *, params=None, limit=None):
    return gateway_engine(
        initial_capital=capital,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=2),
        gateway_inputs=params or {},
        integer_lots=True,
        leverage_limit=limit,
    )


def replay(host, targets, *, settle_rate=0.1):
    return host.replay_target_day(
        trading_date=DAY,
        opportunities=[(s, q, {s}, {s: bar(s)}) for s, q in targets.items()],
        settlement_price={s: 100 for s in targets},
        settlement_timestamp=END,
        margin_rates={s: settle_rate for s in targets},
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_gateway_estimate_sets_whole_lots_and_fee_is_charged_once(sign):
    params = {"slippage_bp": 100, "commission_bp": 10}
    result = replay(engine(215, params=params), {SYMBOL: sign * 3.7})
    (fill,) = result.fills
    assert fill.fill_quantity == 1
    assert fill.fill_price == pytest.approx(100 + sign)
    assert fill.fee == pytest.approx(1 + sign * 0.01)
    assert result.settlement_pnl == pytest.approx(-10)
    assert result.capital == pytest.approx(215 - 10 - fill.fee)
    assert result.account_margin == 100
    assert result.allocations[0].reason


def test_zero_fee_override_preserves_the_last_affordable_lot():
    assert replay(engine(100), {SYMBOL: 1}).fills == ()
    result = replay(engine(100, params={"commission_bp": 0}), {SYMBOL: 1})
    assert result.fills[0].fill_quantity == 1
    assert result.capital == result.account_margin == 100


def test_leverage_applies_to_aggregate_opposite_sides_after_fees():
    targets = {SYMBOL: 1.5, "CFFEX.IC2503": -1.5}
    result = replay(engine(1000, limit=2), targets)
    assert [fill.fill_quantity for fill in result.fills] == [1]
    assert any("leverage" in (r.reason or "") for r in result.allocations)
    free = replay(engine(1000, limit=2, params={"commission_bp": 0}), targets)
    assert [fill.fill_quantity for fill in free.fills] == [1, 1]
    assert free.margin_basis == "cffex_index_larger_side"
    assert free.account_margin == 100


def test_commodity_margin_uses_both_sides_and_actual_settlement_rate():
    targets = {"SHFE.rb2503": 1, "DCE.m2503": -1}
    result = replay(engine(1000), targets, settle_rate=0.15)
    assert result.margin_basis == "gross"
    assert result.account_margin == 300
    assert len(replay(engine(190), targets).fills) == 1


@pytest.mark.parametrize("limit", [True, 0, -1, float("nan"), float("inf")])
def test_leverage_limit_rejected_at_construction(limit):
    with pytest.raises(ValueError, match="leverage"):
        engine(1000, limit=limit)


@pytest.mark.parametrize("quantity", [0.5, 2])
def test_direct_orders_must_obey_whole_lots_and_leverage(quantity):
    order = Order(
        order_id="entry",
        timestamp=STAMP,
        symbol=SYMBOL,
        side="BUY",
        offset="OPEN",
        quantity=quantity,
    )
    result = engine(1000, limit=1.5).replay_day(
        trading_date=DAY,
        events=[(order, bar(SYMBOL))],
        settlement_price=100,
        settlement_timestamp=END,
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == "REJECTED"
    assert not result.fills


def test_contract_roll_prices_each_physical_leg_once():
    new = "CFFEX.IF2506"
    result = engine(1000).replay_target_day(
        trading_date=DAY,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar(SYMBOL)}),
            (new, 1, {SYMBOL, new}, {SYMBOL: bar(SYMBOL, 11), new: bar(new, 11)}),
        ],
        settlement_price={SYMBOL: 100, new: 100},
        settlement_timestamp=END,
        margin_rates={SYMBOL: 0.1, new: 0.1},
    )
    assert [f.symbol for f in result.fills] == [SYMBOL, SYMBOL, new]
    assert [f.fee for f in result.fills] == [2, 2, 2]
    assert result.capital == 994


@pytest.mark.parametrize("capital,limit", [(1000, 1), (109, None)])
def test_short_slippage_cannot_reduce_required_notional_or_margin(capital, limit):
    host = engine(capital, params={"commission_bp": 0, "slippage_bp": 100}, limit=limit)
    result = replay(host, {SYMBOL: -1})
    assert not result.fills
    assert result.capital == capital


@pytest.mark.parametrize("stamp", ["09:30", "09:40"])
@pytest.mark.parametrize("capital", [202, 203, 204])
def test_pending_open_reserves_cost_once_until_filled(stamp, capital):
    host = gateway_engine(
        initial_capital=capital,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1, fixed_per_lot=2),
        integer_lots=True,
        leverage_limit=1,
        gateway_inputs={"fill_timing": "next_open"},
    )
    result = engine_day(
        host,
        2,
        [(A, 1, {A}, {A: engine_bar(2, "09:30", A)}), (B, 1, {B}, {B: engine_bar(2, stamp, B)})],
        [{s: engine_bar(2, "10:00", s) for s in (A, B)}],
    )
    assert len(result.fills) == capital // 102
    assert result.capital == capital - len(result.fills) * 2


@pytest.mark.parametrize("side", [1, -1])
def test_opening_reserves_existing_loss_at_the_latest_mark(side):
    result = engine(218, params={"commission_bp": 0, "slippage_bp": 100}).replay_target_day(
        trading_date=DAY,
        opportunities=[(A, side, {A}, {A: bar(A)}), (B, side, {B}, {B: bar(B, 11)})],
        settlement_price={A: 100, B: 100},
        settlement_timestamp=END,
        margin_rates={A: 0.1, B: 0.1},
    )
    assert [f.symbol for f in result.fills] == [A]
    assert result.capital == 208


def test_carried_order_is_repriced_at_the_current_preflight_clock():
    class CurrentCosts(Costs):
        def cost(self, symbol, trading_day, at):
            assert at.date() == trading_day
            return super().cost(symbol, trading_day, at)

    host = gateway_engine(
        initial_capital=204,
        multiplier=1,
        margin_rate=1,
        cost_inputs=CurrentCosts(multiplier=1, fixed_per_lot=2),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open"},
    )
    engine_day(host, 2, [(A, 1, {A}, {A: engine_bar(2, "09:30", A)})], [])
    result = engine_day(
        host,
        3,
        [(B, 1, {B}, {B: engine_bar(3, "09:30", B)})],
        [{s: engine_bar(3, "10:00", s) for s in (A, B)}],
    )
    assert [f.symbol for f in result.fills] == [A, B]
    assert result.capital == 200


@pytest.mark.parametrize("capital,expected", [(310, 2), (311, 3)])
def test_unrealized_gain_cannot_offset_loss_for_new_open(capital, expected):
    prices = {A: 99, B: 101, SYMBOL: 100}
    latest = {s: bar(s, 11).model_copy(update={"close": price}) for s, price in prices.items()}
    result = engine(capital, params={"commission_bp": 0}).replay_target_day(
        trading_date=DAY,
        opportunities=[
            (A, 1, {A}, {A: bar(A)}),
            (B, 1, {B}, {B: bar(B)}),
            (SYMBOL, 1, {SYMBOL}, latest),
        ],
        settlement_price=prices,
        settlement_timestamp=END,
        margin_rates=dict.fromkeys(prices, 0.1),
    )
    assert len(result.fills) == expected
    assert result.capital == capital


def test_next_day_expensive_carried_order_reserves_repriced_fee():
    class DailyCosts(Costs):
        def cost(self, symbol, trading_day, at):
            assert at.date() == trading_day
            fee = 5 if trading_day.day == 3 and symbol == A else 1
            return Costs(multiplier=1, fixed_per_lot=fee).cost(symbol, trading_day, at)

    host = gateway_engine(
        initial_capital=205,
        multiplier=1,
        margin_rate=1,
        cost_inputs=DailyCosts(),
        integer_lots=True,
        gateway_inputs={"fill_timing": "next_open"},
    )
    engine_day(host, 2, [(A, 1, {A}, {A: engine_bar(2, "09:30", A)})], [])
    result = engine_day(
        host,
        3,
        [(B, 1, {B}, {B: engine_bar(3, "09:30", B)})],
        [{s: engine_bar(3, "10:00", s) for s in (A, B)}],
    )
    assert [(f.symbol, f.fee) for f in result.fills] == [(A, 5)]
    assert result.capital == 200


def test_partially_filled_order_releases_cancelled_remainder_cost():
    host = gateway_engine(
        initial_capital=204,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1, fixed_per_lot=2),
        gateway_inputs={"participation": 0.5, "fill_timing": "next_open"},
        integer_lots=True,
    )
    result = engine_day(
        host,
        2,
        [
            (A, 2, {A}, {A: engine_bar(2, "09:30", A)}),
            (B, 1, {B}, {B: engine_bar(2, "10:30", B)}),
        ],
        [
            {A: engine_bar(2, "10:00", A).model_copy(update={"volume": 2})},
            {B: engine_bar(2, "11:00", B)},
        ],
    )
    assert [(f.symbol, f.fill_quantity, f.fee) for f in result.fills] == [(A, 1, 2), (B, 1, 2)]
    assert result.capital == 200


ETF = "SSE.510050"


def funded_engine(cash, costs=None, **settings):
    return gateway_engine(
        initial_capital=cash,
        multiplier=1,
        margin_rate=0,
        cost_inputs=costs or Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "fill_timing": "same_close",
            **settings,
        },
    )


def funded_day(host, day, price, weight, *, volume=1000, finalize=False, sizer=None, lot_size=None):
    mark = engine_bar(day, "15:00", ETF, price).model_copy(update={"volume": volume})
    return host.replay_batch_day(
        trading_date=mark.trading_date,
        settlement_timestamp=mark.timestamp,
        settlement_price={ETF: price},
        margin_rates={ETF: 0},
        opportunities=[(ETF, weight, {ETF}, {ETF: mark})],
        contract_bars=[{ETF: mark}],
        next_open=False,
        next_close=True,
        funded=True,
        finalize=finalize,
        sizer=sizer if sizer is not None else WholeLots(),
        lot_size=1 if lot_size is None else lot_size,
    )


class FeeBlindLots:
    """Floor each weight to whole lots from the full budget, ignoring fees."""

    def size(self, targets, *, budget, prices, lot_sizes, multipliers, fee):
        return tuple(
            float(
                math.floor(budget * t.weight / (prices[t.symbol] * multipliers[t.symbol]))
                // lot_sizes[t.symbol]
                * lot_sizes[t.symbol]
            )
            for t in targets
        )


def test_funded_units_reserve_principal_and_per_order_fee_without_margin():
    # The target is sized and filled at this close: nine units at 10 with a 10 bp
    # fee leave 9.91, and nothing stays reserved overnight.
    host = funded_engine(100, commission_bp=10)
    order_day = funded_day(host, 2, 10, 1.0)
    assert order_day.allocations[0].requested_quantity == 9
    assert order_day.allocations[0].admitted_quantity == 9
    assert order_day.allocations[0].reason is None
    assert [(f.fill_quantity, f.fee) for f in order_day.fills] == [(9, 0.09)]
    assert order_day.account_margin == 0
    assert host.order_owner.reserved_cash() == 0
    assert order_day.available_cash == pytest.approx(9.91)
    assert host.order_owner.snapshot().margins[0].margin_max == 0
    fill_day = funded_day(host, 3, 10, 1.0)
    # The retained weight is sized again from 99.91: the fee-aware budget
    # still fits only nine units, so the holding keeps its units.
    assert [(o.status, o.filled_quantity) for o in order_day.orders] == [("FILLED", 9)]
    assert not fill_day.orders and fill_day.fills == ()
    assert fill_day.positions[0].quantity == 9
    assert fill_day.capital == pytest.approx(99.91)
    assert fill_day.available_cash == pytest.approx(9.91)


def test_funded_price_gap_sizes_at_the_visible_close_with_nothing_pending():
    host = funded_engine(100)
    first = funded_day(host, 2, 10, 1.0)
    assert [(f.fill_quantity, f.fill_price) for f in first.fills] == [(10, 10)]
    assert first.available_cash == 0 and host.order_owner.reserved_cash() == 0
    # No order waits for the next close, so a gap strands nothing; the next
    # decision is sized from the close it can see.
    second = funded_day(host, 3, 12, 0.5)
    assert [(f.side, f.fill_quantity, f.fill_price) for f in second.fills] == [("SELL", 5, 12)]
    assert second.positions[0].quantity == 5
    assert second.available_cash == 60 and second.capital == 120
    final = funded_day(host, 4, 12, 0.5, finalize=True)
    assert final.fills == () and final.positions[0].quantity == 5
    assert final.available_cash == 60 and final.account_margin == 0


def test_funded_execution_day_fees_apply_to_that_days_trade():
    class ChangingCosts(Costs):
        def cost(self, symbol, trading_day, at):
            assert at.date() == trading_day
            return Costs(multiplier=1, fixed_per_lot=1 if trading_day.day == 3 else 0).cost(
                symbol, trading_day, at
            )

    host = funded_engine(100, ChangingCosts())
    funded_day(host, 2, 10, 1.0)
    result = funded_day(host, 3, 10, 0.0, finalize=True)
    assert [(f.side, f.fill_quantity, f.fee) for f in result.fills] == [("SELL", 10, 10)]
    assert not result.positions
    assert result.available_cash == result.capital == 90


def test_funded_partial_sale_keeps_confirmed_fill_and_replans_from_holdings():
    host = funded_engine(100)
    funded_day(host, 2, 10, 1.0)
    # Four units fill at the close and the gateway cancels the balance: the six
    # unsold units stay held, nothing stays reserved and the engine stays usable.
    partial = funded_day(host, 3, 10, 0.0, volume=4)
    assert [(o.status, o.filled_quantity, o.reason) for o in partial.orders] == [
        ("CANCELLED", 4, "participation")
    ]
    assert [(f.side, f.fill_quantity, f.fill_price) for f in partial.fills] == [("SELL", 4, 10)]
    assert partial.positions[0].quantity == 6
    assert partial.available_cash == partial.cash == 40
    assert host.order_owner.reserved_cash() == 0
    # The exit is planned again from the six units actually held.
    final = funded_day(host, 4, 12, 0.0, finalize=True)
    assert [(o.status, o.filled_quantity) for o in final.orders] == [("FILLED", 6)]
    assert not final.positions and final.available_cash == final.cash == 112


def test_funded_partial_buy_keeps_its_units_and_replans_the_shortfall():
    host = funded_engine(100)
    # Four of ten units fill at the close and the gateway cancels the balance:
    # the four units stay bought, the hold on the other six is released and the
    # next decision buys the shortfall from actual holdings.
    partial = funded_day(host, 2, 10, 1.0, volume=4)
    assert [(o.status, o.filled_quantity, o.reason) for o in partial.orders] == [
        ("CANCELLED", 4, "participation")
    ]
    assert [(f.side, f.fill_quantity, f.fill_price) for f in partial.fills] == [("BUY", 4, 10)]
    assert partial.positions[0].quantity == 4
    assert partial.available_cash == partial.cash == 60
    assert host.order_owner.reserved_cash() == 0
    full = funded_day(host, 3, 10, 1.0)
    assert [(o.status, o.filled_quantity) for o in full.orders] == [("FILLED", 6)]
    assert full.positions[0].quantity == 10 and full.cash == 0


def test_funded_targets_require_a_sizer_and_a_declared_unit_before_any_order():
    host = funded_engine(100, commission_bp=10)
    mark = engine_bar(2, "15:00", ETF, 10)
    calls = host._session_counter.calls

    def replay(**options):
        return host.replay_batch_day(
            trading_date=mark.trading_date,
            settlement_timestamp=mark.timestamp,
            settlement_price={ETF: 10},
            margin_rates={ETF: 0},
            opportunities=[(ETF, 1.0, {ETF}, {ETF: mark})],
            contract_bars=[{ETF: mark}],
            next_open=False,
            next_close=True,
            funded=True,
            **options,
        )

    with pytest.raises(ValueError, match="require a position sizer"):
        replay()
    for lot_size in (None, 0, True, 2.0):
        with pytest.raises(ValueError, match="trading unit"):
            replay(sizer=WholeLots(), lot_size=lot_size)
    with pytest.raises(ValueError, match="cannot also use"):
        replay(sizer=WholeLots(), lot_size=1, on_opportunity=lambda context: 1.0)
    assert host._session_counter.calls == calls
    assert host._date is None


def test_funded_negative_weight_is_refused_before_any_order():
    host = funded_engine(100)
    funded_day(host, 2, 10, 1.0)
    funded_day(host, 3, 10, 0.6)
    calls = host._session_counter.calls
    with pytest.raises(ValueError, match="long targets only"):
        funded_day(host, 4, 12, -1.0, finalize=True)
    assert host._session_counter.calls == calls


@pytest.mark.parametrize(
    ("capital", "price", "weight", "bp", "units"),
    [(100.01, 100, 1.0, 1, 1), (0.3, 0.1, 1.0, 0, 3)],
)
def test_funded_exact_fee_boundary_allows_the_last_unit(capital, price, weight, bp, units):
    host = funded_engine(capital, commission_bp=bp)
    first = funded_day(host, 2, price, weight)
    assert first.available_cash == 0
    last = funded_day(host, 3, price, weight, finalize=True)
    assert last.available_cash == 0
    assert last.positions[0].quantity == units


def test_funded_trims_the_increment_to_the_declared_unit_in_upstream_order():
    # Rank order is the opportunity order even when the codes sort the other
    # way. A fee-blind sizer asks for 50 lots each; the account reserves the
    # fee-inclusive cost of the first rank before trimming the second.
    host = funded_engine(100_000, commission_bp=5)
    first, second = "SSE.512100", "SSE.510050"
    marks = {
        symbol: engine_bar(2, "15:00", symbol, 10).model_copy(update={"volume": 1_000_000})
        for symbol in (first, second)
    }
    result = host.replay_batch_day(
        trading_date=marks[first].trading_date,
        settlement_timestamp=marks[first].timestamp,
        settlement_price={first: 10, second: 10},
        margin_rates={first: 0, second: 0},
        opportunities=[
            (first, 0.5, {first}, {first: marks[first]}),
            (second, 0.5, {second}, {second: marks[second]}),
        ],
        contract_bars=[marks],
        next_open=False,
        next_close=True,
        funded=True,
        sizer=FeeBlindLots(),
        lot_size=100,
    )
    assert [
        (a.symbol, a.requested_quantity, a.admitted_quantity, a.reason) for a in result.allocations
    ] == [
        (first, 5000, 5000, None),
        (second, 5000, 4900, "insufficient cash"),
    ]
    assert host.order_owner.reserved_cash() == 0
    assert result.available_cash == pytest.approx(950.5)
    assert [(f.symbol, f.fill_quantity) for f in result.fills] == [(first, 5000), (second, 4900)]


@pytest.mark.parametrize("held_order", [(A, B), (B, A)])
def test_funded_recheck_cancels_only_unaffordable_order(held_order):
    from types import SimpleNamespace

    from joseph_trading_gw_bar import BarGateway

    from joseph_mini.experimental.hard_risk import DefaultHardRiskPolicy
    from joseph_mini.trading.day_context import OrderAction
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    decision_day, trading_day = date(2025, 1, 2), date(2025, 1, 3)
    cancelled = []
    session = SimpleNamespace(cancel=cancelled.append)
    session.snapshot_estimates = BarGateway(
        object(), cost_inputs=Costs(multiplier=1), fill_timing="same_close"
    ).snapshot_estimates
    owner = MiniReferenceOrderOwner(session=session, hard_risk=DefaultHardRiskPolicy())
    orders = {}
    for symbol in (A, B):
        order = Order(
            order_id=f"{symbol}-buy",
            timestamp=datetime(2025, 1, 2, 15),
            symbol=symbol,
            side="BUY",
            offset="OPEN",
            order_type="MARKET",
            quantity=4,
        )
        owner._oms.submit(order)
        owner._oms.accept(order.order_id)
        owner._known_orders[order.order_id] = order
        owner._cash_holds[order.order_id] = 40.0
        orders[symbol] = order
    owner._held_orders = {
        orders[symbol].order_id: (
            orders[symbol],
            engine_bar(2, "15:00", symbol, 10),
            (decision_day, position),
        )
        for position, symbol in enumerate(held_order)
    }
    day = SimpleNamespace(
        trading_date=trading_day,
        ledger=SimpleNamespace(balance=lambda: 100.0),
        latest_bars={
            A: engine_bar(3, "15:00", A, 10),
            B: engine_bar(3, "15:00", B, 30),
        },
        multipliers={A: 1.0, B: 1.0},
        fill_rates={A: 0.0, B: 0.0},
        integer_lots=True,
        leverage_limit=None,
        margin_basis="gross",
        cost_inputs=Costs(multiplier=1),
        cost=lambda symbol, at: Costs(multiplier=1).cost(symbol, at.date(), at),
        actions=[],
    )
    owner._recheck_funded_orders(day)
    unaffordable, affordable = orders[B], orders[A]
    assert cancelled == [unaffordable.order_id]
    assert owner._cancel_reasons == {unaffordable.order_id: "insufficient cash at execution"}
    assert owner._cash_holds[affordable.order_id] == 40.0
    assert day.actions == [
        OrderAction(
            decision_day,
            day.latest_bars[B].timestamp,
            unaffordable.order_id,
            f"{decision_day.isoformat()}#{held_order.index(B)}",
            "cancel",
            "insufficient cash at execution",
            0.0,
            0.0,
        )
    ]


def test_funded_sale_checks_multiplier_before_submission():
    class NewMultiplier(Costs):
        def cost(self, symbol, trading_day, at):
            assert at.date() == trading_day
            return Costs(rate=0.01, multiplier=5 if trading_day.day == 4 else 1).cost(
                symbol, trading_day, at
            )

    host = funded_engine(100, NewMultiplier())
    funded_day(host, 2, 10, 0.5)
    assert funded_day(host, 3, 10, 0.5).positions[0].quantity == 5
    calls, reports = host._session_counter.calls, host._session_counter.reports_seen
    entries = host._ledger.entries()
    with pytest.raises(
        ValueError, match=r"multiplier conflict.*2025-01-04.*contract=1, execution-costs=5"
    ):
        funded_day(host, 4, 10, 0.0)
    assert (host._session_counter.calls, host._session_counter.reports_seen) == (calls, reports)
    assert host._ledger.entries() == entries
    assert host.order_owner.held_positions()[0].quantity == 5


def test_post_close_decision_at_settlement_tick_uses_settled_equity():
    host = gateway_engine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
        },
    )
    first = engine_bar(2, "15:00", SYMBOL, 100)
    seen = []
    host.replay_batch_day(
        trading_date=first.trading_date,
        opportunities=[(SYMBOL, 1, {SYMBOL}, {SYMBOL: first})],
        contract_bars=[{SYMBOL: first}],
        settlement_price={SYMBOL: 100},
        margin_rates={SYMBOL: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 17),
        next_open=False,
        next_close=True,
        decision_bars_to_feed=False,
        post_settlement_decision_times=[datetime(2025, 1, 2, 17)],
        post_settlement_resize_target=lambda index, symbol, quantity, active, pending, equity: (
            seen.append(equity) or quantity
        ),
    )
    assert seen == [1000]


def test_due_dividend_is_available_only_at_settlement():
    host = funded_engine(0)
    day = engine_bar(2, "10:00", ETF, 10).trading_date
    host._distributions = [(day, ETF, 10.0)]
    morning = engine_bar(2, "10:00", ETF, 10)
    close = engine_bar(2, "15:00", ETF, 10)
    result = host.replay_batch_day(
        trading_date=day,
        settlement_timestamp=close.timestamp,
        settlement_price={ETF: 10},
        margin_rates={ETF: 0},
        opportunities=[(ETF, 1, {ETF}, {ETF: morning}), (ETF, 1, {ETF}, {ETF: close})],
        contract_bars=[{ETF: morning}, {ETF: close}],
        next_open=False,
        funded=True,
        sizer=WholeLots(),
        lot_size=1,
    )
    assert [(f.timestamp, f.fill_quantity) for f in result.fills] == [(close.timestamp, 1)]
    assert result.cash == 0


@pytest.mark.parametrize("payment", [date(2025, 1, 1), date(2025, 1, 2)])
def test_due_dividend_is_booked_without_market_events(payment):
    host = funded_engine(0)
    close = engine_bar(2, "15:00", ETF, 10)
    host._distributions = [(payment, ETF, 10.0)]
    result = host.replay_batch_day(
        trading_date=close.trading_date,
        settlement_timestamp=close.timestamp,
        settlement_price={},
        margin_rates={},
        opportunities=[],
        contract_bars=[],
        next_open=False,
        funded=True,
        sizer=WholeLots(),
        lot_size=1,
    )
    assert result.cash == 10
    assert [
        (entry.timestamp, entry.amount)
        for entry in result.entries
        if entry.entry_type == "DIVIDEND"
    ] == [(close.timestamp, 10)]


def test_holiday_dividend_is_available_at_next_session_open():
    host = funded_engine(0)
    morning = engine_bar(6, "10:00", ETF, 10)
    close = engine_bar(6, "15:00", ETF, 10)
    host._distributions = [(date(2025, 1, 4), ETF, 10.0)]
    result = host.replay_batch_day(
        trading_date=morning.trading_date,
        settlement_timestamp=close.timestamp,
        settlement_price={ETF: 10},
        margin_rates={ETF: 0},
        opportunities=[(ETF, 1, {ETF}, {ETF: morning})],
        contract_bars=[{ETF: morning}, {ETF: close}],
        next_open=False,
        funded=True,
        sizer=WholeLots(),
        lot_size=1,
    )
    assert [(f.timestamp, f.fill_quantity) for f in result.fills] == [(morning.timestamp, 1)]
    assert len([entry for entry in result.entries if entry.entry_type == "DIVIDEND"]) == 1
    assert not host._distributions
