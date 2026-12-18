from datetime import date, datetime

import pytest
from cost_stub import Costs
from gateway_stub import gateway_engine
from test_margin_release_points import A, B, engine_bar, engine_day

from joseph_mini.trading.models import Bar, Order

DAY = date(2025, 1, 2)
STAMP = datetime(2025, 1, 2, 10)
END = datetime(2025, 1, 2, 15)
SYMBOL = "CFFEX.IF2503"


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
        gateway_inputs={"participation": 0.5},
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
        gateway_inputs={"bar_class": "daily", "participation": 1, **settings},
    )


def funded_day(host, day, price, target, *, volume=1000, finalize=False):
    mark = engine_bar(day, "15:00", ETF, price).model_copy(update={"volume": volume})
    return host.replay_batch_day(
        trading_date=mark.trading_date,
        settlement_timestamp=mark.timestamp,
        settlement_price={ETF: price},
        margin_rates={ETF: 0},
        opportunities=[(ETF, target, {ETF}, {ETF: mark})],
        contract_bars=[{ETF: mark}],
        next_open=False,
        next_close=True,
        funded=True,
        finalize=finalize,
    )


def test_funded_shares_reserve_principal_and_per_order_fee_without_margin():
    host = funded_engine(100, commission_bp=10)
    order_day = funded_day(host, 2, 10, 10.2)
    assert order_day.allocations[0].admitted_quantity == 9
    assert order_day.fills == ()
    assert order_day.account_margin == 0
    assert host.order_owner.reserved_cash() == 90.09
    assert order_day.available_cash == pytest.approx(9.91)
    assert host.order_owner.snapshot().margins[0].margin_max == 0
    fill_day = funded_day(host, 3, 10, 9)
    assert [(f.fill_quantity, f.fee) for f in fill_day.fills] == [(9, 0.09)]
    assert fill_day.capital == pytest.approx(99.91)
    assert fill_day.available_cash == pytest.approx(9.91)
    assert host.order_owner.reserved_cash() == 0


def test_funded_gap_cancels_before_matching_and_releases_the_hold():
    host = funded_engine(100)
    first = funded_day(host, 2, 10, 10)
    assert first.available_cash == 0
    second = funded_day(host, 3, 12, 8)
    assert second.fills == ()
    assert [o.status for o in second.orders] == ["CANCELLED"]
    assert second.orders[0].reason == "insufficient cash at execution"
    assert second.actions[0].required_margin == second.actions[0].available_margin == 0
    assert second.available_cash == 4
    final = funded_day(host, 4, 12, 8, finalize=True)
    assert [(f.fill_quantity, f.fill_price) for f in final.fills] == [(8, 12)]
    assert final.available_cash == 4
    assert final.account_margin == 0


def test_funded_rechecks_execution_day_fees_even_when_price_is_flat():
    class ChangingCosts(Costs):
        def cost(self, symbol, trading_day, at):
            assert at.date() == trading_day
            return Costs(multiplier=1, fixed_per_lot=1 if trading_day.day == 3 else 0).cost(
                symbol, trading_day, at
            )

    host = funded_engine(100, ChangingCosts())
    funded_day(host, 2, 10, 10)
    result = funded_day(host, 3, 10, 0, finalize=True)
    assert not result.fills and not result.positions
    assert result.orders[0].status == "CANCELLED"
    assert result.available_cash == result.capital == 100


def test_funded_partial_purchase_releases_residual_and_never_shorts():
    host = funded_engine(100)
    funded_day(host, 2, 10, 10)
    partial = funded_day(host, 3, 10, 0, volume=4)
    assert partial.positions[0].quantity == 4
    assert host.order_owner.reserved_cash() == 0
    assert partial.available_cash == 60
    sold = funded_day(host, 4, 12, -1, finalize=True)
    assert [(f.side, f.fill_quantity) for f in sold.fills] == [("SELL", 4)]
    assert not sold.positions and sold.available_cash == sold.capital == 108
    assert sold.allocations[0].admitted_quantity is None


@pytest.mark.parametrize(
    ("capital", "price", "quantity", "bp"), [(100.01, 100, 1, 1), (0.3, 0.1, 3, 0)]
)
def test_funded_exact_fee_boundary_allows_the_last_share(capital, price, quantity, bp):
    host = funded_engine(capital, commission_bp=bp)
    first = funded_day(host, 2, price, quantity)
    assert first.available_cash == 0
    last = funded_day(host, 3, price, quantity, finalize=True)
    assert last.available_cash == 0
    assert last.positions[0].quantity == quantity


@pytest.mark.parametrize("commission_bp", [None, 0])
@pytest.mark.parametrize("at_submission", [False, True])
def test_funded_sale_checks_multiplier_before_submission_and_before_matching(
    commission_bp, at_submission
):
    class NewMultiplier(Costs):
        def cost(self, symbol, trading_day, at):
            assert at.date() == trading_day
            return Costs(rate=0.01, multiplier=5 if trading_day.day == 4 else 1).cost(
                symbol, trading_day, at
            )

    host = funded_engine(100, NewMultiplier(), commission_bp=commission_bp)
    funded_day(host, 2, 10, 5)
    bought = funded_day(host, 3, 10, 5 if at_submission else 0)
    assert bought.positions[0].quantity == 5
    assert host._session_counter.calls == (1 if at_submission else 2)
    calls, reports = host._session_counter.calls, host._session_counter.reports_seen
    entries = host._ledger.entries()
    with pytest.raises(
        ValueError, match=r"multiplier conflict.*2025-01-04.*contract=1, execution-costs=5"
    ):
        funded_day(host, 4, 10, 0)
    assert (host._session_counter.calls, host._session_counter.reports_seen) == (calls, reports)
    assert host._ledger.entries() == entries
    assert host.order_owner.held_positions()[0].quantity == 5
