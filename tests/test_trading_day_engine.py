from datetime import date, datetime

import joseph_trading_gw
import pytest
from cost_stub import Costs, SymbolCosts
from gateway_stub import gateway_engine as TradingDayEngine
from gateway_stub import gateway_replay as replay_day

from joseph_mini.trading import day_engine
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.models import Bar, Fill, Order

DAY = date(2025, 1, 2)
SYMBOL = "CFFEX.IF2503"


def bar(price: float, hour: int = 10) -> Bar:
    return Bar(
        timestamp=datetime(2025, 1, 2, hour),
        open_time=datetime(2025, 1, 2, hour - 1),
        trading_date=DAY,
        symbol=SYMBOL,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=10,
    )


def order(id_: str, side: str, offset: str, hour: int = 10) -> Order:
    return Order(
        order_id=id_,
        timestamp=datetime(2025, 1, 2, hour),
        symbol=SYMBOL,
        side=side,
        offset=offset,
        quantity=1,
    )


def carried_state(engine):
    return (
        engine._positions.get_all_positions(),
        None if engine._ledger is None else engine._ledger.entries(),
        engine.order_owner._oms._orders.copy(),
        engine.order_owner._oms._fills.copy(),
        engine.order_owner._reserved_margins.copy(),
        engine.order_owner._held_orders.copy(),
        engine.order_owner._known_orders.copy(),
    )


def test_intraday_targets_multiple_products_and_roll() -> None:
    other, new = "CFFEX.IH2503", "CFFEX.IF2506"
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar(100)}),
            (other, -1, {other}, {other: bar(200, 11).model_copy(update={"symbol": other})}),
            (
                new,
                1,
                {SYMBOL, new},
                {
                    SYMBOL: bar(110, 12),
                    new: bar(120, 12).model_copy(update={"symbol": new}),
                },
            ),
            (other, 0, {other}, {other: bar(190, 13).model_copy(update={"symbol": other})}),
        ],
        settlement_price={SYMBOL: 110, new: 125, other: 190},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1, new: 0.1, other: 0.1},
    )
    assert [(f.symbol, f.side, f.offset) for f in result.fills] == [
        (SYMBOL, "BUY", "OPEN"),
        (other, "SELL", "OPEN"),
        (SYMBOL, "SELL", "CLOSE"),
        (new, "BUY", "OPEN"),
        (other, "BUY", "CLOSE"),
    ]
    assert [(p.symbol, p.quantity) for p in result.positions] == [(new, 1)]
    assert result.capital == 10250
    assert result.settlement_pnl == 50


def test_intraday_missing_bar_rolls_back_fills_and_date() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    other = "CFFEX.IH2503"
    kwargs = {
        "trading_date": DAY,
        "settlement_price": {SYMBOL: 100, other: 200},
        "settlement_timestamp": datetime(2025, 1, 2, 15),
        "margin_rates": {SYMBOL: 0.1, other: 0.1},
    }
    first = (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar(100)})
    with pytest.raises(ValueError, match="missing bar"):
        engine.replay_target_day(**kwargs, opportunities=[first, (other, 1, {other}, {})])
    result = engine.replay_target_day(
        **kwargs,
        opportunities=[
            first,
            (other, 1, {other}, {other: bar(200, 11).model_copy(update={"symbol": other})}),
        ],
    )
    assert len(result.fills) == 2
    assert result.capital == 10000


def test_empty_bars_with_unmet_target_fails_explicitly() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    with pytest.raises(ValueError, match="missing bar"):
        engine.replay_target_day(
            trading_date=DAY,
            symbol=SYMBOL,
            target_quantity=1,
            managed_symbols={SYMBOL},
            bars=[],
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.1},
        )


def test_flat_zero_target_without_bars_is_rejected_without_committing_day() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    kwargs = {
        "trading_date": DAY,
        "symbol": SYMBOL,
        "target_quantity": 0,
        "managed_symbols": {SYMBOL},
        "settlement_price": 100,
        "settlement_timestamp": datetime(2025, 1, 2, 15),
        "margin_rates": {SYMBOL: 0.1},
    }
    with pytest.raises(ValueError, match="at least one event or carried position"):
        engine.replay_target_day(**kwargs, bars=[])
    result = engine.replay_target_day(**kwargs, bars=[{SYMBOL: bar(100)}])
    assert result.orders == result.fills == result.positions == ()
    assert result.capital == 10000


def test_partial_target_fill_fails_closed_and_rolls_back() -> None:
    economics = {
        "initial_capital": 10000,
        "multiplier": 10,
        "margin_rate": 0.1,
        "cost_inputs": Costs(fixed_per_lot=2),
    }
    feed = GatewayFeed()
    limited = day_engine.TradingDayEngine(
        **economics,
        gateway=joseph_trading_gw.open_session(
            "NaiveBarGateway",
            feed=feed,
            participation=0.1,
            cost_inputs=economics["cost_inputs"],
            fill_timing="same_close",
        ),
        feed=feed,
    )
    engine = TradingDayEngine(**economics)
    kwargs = {
        "trading_date": DAY,
        "symbol": SYMBOL,
        "target_quantity": 2,
        "managed_symbols": {SYMBOL},
        "bars": [{SYMBOL: bar(100)}],
        "settlement_price": 100,
        "settlement_timestamp": datetime(2025, 1, 2, 15),
        "margin_rates": {SYMBOL: 0.1},
    }
    with pytest.raises(ValueError, match="partial"):
        limited.replay_target_day(**kwargs)
    result = engine.replay_target_day(**kwargs)
    assert len(result.orders) == len(result.fills) == 1
    assert result.orders[0].status == "FILLED"
    assert result.positions[0].quantity == 2
    assert result.capital == 9996


def test_target_settlement_failure_after_fill_rolls_back_day() -> None:
    engine = TradingDayEngine(
        initial_capital=150,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=2),
    )
    kwargs = {
        "trading_date": DAY,
        "symbol": SYMBOL,
        "target_quantity": 1,
        "managed_symbols": {SYMBOL},
        "bars": [{SYMBOL: bar(100)}],
        "settlement_price": 100,
        "settlement_timestamp": datetime(2025, 1, 2, 15),
    }
    before = carried_state(engine)
    with pytest.raises(ValueError, match="deficit"):
        engine.replay_target_day(**kwargs, margin_rates={SYMBOL: 0.2})
    assert carried_state(engine) == before
    with pytest.raises(ValueError, match="open a new engine"):
        engine.replay_target_day(**kwargs, margin_rates={SYMBOL: 0.1})
    fresh = TradingDayEngine(
        initial_capital=150,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=2),
    )
    result = fresh.replay_target_day(**kwargs, margin_rates={SYMBOL: 0.1})
    assert len(result.orders) == len(result.fills) == 1
    assert result.positions[0].quantity == 1
    assert result.capital == 148
    assert len(result.entries) == 2


def test_target_reversal_replans_after_close() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    engine.replay_day(
        trading_date=DAY,
        events=[(order("initial", "BUY", "OPEN"), bar(100))],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    timestamp = datetime(2025, 1, 3, 10)
    current = bar(110).model_copy(update={"timestamp": timestamp, "trading_date": date(2025, 1, 3)})
    result = engine.replay_target_day(
        trading_date=date(2025, 1, 3),
        symbol=SYMBOL,
        target_quantity=-1,
        managed_symbols={SYMBOL},
        bars=[{SYMBOL: current}],
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 3, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [(f.side, f.offset) for f in result.fills] == [("SELL", "CLOSE"), ("SELL", "OPEN")]
    assert [(p.direction, p.quantity) for p in result.positions] == [("SHORT", 1)]


@pytest.mark.parametrize("blocked", [False, True])
def test_target_roll_uses_old_bar_and_stops_on_unfilled_close(blocked: bool) -> None:
    new = "CFFEX.IF2506"
    unrelated = "CFFEX.IH2503"
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    engine.replay_day(
        trading_date=DAY,
        events=[
            (order("old", "BUY", "OPEN"), bar(100)),
            (
                order("other", "BUY", "OPEN", 11).model_copy(update={"symbol": unrelated}),
                bar(200, 11).model_copy(update={"symbol": unrelated}),
            ),
        ],
        settlement_price={SYMBOL: 100, unrelated: 200},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1, unrelated: 0.1},
    )
    timestamp = datetime(2025, 1, 3, 10)
    old_bar = bar(110).model_copy(
        update={
            "timestamp": timestamp,
            "trading_date": date(2025, 1, 3),
            "limit_down": 110 if blocked else None,
        }
    )
    new_bar = old_bar.model_copy(update={"symbol": new, "close": 120, "limit_down": None})
    kwargs = {
        "trading_date": date(2025, 1, 3),
        "symbol": new,
        "target_quantity": 1,
        "managed_symbols": {SYMBOL, new},
        "settlement_price": {SYMBOL: 110, new: 120, unrelated: 200},
        "settlement_timestamp": datetime(2025, 1, 3, 15),
        "margin_rates": {SYMBOL: 0.1, new: 0.1, unrelated: 0.1},
    }
    with pytest.raises(ValueError, match="missing bar"):
        engine.replay_target_day(**kwargs, bars=[{new: new_bar}])
    result = engine.replay_target_day(**kwargs, bars=[{SYMBOL: old_bar, new: new_bar}])
    if blocked:
        assert [s.status for s in result.orders] == ["CANCELLED"]
        assert result.fills == ()
        assert {p.symbol for p in result.positions} == {SYMBOL, unrelated}
    else:
        assert [(f.symbol, f.offset, f.fill_price) for f in result.fills] == [
            (SYMBOL, "CLOSE", 110),
            (new, "OPEN", 120),
        ]
        assert {p.symbol for p in result.positions} == {new, unrelated}


def test_target_rejected_open_does_not_retry_forever(monkeypatch: pytest.MonkeyPatch) -> None:
    from joseph_mini.experimental.hard_risk import MarginCheckResult, SimpleMarginChecker

    monkeypatch.setattr(
        SimpleMarginChecker,
        "check_margin",
        lambda *args, **kwargs: MarginCheckResult(False, 100, 0, "rejected"),
    )
    engine = TradingDayEngine(
        initial_capital=50,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    result = engine.replay_target_day(
        trading_date=DAY,
        symbol=SYMBOL,
        target_quantity=1,
        managed_symbols={SYMBOL},
        bars=[{SYMBOL: bar(100)}],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["REJECTED"]
    assert result.positions == result.fills == ()


def test_target_insufficient_capital_admits_fractional_open() -> None:
    engine = TradingDayEngine(
        initial_capital=50,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    result = engine.replay_target_day(
        trading_date=DAY,
        symbol=SYMBOL,
        target_quantity=1,
        managed_symbols={SYMBOL},
        bars=[{SYMBOL: bar(100)}],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED"]
    assert result.fills[0].fill_quantity == pytest.approx(0.5)


@pytest.mark.parametrize("capital, status", [(100, "REJECTED"), (110, "FILLED")])
def test_replay_open_reserves_commission_before_admission(capital: float, status: str) -> None:
    result = replay_day(
        trading_date=DAY,
        events=[(order("fee", "BUY", "OPEN"), bar(100))],
        initial_capital=capital,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.01),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == status
    assert len(result.fills) == (status == "FILLED")
    assert result.capital == (100 if status == "FILLED" else capital)
    assert result.account_margin == (100 if status == "FILLED" else 0)


def test_target_open_still_allocates_after_reserving_commission() -> None:
    engine = TradingDayEngine(
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.01),
    )
    result = engine.replay_target_day(
        trading_date=DAY,
        symbol=SYMBOL,
        target_quantity=1,
        managed_symbols={SYMBOL},
        bars=[{SYMBOL: bar(100)}],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == "FILLED"
    assert result.fills[0].fill_quantity == pytest.approx(10 / 11)
    assert result.fills[0].fee == 9.09
    assert [
        entry.amount for entry in engine._ledger.entries() if entry.entry_type.value == "COMMISSION"
    ] == [-9.09]
    assert result.capital == pytest.approx(90.91)
    assert result.account_margin == pytest.approx(1000 / 11)


def test_replay_books_fills_and_settlement() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("a", "BUY", "OPEN"), bar(100)),
            (order("b", "SELL", "CLOSE_TODAY", 11), bar(110, 11)),
            (order("c", "BUY", "OPEN", 12), bar(120, 12)),
        ],
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.01),
        settlement_price=125,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "FILLED", "FILLED"]
    assert [f.fill_price for f in result.fills] == [100, 110, 120]
    assert result.capital == pytest.approx(10117)
    assert result.settlement_pnl == 50
    assert result.positions[0].avg_price == 125
    assert result.positions[0].yd_quantity == 1


def test_rejects_limit_order_and_wrong_trading_day() -> None:
    kwargs = {
        "trading_date": DAY,
        "initial_capital": 10000,
        "multiplier": 10,
        "margin_rate": 0.1,
        "cost_inputs": Costs(rate=0),
        "settlement_price": 100,
        "settlement_timestamp": datetime(2025, 1, 2, 15),
        "margin_rates": {SYMBOL: 0.1},
    }
    limit = order("a", "BUY", "OPEN").model_copy(update={"order_type": "LIMIT", "price": 90})
    with pytest.raises(ValueError):
        replay_day(events=[(limit, bar(100))], **kwargs)
    with pytest.raises(ValueError):
        replay_day(
            events=[
                (
                    order("a", "BUY", "OPEN"),
                    bar(100).model_copy(update={"trading_date": date(2025, 1, 3)}),
                )
            ],
            **kwargs,
        )


def test_rejects_unmatched_symbol_and_invalid_close() -> None:
    kwargs = {
        "trading_date": DAY,
        "initial_capital": 10000,
        "multiplier": 10,
        "margin_rate": 0.1,
        "cost_inputs": Costs(rate=0),
        "settlement_price": 100,
        "settlement_timestamp": datetime(2025, 1, 2, 15),
        "margin_rates": {SYMBOL: 0.1},
    }
    with pytest.raises(ValueError):
        replay_day(
            events=[
                (order("a", "BUY", "OPEN"), bar(100).model_copy(update={"symbol": "CFFEX.IH2503"}))
            ],
            **kwargs,
        )
    with pytest.raises(ValueError):
        replay_day(events=[(order("a", "SELL", "CLOSE"), bar(100))], **kwargs)


def test_unfilled_limit_up_order_is_cancelled() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100).model_copy(update={"limit_up": 100}))],
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == "CANCELLED"
    assert result.fills == ()
    assert result.capital == 10000
    assert result.positions == ()


def test_two_days_carry_positions_and_ledger() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    first = engine.replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    next_day = date(2025, 1, 3)
    next_time = datetime(2025, 1, 3, 10)
    close = order("b", "SELL", "CLOSE_YESTERDAY").model_copy(update={"timestamp": next_time})
    next_bar = bar(120).model_copy(update={"timestamp": next_time, "trading_date": next_day})
    second = engine.replay_day(
        trading_date=next_day,
        events=[(close, next_bar)],
        settlement_price=120,
        settlement_timestamp=datetime(2025, 1, 3, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert first.capital == 10100
    assert first.positions[0].yd_quantity == 1
    assert second.capital == 10200
    assert second.positions == ()
    assert second.entries[: len(first.entries)] == first.entries
    assert len({entry.entry_id for entry in second.entries}) == len(second.entries)
    assert first.positions[0].quantity == 1


def test_no_event_day_settles_carried_position_and_can_close_next_day() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    first = engine.replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    kwargs = {
        "trading_date": date(2025, 1, 3),
        "events": [],
        "settlement_price": 120,
        "settlement_timestamp": datetime(2025, 1, 3, 15),
    }
    with pytest.raises(ValueError):
        engine.replay_day(**kwargs, margin_rates={})
    with pytest.raises(ValueError):
        engine.replay_day(
            **{**kwargs, "settlement_timestamp": datetime(2025, 1, 2, 14)},
            margin_rates={SYMBOL: 0.2},
        )
    second = engine.replay_day(**kwargs, margin_rates={SYMBOL: 0.2})
    assert second.orders == second.fills == ()
    assert second.settlement_pnl == 100
    assert second.capital == 10200
    assert second.account_margin == 240
    assert second.positions[0].avg_price == 120
    assert second.positions[0].td_quantity == 0
    assert second.positions[0].yd_quantity == 1
    assert second.entries[: len(first.entries)] == first.entries
    assert second.entries[-1].amount == 100
    time = datetime(2025, 1, 4, 10)
    close = order("b", "SELL", "CLOSE_YESTERDAY").model_copy(update={"timestamp": time})
    next_bar = bar(130).model_copy(update={"timestamp": time, "trading_date": date(2025, 1, 4)})
    third = engine.replay_day(
        trading_date=date(2025, 1, 4),
        events=[(close, next_bar)],
        settlement_price=130,
        settlement_timestamp=datetime(2025, 1, 4, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert third.capital == 10300
    assert third.positions == ()
    assert third.entries[: len(second.entries)] == second.entries


@pytest.mark.parametrize("invalid", [True, False, {SYMBOL: True}, {SYMBOL: False}])
def test_boolean_settlement_cannot_reprice_carried_positions(invalid):
    engine = TradingDayEngine(
        initial_capital=10000, multiplier=10, margin_rate=0.1, cost_inputs=Costs(rate=0)
    )
    engine.replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    before = carried_state(engine)
    with pytest.raises(ValueError, match="valid settlement price"):
        engine.replay_day(
            trading_date=date(2025, 1, 3),
            events=[],
            settlement_price=invalid,
            settlement_timestamp=datetime(2025, 1, 3, 15),
            margin_rates={SYMBOL: 0.2},
        )
    assert carried_state(engine) == before


def test_failed_day_does_not_change_carried_state() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    first = engine.replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    next_day = date(2025, 1, 3)
    next_time = datetime(2025, 1, 3, 10)
    next_bar = bar(120).model_copy(update={"timestamp": next_time, "trading_date": next_day})
    bad_close = order("b", "SELL", "CLOSE_TODAY").model_copy(update={"timestamp": next_time})
    before = carried_state(engine)
    with pytest.raises(ValueError):
        engine.replay_day(
            trading_date=next_day,
            events=[(bad_close, next_bar)],
            settlement_price=120,
            settlement_timestamp=datetime(2025, 1, 3, 15),
            margin_rates={SYMBOL: 0.1},
        )
    assert carried_state(engine) == before
    good_close = bad_close.model_copy(update={"offset": "CLOSE_YESTERDAY"})
    short_open = order("c", "SELL", "OPEN").model_copy(update={"timestamp": next_time})
    with pytest.raises(ValueError, match="deficit"):
        engine.replay_day(
            trading_date=next_day,
            events=[(good_close, next_bar), (short_open, next_bar)],
            settlement_price=2000,
            settlement_timestamp=datetime(2025, 1, 3, 15),
            margin_rates={SYMBOL: 0.1},
        )
    assert carried_state(engine) == before
    with pytest.raises(ValueError, match="open a new engine"):
        engine.replay_day(
            trading_date=next_day,
            events=[(good_close, next_bar)],
            settlement_price=120,
            settlement_timestamp=datetime(2025, 1, 3, 15),
            margin_rates={SYMBOL: 0.1},
        )
    fresh = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    fresh.replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    second = fresh.replay_day(
        trading_date=next_day,
        events=[(good_close, next_bar)],
        settlement_price=120,
        settlement_timestamp=datetime(2025, 1, 3, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert second.capital == 10200
    assert second.entries[: len(first.entries)] == first.entries


def test_rejects_replayed_day_and_changed_symbol() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    kwargs = {
        "trading_date": DAY,
        "events": [(order("a", "BUY", "OPEN"), bar(100))],
        "settlement_price": 110,
        "settlement_timestamp": datetime(2025, 1, 2, 15),
        "margin_rates": {SYMBOL: 0.1},
    }
    engine.replay_day(**kwargs)
    with pytest.raises(ValueError):
        engine.replay_day(**kwargs)
    next_time = datetime(2025, 1, 3, 10)
    other_order = order("b", "BUY", "OPEN").model_copy(
        update={"timestamp": next_time, "symbol": "CFFEX.IH2503"}
    )
    other_bar = bar(100).model_copy(
        update={"timestamp": next_time, "trading_date": date(2025, 1, 3), "symbol": "CFFEX.IH2503"}
    )
    with pytest.raises(ValueError):
        engine.replay_day(
            trading_date=date(2025, 1, 3),
            events=[(other_order, other_bar)],
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 3, 15),
            margin_rates={SYMBOL: 0.1},
        )


def test_rejects_order_id_reused_on_later_day() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    engine.replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    next_time = datetime(2025, 1, 3, 10)
    next_order = order("a", "SELL", "CLOSE_YESTERDAY").model_copy(update={"timestamp": next_time})
    next_bar = bar(120).model_copy(
        update={"timestamp": next_time, "trading_date": date(2025, 1, 3)}
    )
    with pytest.raises(ValueError, match="order id"):
        engine.replay_day(
            trading_date=date(2025, 1, 3),
            events=[(next_order, next_bar)],
            settlement_price=120,
            settlement_timestamp=datetime(2025, 1, 3, 15),
            margin_rates={SYMBOL: 0.1},
        )


def test_settlement_margin_revalues_hedged_legs_across_days() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    first = engine.replay_day(
        trading_date=DAY,
        events=[
            (order("long", "BUY", "OPEN"), bar(100)),
            (order("short", "SELL", "OPEN", 11), bar(100, 11)),
        ],
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.2},
    )
    assert [p.margin for p in first.positions] == [220, 220]
    assert first.account_margin == 220
    next_time = datetime(2025, 1, 3, 10)
    next_day = date(2025, 1, 3)
    close = order("close", "BUY", "CLOSE_YESTERDAY").model_copy(update={"timestamp": next_time})
    next_bar = bar(120).model_copy(update={"timestamp": next_time, "trading_date": next_day})
    second = engine.replay_day(
        trading_date=next_day,
        events=[(close, next_bar)],
        settlement_price=120,
        settlement_timestamp=datetime(2025, 1, 3, 15),
        margin_rates={SYMBOL: 0.15},
    )
    assert [p.margin for p in second.positions] == [180]
    assert second.account_margin == 180
    assert first.account_margin == 220


@pytest.mark.parametrize("rates", [None, {}, {SYMBOL: 0}, {SYMBOL: 1.1}, {SYMBOL: float("nan")}])
def test_rejects_missing_or_invalid_settlement_rate_without_committing_day(rates: object) -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    kwargs = {
        "trading_date": DAY,
        "events": [(order("a", "BUY", "OPEN"), bar(100))],
        "settlement_price": 110,
        "settlement_timestamp": datetime(2025, 1, 2, 15),
    }
    with pytest.raises(ValueError):
        engine.replay_day(**kwargs, margin_rates=rates)
    result = engine.replay_day(**kwargs, margin_rates={SYMBOL: 0.2})
    assert result.account_margin == 220


def test_rejects_unqualified_symbol_even_when_no_fill() -> None:
    symbol = "CFFEX.T2503"
    other_order = order("a", "BUY", "OPEN").model_copy(update={"symbol": symbol})
    other_bar = bar(100).model_copy(update={"symbol": symbol, "limit_up": 100})
    with pytest.raises(ValueError):
        replay_day(
            trading_date=DAY,
            events=[(other_order, other_bar)],
            initial_capital=10000,
            multiplier=10,
            margin_rate=0.1,
            cost_inputs=Costs(rate=0),
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={symbol: 0.1},
        )


def test_multi_contract_settlement_uses_account_larger_side_across_days() -> None:
    other = "CFFEX.IH2503"
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    short = order("short", "SELL", "OPEN", 11).model_copy(update={"symbol": other})
    short_bar = bar(200, 11).model_copy(update={"symbol": other})
    first = engine.replay_day(
        trading_date=DAY,
        events=[(order("long", "BUY", "OPEN"), bar(100)), (short, short_bar)],
        settlement_price={SYMBOL: 110, other: 190},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1, other: 0.2},
    )
    assert first.capital == 10200
    assert first.account_margin == 380
    assert {p.symbol: p.margin for p in first.positions} == {SYMBOL: 110, other: 380}
    time = datetime(2025, 1, 3, 10)
    close = order("close", "BUY", "CLOSE_YESTERDAY").model_copy(
        update={"symbol": other, "timestamp": time}
    )
    next_bar = bar(180).model_copy(
        update={"symbol": other, "timestamp": time, "trading_date": date(2025, 1, 3)}
    )
    kwargs = {
        "trading_date": date(2025, 1, 3),
        "events": [(close, next_bar)],
        "settlement_timestamp": datetime(2025, 1, 3, 15),
    }
    with pytest.raises(ValueError):
        engine.replay_day(**kwargs, settlement_price={other: 180}, margin_rates={other: 0.1})
    second = engine.replay_day(
        **kwargs,
        settlement_price={SYMBOL: 120, other: 180},
        margin_rates={SYMBOL: 0.15, other: 0.1},
    )
    assert second.capital == 10400
    assert second.account_margin == 180
    assert [(p.symbol, p.avg_price) for p in second.positions] == [(SYMBOL, 120)]
    assert second.entries[: len(first.entries)] == first.entries


def test_multi_contract_rejects_scalar_settlement_price() -> None:
    other = "CFFEX.IH2503"
    with pytest.raises(ValueError):
        replay_day(
            trading_date=DAY,
            events=[
                (order("a", "BUY", "OPEN"), bar(100)),
                (
                    order("b", "SELL", "OPEN", 11).model_copy(update={"symbol": other}),
                    bar(200, 11).model_copy(update={"symbol": other}),
                ),
            ],
            initial_capital=10000,
            multiplier=10,
            margin_rate=0.1,
            cost_inputs=Costs(rate=0),
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.1, other: 0.2},
        )


def test_insufficient_open_is_rejected_without_fill_or_accounting() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        initial_capital=50,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == "REJECTED"
    assert result.orders[0].reason
    assert result.fills == result.positions == ()
    assert result.capital == 50
    assert len(result.entries) == 1


def test_larger_side_admission_uses_held_margin_and_books_fees_only_on_fill() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("long", "BUY", "OPEN"), bar(100)),
            (order("hedge", "SELL", "OPEN", 11), bar(100, 11)),
            (order("extra", "SELL", "OPEN", 12), bar(100, 12)),
        ],
        initial_capital=110,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=5),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "FILLED", "REJECTED"]
    assert [f.order_id for f in result.fills] == ["long", "hedge"]
    assert result.capital == 100
    assert result.account_margin == 100
    assert len(result.entries) == 3


def test_open_uses_current_physical_bar_close_not_settlement_price() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(120))],
        initial_capital=110,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == "REJECTED"
    assert result.fills == ()
    assert result.capital == 110


def test_settlement_can_still_detect_a_deficit_after_admission() -> None:
    with pytest.raises(ValueError, match="deficit"):
        replay_day(
            trading_date=DAY,
            events=[(order("a", "BUY", "OPEN"), bar(100))],
            initial_capital=100,
            multiplier=10,
            margin_rate=0.1,
            cost_inputs=Costs(rate=0),
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.2},
        )


def test_admission_reserves_fixed_opening_fee() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=5),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.09},
    )
    assert result.orders[0].status == "REJECTED"
    assert result.capital == 100
    assert result.account_margin == 0
    assert result.fills == ()


def test_cancelled_open_does_not_reserve_budget_for_next_order() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("blocked", "BUY", "OPEN"), bar(100).model_copy(update={"limit_up": 100})),
            (order("next", "BUY", "OPEN", 11), bar(100, 11)),
        ],
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["CANCELLED", "FILLED"]
    assert [f.order_id for f in result.fills] == ["next"]
    assert result.capital == 100


def test_close_realized_pnl_and_commission_change_later_admission_cash() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("first", "BUY", "OPEN"), bar(100)),
            (order("close", "SELL", "CLOSE_TODAY", 11), bar(90, 11)),
            (order("next", "BUY", "OPEN", 12), bar(100, 12)),
        ],
        initial_capital=210,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=10),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "FILLED", "REJECTED"]
    assert result.capital == 90
    assert [f.order_id for f in result.fills] == ["first", "close"]
    assert result.positions == ()


def test_hedge_on_another_contract_uses_account_larger_side() -> None:
    other = "CFFEX.IH2503"
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("long", "BUY", "OPEN"), bar(100)),
            (
                order("short", "SELL", "OPEN", 11).model_copy(update={"symbol": other}),
                bar(200, 11).model_copy(update={"symbol": other}),
            ),
        ],
        initial_capital=200,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price={SYMBOL: 100, other: 200},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1, other: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "FILLED"]
    assert result.account_margin == 200
    assert len(result.fills) == 2


def test_hedge_with_zero_incremental_margin_still_requires_fee() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("long", "BUY", "OPEN"), bar(100)),
            (order("short", "SELL", "OPEN", 11), bar(100, 11)),
        ],
        initial_capital=105,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=5),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.09},
    )
    assert [s.status for s in result.orders] == ["FILLED", "REJECTED"]
    assert [f.order_id for f in result.fills] == ["long"]
    assert result.capital == 100


def test_zero_admission_margin_rate_fails_closed() -> None:
    with pytest.raises(ValueError, match="positive finite economics"):
        replay_day(
            trading_date=DAY,
            events=[(order("a", "BUY", "OPEN"), bar(100))],
            initial_capital=100,
            multiplier=10,
            margin_rate=0,
            cost_inputs=Costs(rate=0),
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.1},
        )


def test_admission_does_not_include_unrealized_pnl_in_cash() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("first", "BUY", "OPEN"), bar(100)),
            (order("second", "BUY", "OPEN", 11), bar(110, 11)),
        ],
        initial_capital=200,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=110,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "REJECTED"]
    assert result.capital == 300
    assert [f.order_id for f in result.fills] == ["first"]


def test_open_admission_uses_fill_margin_rate_not_settlement_rate() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        initial_capital=150,
        multiplier=10,
        margin_rate=0.2,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == "REJECTED"
    assert result.fills == ()
    assert result.capital == 150


def test_rejected_open_does_not_consume_cash_for_later_order() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("too_large", "BUY", "OPEN").model_copy(update={"quantity": 2}), bar(100)),
            (order("fits", "BUY", "OPEN", 11), bar(100, 11)),
        ],
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["REJECTED", "FILLED"]
    assert [f.order_id for f in result.fills] == ["fits"]
    assert result.capital == 100
    assert len(result.entries) == 2


def test_admission_uses_position_margin_not_gross_market_value() -> None:
    engine = TradingDayEngine(
        initial_capital=200,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    engine.replay_day(
        trading_date=DAY,
        events=[(order("first", "BUY", "OPEN"), bar(100))],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.2},
    )
    timestamp = datetime(2025, 1, 3, 10)
    second = order("second", "BUY", "OPEN").model_copy(update={"timestamp": timestamp})
    next_bar = bar(100).model_copy(
        update={"timestamp": timestamp, "trading_date": date(2025, 1, 3)}
    )
    result = engine.replay_day(
        trading_date=date(2025, 1, 3),
        events=[(second, next_bar)],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 3, 15),
        margin_rates={SYMBOL: 0.2},
    )
    assert result.orders[0].status == "REJECTED"
    assert result.fills == ()
    assert result.account_margin == 200


def test_rejected_open_does_not_prevent_subsequent_close() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("first", "BUY", "OPEN"), bar(100)),
            (order("rejected", "BUY", "OPEN", 11), bar(100, 11)),
            (order("close", "SELL", "CLOSE_TODAY", 12), bar(100, 12)),
        ],
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "REJECTED", "FILLED"]
    assert result.positions == ()
    assert [f.order_id for f in result.fills] == ["first", "close"]


def test_new_open_admission_equality_is_allowed() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == "FILLED"
    assert result.account_margin == 100
    assert len(result.fills) == 1


def test_admission_uses_per_contract_multiplier() -> None:
    other = "CFFEX.IH2503"
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("long", "BUY", "OPEN"), bar(100)),
            (
                order("second", "BUY", "OPEN", 11).model_copy(update={"symbol": other}),
                bar(100, 11).model_copy(update={"symbol": other}),
            ),
        ],
        initial_capital=250,
        multiplier={SYMBOL: 10, other: 20},
        margin_rate=0.1,
        cost_inputs=Costs(rate=0, multiplier={SYMBOL: 10, other: 20}),
        settlement_price={SYMBOL: 100, other: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1, other: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "REJECTED"]
    assert [f.order_id for f in result.fills] == ["long"]
    assert result.capital == 250


def test_invalid_open_is_not_silently_accepted_when_no_fill() -> None:
    with pytest.raises(ValueError, match="positive finite economics"):
        replay_day(
            trading_date=DAY,
            events=[(order("a", "BUY", "OPEN"), bar(100).model_copy(update={"limit_up": 100}))],
            initial_capital=100,
            multiplier=10,
            margin_rate=0,
            cost_inputs=Costs(rate=0),
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.1},
        )


def test_negative_ledger_balance_rejects_open_without_hiding_deficit() -> None:
    with pytest.raises(ValueError, match="deficit"):
        replay_day(
            trading_date=DAY,
            events=[
                (order("first", "BUY", "OPEN"), bar(100)),
                (order("close", "SELL", "CLOSE_TODAY", 11), bar(1, 11)),
                (order("next", "BUY", "OPEN", 12), bar(1, 12)),
            ],
            initial_capital=100,
            multiplier=10,
            margin_rate=0.1,
            cost_inputs=Costs(rate=0),
            settlement_price=1,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.1},
        )


def test_non_open_close_does_not_require_margin_approval() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("first", "BUY", "OPEN"), bar(100)),
            (order("close", "SELL", "CLOSE_TODAY", 11), bar(100, 11)),
        ],
        initial_capital=105,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=5),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "FILLED"]
    assert result.capital == 95
    assert result.positions == ()


def test_filled_open_debits_its_own_fee_before_next_admission() -> None:
    result = replay_day(
        trading_date=DAY,
        events=[
            (order("first", "BUY", "OPEN"), bar(100)),
            (order("second", "BUY", "OPEN", 11), bar(100, 11)),
        ],
        initial_capital=200,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=1),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [s.status for s in result.orders] == ["FILLED", "REJECTED"]
    assert result.capital == 199
    assert [f.order_id for f in result.fills] == ["first"]


def test_rejection_keeps_original_market_order_unmodified() -> None:
    candidate = order("a", "BUY", "OPEN")
    result = replay_day(
        trading_date=DAY,
        events=[(candidate, bar(100))],
        initial_capital=50,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert result.orders[0].status == "REJECTED"
    assert candidate.price is None
    assert candidate.status == "PENDING"


def test_day_engine_records_rejected_order_id_across_days() -> None:
    engine = TradingDayEngine(
        initial_capital=50,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    first = engine.replay_day(
        trading_date=DAY,
        events=[(order("a", "BUY", "OPEN"), bar(100))],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert first.orders[0].status == "REJECTED"
    timestamp = datetime(2025, 1, 3, 10)
    candidate = order("a", "BUY", "OPEN").model_copy(update={"timestamp": timestamp})
    next_bar = bar(100).model_copy(
        update={"timestamp": timestamp, "trading_date": date(2025, 1, 3)}
    )
    with pytest.raises(ValueError, match="order id"):
        engine.replay_day(
            trading_date=date(2025, 1, 3),
            events=[(candidate, next_bar)],
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 3, 15),
            margin_rates={SYMBOL: 0.1},
        )


def test_per_contract_economics_fills_and_carried_settlement() -> None:
    other = "CFFEX.IH2503"
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier={SYMBOL: 10, other: 20},
        margin_rate={SYMBOL: 0.1, other: 0.2},
        cost_inputs=SymbolCosts(
            {
                SYMBOL: Costs(rate=0.01, multiplier=10),
                other: Costs(fixed_per_lot=3, multiplier=20),
            }
        ),
    )
    first = engine.replay_day(
        trading_date=DAY,
        events=[
            (order("a", "BUY", "OPEN"), bar(100)),
            (
                order("b", "SELL", "OPEN", 11).model_copy(update={"symbol": other}),
                bar(200, 11).model_copy(update={"symbol": other}),
            ),
        ],
        settlement_price={SYMBOL: 110, other: 190},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1, other: 0.2},
    )
    assert [fill.fee for fill in first.fills] == [10, 3]
    assert first.capital == 10287
    assert first.settlement_pnl == 300
    assert first.account_margin == 760
    second = engine.replay_day(
        trading_date=date(2025, 1, 3),
        events=[],
        settlement_price={SYMBOL: 120, other: 180},
        settlement_timestamp=datetime(2025, 1, 3, 15),
        margin_rates={SYMBOL: 0.15, other: 0.1},
    )
    assert second.capital == 10587
    assert second.account_margin == 360


@pytest.mark.parametrize("field", ["multiplier", "margin_rate", "cost_inputs"])
def test_missing_contract_economics_rejected_without_committing(field: str) -> None:
    other = "CFFEX.IH2503"
    economics = {
        "multiplier": {SYMBOL: 10, other: 20},
        "margin_rate": {SYMBOL: 0.1, other: 0.2},
    }
    costs = {SYMBOL: Costs(rate=0), other: Costs(rate=0, multiplier=20)}
    if field == "cost_inputs":
        del costs[other]
    else:
        del economics[field][other]
    economics["cost_inputs"] = SymbolCosts(costs)
    engine = TradingDayEngine(initial_capital=10000, **economics)
    before = carried_state(engine)
    with pytest.raises(ValueError):
        engine.replay_day(
            trading_date=DAY,
            events=[
                (order("a", "BUY", "OPEN"), bar(100)),
                (
                    order("b", "SELL", "OPEN", 11).model_copy(update={"symbol": other}),
                    bar(200, 11).model_copy(update={"symbol": other}),
                ),
            ],
            settlement_price={SYMBOL: 110, other: 190},
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.1, other: 0.2},
        )
    assert carried_state(engine) == before


@pytest.mark.parametrize("blocked", [False, True])
def test_decide_open_after_observing_close_fill(blocked: bool) -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    )
    close_bar = bar(110, 11).model_copy(update={"limit_down": 110 if blocked else None})
    seen = []

    def should_submit(candidate: Order, current_bar: Bar, fills: tuple[Fill, ...]) -> bool:
        seen.append((candidate.order_id, tuple(fill.order_id for fill in fills)))
        return candidate.order_id != "open_new" or any(fill.order_id == "close" for fill in fills)

    result = engine.replay_day(
        trading_date=DAY,
        events=[
            (order("open_old", "BUY", "OPEN"), bar(100)),
            (order("close", "SELL", "CLOSE_TODAY", 11), close_bar),
            (order("open_new", "BUY", "OPEN", 12), bar(120, 12)),
        ],
        settlement_price=120,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
        should_submit=should_submit,
    )
    assert seen[-1] == ("open_new", ("open_old",) if blocked else ("open_old", "close"))
    assert [fill.order_id for fill in result.fills] == (
        ["open_old"] if blocked else ["open_old", "close", "open_new"]
    )
    assert [snapshot.status for snapshot in result.orders] == (
        ["FILLED", "CANCELLED"] if blocked else ["FILLED", "FILLED", "FILLED"]
    )


def test_session_admission_rejects_open_and_close_before_order_creation() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        session_admission=True,
    )

    def at(hour: int, minute: int) -> Bar:
        return bar(100, hour).model_copy(update={"timestamp": datetime(2025, 1, 2, hour, minute)})

    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: at(10, 0)}),
            (SYMBOL, 0, {SYMBOL}, {SYMBOL: at(11, 25)}),
            (SYMBOL, 0, {SYMBOL}, {SYMBOL: at(13, 0)}),
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: at(14, 55)}),
        ],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [(f.timestamp.hour, f.timestamp.minute, f.offset) for f in result.fills] == [
        (10, 0, "OPEN"),
        (13, 0, "CLOSE"),
    ]
    assert len(result.orders) == 2


def test_terminal_finalize_values_and_retains_final_position() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        session_admission=True,
    )
    final_bar = bar(105, 15)
    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar(100)}),
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: final_bar}),
        ],
        settlement_price=105,
        settlement_timestamp=final_bar.timestamp,
        margin_rates={SYMBOL: 0.1},
        finalize=True,
    )
    assert [(f.offset, f.fill_price, f.timestamp) for f in result.fills] == [
        ("OPEN", 100, bar(100).timestamp),
    ]
    assert result.positions[0].quantity == 1
    assert result.capital == 10050


def test_terminal_finalize_without_final_bar_rolls_back_day() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        session_admission=True,
    )
    earlier = bar(100)
    before = carried_state(engine)
    with pytest.raises(ValueError) as error:
        engine.replay_target_day(
            trading_date=DAY,
            opportunities=[(SYMBOL, 1, {SYMBOL}, {SYMBOL: earlier})],
            settlement_price=earlier.close,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.1},
            finalize=True,
        )
    assert SYMBOL in str(error.value)
    assert carried_state(engine) == before


def test_terminal_finalize_no_fill_retains_position_without_extra_fee() -> None:
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        session_admission=True,
    )
    limited = bar(105, 15).model_copy(update={"limit_down": 105})
    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar(100)}),
            (SYMBOL, 0, {SYMBOL}, {SYMBOL: limited}),
        ],
        settlement_price=105,
        settlement_timestamp=limited.timestamp,
        margin_rates={SYMBOL: 0.1},
        finalize=True,
    )
    assert [fill.offset for fill in result.fills] == ["OPEN"]
    assert result.positions[0].quantity == 1
    assert all(not order.order_id.startswith("backtest-finalize-") for order in result.orders)


def differential_engine(*, session_admission=False, **settings):
    return TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(fixed_per_lot=1, close_fixed_per_lot=2, close_today_fixed_per_lot=20),
        gateway_inputs=settings,
        session_admission=session_admission,
    )


def fee_day(engine, day, targets, *, finalize=False):
    def opportunity(hour, quantity):
        item = bar(100, hour).model_copy(
            update={
                "timestamp": datetime(2025, 1, day, hour),
                "open_time": datetime(2025, 1, day, hour - 1),
                "trading_date": date(2025, 1, day),
            }
        )
        return SYMBOL, quantity, {SYMBOL}, {SYMBOL: item}

    return engine.replay_target_day(
        trading_date=date(2025, 1, day),
        opportunities=[opportunity(hour, q) for hour, q in enumerate(targets, 10)],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, day, 15),
        margin_rates={SYMBOL: 0.1},
        finalize=finalize,
    )


@pytest.mark.parametrize("direction", [1, -1])
def test_close_fees_follow_inventory_and_are_booked_once(direction):
    result = fee_day(differential_engine(), 2, [direction, 0])
    assert [(f.offset, f.fee) for f in result.fills] == [("OPEN", 1), ("CLOSE", 20)]
    assert result.capital == 9979

    engine = differential_engine()
    assert fee_day(engine, 2, [direction]).capital == 9999
    result = fee_day(engine, 3, [0])
    assert result.fills[0].fee == 2
    assert result.capital == 9997


def test_mixed_close_charges_only_the_actual_today_component():
    engine = differential_engine()
    fee_day(engine, 2, [1])
    result = fee_day(engine, 3, [2, 0])
    assert [f.fee for f in result.fills] == [1, 22]
    assert result.capital == 9976


@pytest.mark.parametrize(("bp", "total"), [(0, 0), (10, 2)])
def test_all_in_override_replaces_both_fees(bp, total):
    result = fee_day(differential_engine(commission_bp=bp), 2, [1, 0])
    assert result.capital == 10000 - total


@pytest.mark.parametrize("bp", [None, 0])
def test_conflicting_multiplier_rejected_before_submission(bp):
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.001, multiplier=100),
        gateway_inputs={"commission_bp": bp},
    )
    with pytest.raises(ValueError, match="multiplier conflict.*contract=10.*execution-costs=100"):
        fee_day(engine, 2, [1])
    assert engine._session_counter.calls == 0


def test_reverse_and_window_end_charge_actual_offsets():
    result = fee_day(differential_engine(), 2, [1, -1, 0])
    assert [(f.side, f.fee) for f in result.fills] == [
        ("BUY", 1),
        ("SELL", 20),
        ("SELL", 1),
        ("BUY", 20),
    ]
    assert result.capital == 9958

    engine = differential_engine(session_admission=True)
    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar(100)}),
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: bar(100, 15)}),
        ],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
        finalize=True,
    )
    assert result.positions[0].quantity == 1
    assert result.capital == 9999
    assert [fill.fee for fill in result.fills] == [1]


def test_pending_close_rebinds_to_rolled_inventory():
    from test_margin_release_points import A, engine_bar, engine_day

    engine = differential_engine(fill_timing="next_open")
    first = engine_day(
        engine,
        2,
        [(A, 1, {A}, {A: engine_bar(2, "09:30", A)}), (A, 0, {A}, {A: engine_bar(2, "11:00", A)})],
        [{A: engine_bar(2, "10:00", A)}],
    )
    assert [f.fee for f in first.fills] == [1]
    result = engine_day(engine, 3, [(A, 0, {A}, {A: engine_bar(3, "10:00", A)})], [])
    assert [f.fee for f in result.fills] == [2]
    assert result.capital == 9997


def test_cancelled_close_remainder_does_not_consume_lots():
    engine = differential_engine(participation=0.1)
    result = engine.replay_day(
        trading_date=DAY,
        events=[
            (order("open1", "BUY", "OPEN"), bar(100)),
            (order("open2", "BUY", "OPEN", 11), bar(100, 11)),
            (
                order("partial", "SELL", "CLOSE", 12).model_copy(update={"quantity": 2}),
                bar(100, 12),
            ),
            (order("remaining", "SELL", "CLOSE", 13), bar(100, 13)),
        ],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [(f.fill_quantity, f.fee) for f in result.fills] == [(1, 1), (1, 1), (1, 20), (1, 20)]
    assert result.capital == 9958
    assert not result.positions
    assert any(o.status == "CANCELLED" for o in result.orders)


def test_multiplier_conflict_at_fill_aborts_before_booking():
    host = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=10),
        gateway_inputs={"cost_inputs": Costs(multiplier=100), "commission_bp": 0},
    )
    with pytest.raises(ValueError, match="multiplier conflict.*contract=10.*execution-costs=100"):
        fee_day(host, 2, [1])
    assert host._ledger is None and not host._positions.get_all_positions()


@pytest.mark.parametrize("batched", [False, True])
def test_split_close_rechecks_remaining_today_lots_for_each_fill(monkeypatch, batched):
    from joseph_trading_gw_bar.fill_synthesis import FillSynthesisConfig
    from oms_test_owner import ContractTestOwner

    if batched:
        monkeypatch.setattr(
            day_engine,
            "open_order_owner",
            lambda name, **kw: ContractTestOwner(**kw, policy={"margin_per_lot": 1}),
        )

    engine = differential_engine(synthesis=FillSynthesisConfig(fills_per_bar=2))
    fee_day(engine, 2, [1])
    result = fee_day(engine, 3, [2, 0])
    assert [(fill.fill_quantity, fill.fee) for fill in result.fills] == [
        (0.5, 0.5),
        (0.5, 0.5),
        (1, 20),
        (1, 2),
    ]
    assert result.capital == 9976


def test_explicit_prior_close_leaves_today_lots_for_ordinary_close():
    engine = differential_engine()
    fee_day(engine, 2, [1])

    def event(key, hour, side, offset):
        stamp = datetime(2025, 1, 3, hour)
        return (
            order(key, side, offset, hour).model_copy(update={"timestamp": stamp}),
            bar(100, hour).model_copy(
                update={"timestamp": stamp, "open_time": stamp, "trading_date": stamp.date()}
            ),
        )

    result = engine.replay_day(
        trading_date=date(2025, 1, 3),
        events=[
            event("new", 10, "BUY", "OPEN"),
            event("prior", 11, "SELL", "CLOSE_YESTERDAY"),
            event("today", 12, "SELL", "CLOSE"),
        ],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 3, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [f.fee for f in result.fills] == [1, 2, 20]
    assert result.capital == 9976


@pytest.mark.parametrize("offset", ["CLOSE_TODAY", "CLOSE"])
@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize(
    "opened,first,last,rate,first_fee",
    [(0.3, 0.1, 0.2, 0.025, 0), (0.7, 0.6, 0.1, 0.05, 0.03)],
)
def test_fractional_today_close_uses_full_fill_at_half_cent(
    offset, prior, opened, first, last, rate, first_fee
):
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(close_fixed_per_lot=0, close_today_fixed_per_lot=rate),
    )
    if prior:
        fee_day(engine, 1, [1])

    def event(hour, side, kind, quantity):
        trade = order(str(hour), side, kind, hour).model_copy(update={"quantity": quantity})
        return trade, bar(100, hour)

    result = engine.replay_day(
        trading_date=DAY,
        events=[
            event(10, "BUY", "OPEN", opened),
            event(11, "SELL", "CLOSE_TODAY", first),
            event(12, "SELL", offset, last),
        ],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [fill.fee for fill in result.fills] == [0, first_fee, 0.01]
    assert result.capital == 10000 - first_fee - 0.01
    assert [p.quantity for p in result.positions] == ([1] if prior else [])


@pytest.mark.parametrize("via_target", [False, True])
def test_four_fractional_reports_per_leg_preserve_fees_and_flatten(via_target):
    from joseph_trading_gw_bar.fill_synthesis import FillSynthesisConfig

    engine = differential_engine(synthesis=FillSynthesisConfig(fills_per_bar=4))
    if via_target:
        result = fee_day(engine, 2, [0.1, 0])
    else:
        result = engine.replay_day(
            trading_date=DAY,
            events=[
                (order("open", "BUY", "OPEN").model_copy(update={"quantity": 0.1}), bar(100)),
                (
                    order("close", "SELL", "CLOSE", 11).model_copy(update={"quantity": 0.1}),
                    bar(100, 11),
                ),
            ],
            settlement_price=100,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={SYMBOL: 0.1},
        )
    from math import fsum

    for leg in (result.fills[:4], result.fills[4:]):
        assert [f.fill_quantity for f in leg] == pytest.approx([0.025] * 4)
        assert fsum(f.fill_quantity for f in leg) == 0.1
    assert [(s.status, s.filled_quantity) for s in result.orders] == [("FILLED", 0.1)] * 2
    # The gateway rounds 0.025 per opening report to 0.03 and charges each
    # actual same-day close at 20 per lot, with no second charge in accounting.
    assert [f.fee for f in result.fills] == [0.03] * 4 + [0.50] * 4
    assert result.capital == pytest.approx(9997.88)
    assert not result.positions


def test_small_real_prior_leg_is_not_charged_as_today_at_half_cent():
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(close_fixed_per_lot=0, close_today_fixed_per_lot=0.005),
    )
    fee_day(engine, 1, [1])
    today = 0.9999999999995
    result = engine.replay_day(
        trading_date=DAY,
        events=[
            (order("open", "BUY", "OPEN").model_copy(update={"quantity": today}), bar(100)),
            (order("close", "SELL", "CLOSE", 11), bar(100, 11)),
        ],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [f.fee for f in result.fills] == [0, 0]
    assert [p.quantity for p in result.positions] == [today]


@pytest.mark.parametrize("batched", [False, True])
def test_partial_today_close_with_prior_inventory_keeps_last_half_cent(monkeypatch, batched):
    from joseph_trading_gw_bar.fill_synthesis import FillSynthesisConfig
    from oms_test_owner import ContractTestOwner

    if batched:
        monkeypatch.setattr(
            day_engine,
            "open_order_owner",
            lambda name, **kw: ContractTestOwner(**kw, policy={"margin_per_lot": 1}),
        )
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(close_fixed_per_lot=0, close_today_fixed_per_lot=0.2),
        gateway_inputs={"synthesis": FillSynthesisConfig(fills_per_bar=4)},
    )
    fee_day(engine, 1, [1])
    result = engine.replay_day(
        trading_date=DAY,
        events=[
            (order("open", "BUY", "OPEN").model_copy(update={"quantity": 0.1}), bar(100)),
            (
                order("close", "SELL", "CLOSE", 11).model_copy(update={"quantity": 0.1}),
                bar(100, 11),
            ),
        ],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={SYMBOL: 0.1},
    )
    assert [f.fee for f in result.fills] == [0] * 4 + [0.01] * 4
    assert [p.quantity for p in result.positions] == [1]


@pytest.mark.parametrize("ambiguous", [False, True])
def test_batch_today_allocation_checks_contiguous_order_identity(ambiguous):
    from types import SimpleNamespace

    from joseph_mini.trading.day_context import FillAllocation

    allocation = FillAllocation(
        SimpleNamespace(
            check_multiplier=lambda *_: None,
            positions=day_engine.PositionManager(),
        ),
        batched=True,
    )
    allocation.available[(SYMBOL, "LONG")] = (0.0, 1.0)
    for _ in range(10):
        assert (
            allocation(
                symbol=SYMBOL,
                side="BUY",
                offset="OPEN",
                trading_day=DAY,
                quantity=0.1,
                multiplier=10,
            )
            == 0
        )
    assert allocation.available[(SYMBOL, "LONG")] == (1.0, 1.0)
    for _ in range(20):
        assert (
            allocation(
                symbol=SYMBOL,
                side="SELL",
                offset="CLOSE",
                trading_day=DAY,
                quantity=0.05,
                multiplier=10,
            )
            == 0.05
        )

    def report(order_id):
        return SimpleNamespace(
            order_id=order_id, symbol=SYMBOL, side="SELL", offset="CLOSE", fill_quantity=0.05
        )

    for _ in range(10):
        allocation.confirm(
            SimpleNamespace(
                order_id="open", symbol=SYMBOL, side="BUY", offset="OPEN", fill_quantity=0.1
            )
        )
    for _ in range(19):
        allocation.confirm(report("first"))
    if ambiguous:
        with pytest.raises(ValueError, match="ambiguous partial close"):
            allocation.confirm(report("other"))
    else:
        allocation.confirm(report("first"))
        assert not allocation.available and not allocation.pending


@pytest.mark.parametrize("direction,side", [("LONG", "SELL"), ("SHORT", "BUY")])
@pytest.mark.parametrize("today", [1.0, 0.95])
def test_batch_mixed_close_rebuilds_both_inventory_buckets(direction, side, today):
    from decimal import Decimal
    from fractions import Fraction
    from types import SimpleNamespace

    from joseph_mini.trading.day_context import FillAllocation

    allocation = FillAllocation(
        SimpleNamespace(check_multiplier=lambda *_: None, positions=day_engine.PositionManager()),
        batched=True,
    )
    key = (SYMBOL, direction)
    prior = 2 - today
    allocation.available[key] = (today, prior)
    for index in range(20):
        portion = allocation(
            symbol=SYMBOL, side=side, offset="CLOSE", trading_day=DAY, quantity=0.1, multiplier=10
        )
        if index < 9 or (index == 9 and today == 1):
            assert portion == 0.1
        elif index == 9:
            assert portion == 0.05
        else:
            assert portion == 0
        total = float(Fraction(0.1) * (index + 1))
        left = max(float(Decimal(str(today)) - Decimal(index + 1) / 10), 0)
        assert allocation.available[key] == (left, prior - max(total - today, 0))
    assert allocation.available[key] == (0, 0)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize("tenths,count", [(i, 20) for i in range(20)] + [(3, 4)])
def test_each_mixed_half_cent_boundary(batched, side, tenths, count):
    from types import SimpleNamespace

    from joseph_mini.trading.day_context import FillAllocation

    positions = day_engine.PositionManager()
    today = (10 * tenths + 5) / 100
    prior = (10 * (count - tenths) - 5) / 100
    opening = "SELL" if side == "BUY" else "BUY"

    def report(key, action, offset, quantity):
        return Fill(
            symbol=SYMBOL,
            timestamp=datetime(2025, 1, 2, 10),
            trading_date=DAY,
            order_id=key,
            fill_id=key,
            side=action,
            offset=offset,
            fill_price=100,
            fill_quantity=quantity,
        )

    positions.update(report("prior", opening, "OPEN", prior), 10)
    positions.rollover()
    for _ in range(4):
        positions.update(report("today", opening, "OPEN", today / 4), 10)

    day = SimpleNamespace(
        check_multiplier=lambda *_: None, positions=positions, partial_close_id=None
    )
    allocation = FillAllocation(day, batched=batched)
    portions = []
    close = report("close", side, "CLOSE", 0.1)
    for _ in range(count):
        portions.append(
            allocation(
                symbol=SYMBOL,
                side=side,
                offset="CLOSE",
                trading_day=DAY,
                quantity=0.1,
                multiplier=10,
            )
        )
        if not batched:
            positions.update(close, 10)
            day.partial_close_id = close.order_id
    if batched:
        for _ in range(count):
            allocation.confirm(close)
            positions.update(close, 10)
    assert portions == [0.1] * tenths + [0.05] + [0] * (count - tenths - 1)
    assert not positions.get_all_positions()


def test_funded_account_cannot_switch_settlement_while_purchase_pending():
    from test_gateway_pricing import ETF, engine_bar, funded_day, funded_engine

    host = funded_engine(100)
    funded_day(host, 2, 10, 10)
    mark = engine_bar(3, "15:00", ETF, 10)
    settings = {
        "trading_date": mark.trading_date,
        "settlement_timestamp": mark.timestamp,
        "settlement_price": {ETF: 10},
        "margin_rates": {ETF: 0.1},
    }
    with pytest.raises(ValueError, match="funding policy"):
        host.replay_batch_day(
            **settings,
            opportunities=[],
            contract_bars=[{ETF: mark}],
            next_open=False,
            next_close=True,
        )
    with pytest.raises(ValueError, match="funding policy"):
        host.replay_day(**settings, events=[])
    result = funded_day(host, 3, 10, 10, finalize=True)
    assert result.available_cash == 0
    assert result.capital == 100
    assert result.positions[0].quantity == 10
