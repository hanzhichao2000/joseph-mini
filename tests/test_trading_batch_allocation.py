from datetime import date, datetime

import pytest
from cost_stub import Costs
from gateway_stub import gateway_engine as TradingDayEngine

from joseph_mini.trading.models import Bar


def test_futures_sizer_does_not_add_held_notional_to_equity():
    from joseph_mini.trading.sizing import WholeLots

    symbol = "SHFE.rb2205"
    host = TradingDayEngine(
        initial_capital=1900,
        multiplier=10,
        margin_rate=0.2,
        cost_inputs=Costs(multiplier=10),
        integer_lots=True,
    )

    def day(n, sizer=None):
        first = datetime(2025, 1, n, 9)
        second = datetime(2025, 1, n, 10)

        def mark(at):
            return Bar(
                timestamp=at,
                open_time=at,
                trading_date=at.date(),
                symbol=symbol,
                open=100,
                high=100,
                low=100,
                close=100,
                volume=100,
            )

        decision, execution = mark(first), mark(second)
        return host.replay_batch_day(
            trading_date=first.date(),
            opportunities=[(symbol, 1, {symbol}, {symbol: decision})],
            contract_bars=[{symbol: execution}],
            settlement_price={symbol: 100},
            margin_rates={symbol: 0.2},
            settlement_timestamp=datetime(2025, 1, n, 15),
            next_open=True,
            sizer=sizer,
            lot_size=1 if sizer else None,
        )

    assert day(2).positions[0].quantity == 1
    result = day(3, WholeLots())
    assert result.sizing[0].budget == 1900
    assert result.positions[0].quantity == 1
    assert result.fills == ()


def test_futures_sizer_rejects_missing_current_mark_before_submitting():
    from joseph_mini.trading.sizing import WholeLots

    first, second = "SHFE.rb2205", "SHFE.hc2205"
    host = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.2,
        cost_inputs=Costs(multiplier=10),
        integer_lots=True,
    )

    def mark(day, hour, symbol):
        stamp = datetime(2025, 1, day, hour)
        return Bar(
            timestamp=stamp,
            open_time=stamp,
            trading_date=stamp.date(),
            symbol=symbol,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=100,
        )

    initial = {symbol: mark(2, 9, symbol) for symbol in (first, second)}
    fills = {symbol: mark(2, 10, symbol) for symbol in (first, second)}
    result = host.replay_batch_day(
        trading_date=date(2025, 1, 2),
        opportunities=[(symbol, 1, {symbol}, initial) for symbol in (first, second)],
        contract_bars=[fills],
        settlement_price={first: 100, second: 100},
        margin_rates={first: 0.2, second: 0.2},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    assert len(result.positions) == 2
    prior_positions = [position.model_dump() for position in host._positions.get_all_positions()]
    prior_entries = tuple(host._ledger.entries())
    prior_orders = host.order_owner._oms._orders.copy()
    only_first = mark(3, 9, first)
    with pytest.raises(ValueError, match=r"decision-time futures mark.*SHFE.hc2205.*09:00:00"):
        host.replay_batch_day(
            trading_date=date(2025, 1, 3),
            opportunities=[(first, 1, {first}, {first: only_first})],
            contract_bars=[],
            settlement_price={first: 100, second: 100},
            margin_rates={first: 0.2, second: 0.2},
            settlement_timestamp=datetime(2025, 1, 3, 15),
            next_open=True,
            sizer=WholeLots(),
            lot_size=1,
        )
    assert [
        position.model_dump() for position in host._positions.get_all_positions()
    ] == prior_positions
    assert tuple(host._ledger.entries()) == prior_entries
    assert host.order_owner._oms._orders == prior_orders


def test_other_product_position_keeps_instance_share_locked() -> None:
    from joseph_mini.portfolio import EpisodeSizing

    day = date(2025, 1, 2)
    first, second = "CFFEX.IC2503", "CFFEX.IF2503"

    def bar(symbol: str, hour: int) -> Bar:
        return Bar(
            timestamp=datetime(2025, 1, 2, hour),
            open_time=datetime(2025, 1, 2, hour - 1),
            trading_date=day,
            symbol=symbol,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=100,
        )

    policy = EpisodeSizing(1000)
    policy.share(2)

    def resize(index, symbol, quantity, active, pending):
        if index == 1:
            policy.share(1)
        if not active and not pending and "instance" in policy._episode_shares:
            policy.release("instance")
        return policy.target(symbol[6:-4], symbol, 1, 100, 10, instance="instance")

    engine = TradingDayEngine(
        initial_capital=1000, multiplier=10, margin_rate=0.1, cost_inputs=Costs(rate=0)
    )
    result = engine.replay_target_day(
        trading_date=day,
        opportunities=[
            (first, 1, {first}, {first: bar(first, 10)}),
            (second, 1, {second}, {second: bar(second, 11)}),
        ],
        settlement_price={first: 100, second: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={first: 0.1, second: 0.1},
        resize_target=resize,
    )
    assert {fill.symbol: fill.fill_quantity for fill in result.fills} == {
        first: 0.5,
        second: 0.5,
    }


def test_same_slice_allocates_in_upstream_order_with_opening_fee() -> None:
    day = date(2025, 1, 2)
    timestamp = datetime(2025, 1, 2, 10)
    first, second = "CFFEX.IC2503", "CFFEX.IF2503"

    def bar(symbol: str) -> Bar:
        return Bar(
            timestamp=timestamp,
            open_time=datetime(2025, 1, 2, 9),
            trading_date=day,
            symbol=symbol,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=100,
        )

    engine = TradingDayEngine(
        initial_capital=150,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001),
    )
    result = engine.replay_target_day(
        trading_date=day,
        opportunities=[
            (second, 1, {second}, {second: bar(second)}),
            (first, 1, {first}, {first: bar(first)}),
        ],
        settlement_price={first: 100, second: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={first: 0.1, second: 0.1},
    )
    # The engine keeps the given order: the first listed product receives the
    # budget first. Futures producers list a slice in product order themselves.
    quantities = {fill.symbol: fill.fill_quantity for fill in result.fills}
    assert quantities[second] == pytest.approx(1)
    assert quantities[first] == pytest.approx(0.4985)


def test_batch_does_not_spend_same_slice_close_proceeds() -> None:
    day = date(2025, 1, 2)
    old, new = "CFFEX.IC2503", "CFFEX.IF2503"

    def bar(symbol: str, hour: int) -> Bar:
        return Bar(
            timestamp=datetime(2025, 1, 2, hour),
            open_time=datetime(2025, 1, 2, hour - 1),
            trading_date=day,
            symbol=symbol,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=100,
        )

    engine = TradingDayEngine(
        initial_capital=100.1,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001),
    )
    result = engine.replay_target_day(
        trading_date=day,
        opportunities=[
            (old, 1, {old}, {old: bar(old, 10)}),
            (old, 0, {old}, {old: bar(old, 11)}),
            (new, 1, {new}, {new: bar(new, 11)}),
            (new, 1, {new}, {new: bar(new, 12)}),
        ],
        settlement_price={old: 100, new: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={old: 0.1, new: 0.1},
    )
    new_fills = [fill for fill in result.fills if fill.symbol == new]
    assert len(new_fills) == 1
    assert new_fills[0].timestamp == datetime(2025, 1, 2, 12)
    assert new_fills[0].fill_quantity == pytest.approx(0.998)


def test_opposite_side_batch_uses_larger_side_margin() -> None:
    day = date(2025, 1, 2)
    symbols = ("CFFEX.IC2503", "CFFEX.IF2503")
    bars = {
        symbol: Bar(
            timestamp=datetime(2025, 1, 2, 10),
            open_time=datetime(2025, 1, 2, 9),
            trading_date=day,
            symbol=symbol,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=100,
        )
        for symbol in symbols
    }
    engine = TradingDayEngine(
        initial_capital=100.2,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001),
    )
    result = engine.replay_target_day(
        trading_date=day,
        opportunities=[
            (symbols[0], 1, {symbols[0]}, {symbols[0]: bars[symbols[0]]}),
            (symbols[1], -1, {symbols[1]}, {symbols[1]: bars[symbols[1]]}),
        ],
        settlement_price={symbol: 100 for symbol in symbols},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={symbol: 0.1 for symbol in symbols},
    )
    assert [fill.fill_quantity for fill in result.fills] == pytest.approx([1, 1])


def test_close_before_hedge_open_is_rechecked_against_actual_positions() -> None:
    day = date(2025, 1, 2)
    old, new = "CFFEX.IC2503", "CFFEX.IF2503"

    def bar(symbol: str, hour: int, price: float) -> Bar:
        return Bar(
            timestamp=datetime(2025, 1, 2, hour),
            open_time=datetime(2025, 1, 2, hour - 1),
            trading_date=day,
            symbol=symbol,
            open=price,
            high=price,
            low=price,
            close=price,
            volume=100,
        )

    result = TradingDayEngine(
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    ).replay_target_day(
        trading_date=day,
        opportunities=[
            (old, 1, {old}, {old: bar(old, 10, 100)}),
            (old, 0, {old}, {old: bar(old, 11, 95)}),
            (new, -1, {new}, {new: bar(new, 11, 100)}),
        ],
        settlement_price={old: 95, new: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={old: 0.1, new: 0.1},
    )
    assert not [fill for fill in result.fills if fill.symbol == new]
    assert result.capital >= result.account_margin


def test_close_fee_is_accounted_for_before_actual_hedge_open() -> None:
    day = date(2025, 1, 2)
    old, new = "CFFEX.IC2503", "CFFEX.IF2503"

    def bar(symbol: str, hour: int) -> Bar:
        return Bar(
            timestamp=datetime(2025, 1, 2, hour),
            open_time=datetime(2025, 1, 2, hour - 1),
            trading_date=day,
            symbol=symbol,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=100,
        )

    result = TradingDayEngine(
        initial_capital=120,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.01),
    ).replay_target_day(
        trading_date=day,
        opportunities=[
            (old, 1, {old}, {old: bar(old, 10)}),
            (old, 0, {old}, {old: bar(old, 11)}),
            (new, -1, {new}, {new: bar(new, 11)}),
        ],
        settlement_price={old: 100, new: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={old: 0.1, new: 0.1},
    )
    assert not [fill for fill in result.fills if fill.symbol == new]
    assert result.capital >= result.account_margin


def test_overflowing_finite_allocation_fails_closed() -> None:
    day = date(2025, 1, 2)
    symbol = "CFFEX.IF2503"
    bar = Bar(
        timestamp=datetime(2025, 1, 2, 10),
        open_time=datetime(2025, 1, 2, 9),
        trading_date=day,
        symbol=symbol,
        open=1e200,
        high=1e200,
        low=1e200,
        close=1e200,
        volume=100,
    )
    with pytest.raises(ValueError, match="finite"):
        TradingDayEngine(
            initial_capital=1e300,
            multiplier=1e200,
            margin_rate=0.1,
            cost_inputs=Costs(rate=0, multiplier=1e200),
        ).replay_target_day(
            trading_date=day,
            symbol=symbol,
            target_quantity=1,
            managed_symbols={symbol},
            bars=[{symbol: bar}],
            settlement_price=1e200,
            settlement_timestamp=datetime(2025, 1, 2, 15),
            margin_rates={symbol: 0.1},
        )


def test_full_margin_roll_waits_for_next_batch() -> None:
    day = date(2025, 1, 2)
    old, new = "CFFEX.IF2503", "CFFEX.IF2506"

    def bar(symbol: str, hour: int) -> Bar:
        return Bar(
            timestamp=datetime(2025, 1, 2, hour),
            open_time=datetime(2025, 1, 2, hour - 1),
            trading_date=day,
            symbol=symbol,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=100,
        )

    result = TradingDayEngine(
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    ).replay_target_day(
        trading_date=day,
        opportunities=[
            (old, 1, {old}, {old: bar(old, 10)}),
            (new, 1, {old, new}, {old: bar(old, 11), new: bar(new, 11)}),
            (new, 1, {old, new}, {old: bar(old, 12), new: bar(new, 12)}),
        ],
        settlement_price={old: 100, new: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={old: 0.1, new: 0.1},
    )
    assert [(f.symbol, f.offset, f.timestamp.hour) for f in result.fills] == [
        (old, "OPEN", 10),
        (old, "CLOSE", 11),
        (new, "OPEN", 12),
    ]


def test_unfilled_open_reservation_is_not_reallocated_within_batch() -> None:
    day = date(2025, 1, 2)
    first, second = "CFFEX.IC2503", "CFFEX.IF2503"

    def bar(symbol: str, hour: int, limit_up: float | None = None) -> Bar:
        return Bar(
            timestamp=datetime(2025, 1, 2, hour),
            open_time=datetime(2025, 1, 2, hour - 1),
            trading_date=day,
            symbol=symbol,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=100,
            limit_up=limit_up,
        )

    result = TradingDayEngine(
        initial_capital=100,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    ).replay_target_day(
        trading_date=day,
        opportunities=[
            (first, 1, {first}, {first: bar(first, 10, 100)}),
            (second, 1, {second}, {second: bar(second, 10)}),
            (second, 1, {second}, {second: bar(second, 11)}),
        ],
        settlement_price={first: 100, second: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={first: 0.1, second: 0.1},
    )
    assert [(f.symbol, f.timestamp.hour) for f in result.fills] == [(second, 11)]
    assert result.orders[0].status == "CANCELLED"


def test_margin_budget_defaults_to_account_balance() -> None:
    day = date(2025, 1, 2)
    symbol = "CFFEX.IF2503"
    bar = Bar(
        timestamp=datetime(2025, 1, 2, 10),
        open_time=datetime(2025, 1, 2, 9),
        trading_date=day,
        symbol=symbol,
        open=100,
        high=100,
        low=100,
        close=100,
        volume=1_000_000,
    )
    result = TradingDayEngine(
        initial_capital=20_000_000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
    ).replay_target_day(
        trading_date=day,
        symbol=symbol,
        target_quantity=150_000,
        managed_symbols={symbol},
        bars=[{symbol: bar}],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={symbol: 0.1},
    )
    assert result.fills[0].fill_quantity == pytest.approx(150_000)


@pytest.mark.parametrize("config", [Costs(rate=0.01), Costs(fixed_per_lot=10)])
def test_allocation_reserves_configured_opening_commission(config: Costs) -> None:
    day = date(2025, 1, 2)
    symbol = "CFFEX.IF2503"
    bar = Bar(
        timestamp=datetime(2025, 1, 2, 10),
        open_time=datetime(2025, 1, 2, 9),
        trading_date=day,
        symbol=symbol,
        open=100,
        high=100,
        low=100,
        close=100,
        volume=100,
    )
    result = TradingDayEngine(
        initial_capital=100, multiplier=10, margin_rate=0.1, cost_inputs=config
    ).replay_target_day(
        trading_date=day,
        symbol=symbol,
        target_quantity=1,
        managed_symbols={symbol},
        bars=[{symbol: bar}],
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={symbol: 0.1},
    )
    assert result.fills[0].fill_quantity == pytest.approx(100 / 110)
    assert result.capital >= result.account_margin
