from datetime import date, datetime

import pytest
from joseph_api.enums import Exchange
from pydantic import ValidationError

from joseph_mini.trading import Bar, BarData, Fill, Order, PhysicalAccount, Position

NOW = datetime(2025, 1, 2, 9, 35)
DAY = date(2025, 1, 2)


def test_bar_time_symbol_and_dataclass_roundtrip():
    bar = Bar(
        timestamp=NOW,
        symbol="CFFEX.IF2506",
        open_time=datetime(2025, 1, 2, 9, 30),
        trading_date=DAY,
        open=100,
        high=110,
        low=90,
        close=105,
        volume=2,
        source_sequence_id="1",
    )
    assert bar.event_time == NOW
    assert bar.sequence_id == "1"
    assert bar.source_kind == "bar"
    assert bar.exchange is Exchange.CFFEX
    assert "exchange" not in bar.model_dump()
    data = bar.to_dataclass()
    assert Bar.from_dataclass(data).close == 105
    assert (
        BarData(
            timestamp=NOW,
            symbol="IF2506",
            exchange=Exchange.CFFEX,
            open_time=bar.open_time,
            trading_date=DAY,
            open=100,
            high=110,
            low=90,
            close=105,
            volume=2,
        )
        .to_pydantic()
        .symbol
        == "CFFEX.IF2506"
    )
    with pytest.raises(ValidationError):
        bar.timestamp = NOW
    with pytest.raises(ValidationError):
        Bar(**(bar.model_dump() | {"symbol": "IF2506"}))
    with pytest.raises(ValidationError):
        Bar(**(bar.model_dump() | {"high": 99}))


def test_order_validation_mutability_and_fill_immutability():
    args = {
        "timestamp": NOW,
        "symbol": "CFFEX.IF2506",
        "side": "BUY",
        "offset": "OPEN",
        "order_id": "o",
        "quantity": 2,
    }
    with pytest.raises(ValidationError):
        Order(**args, order_type="LIMIT")
    with pytest.raises(ValidationError):
        Order(**args, filled_quantity=3)
    order = Order(**args, order_type="LIMIT", price=100, target_leg="LONG", intent_kind="OPEN")
    order.status = "PARTIAL"
    assert order.status == "PARTIAL"
    fill = Fill(
        timestamp=NOW,
        symbol=order.symbol,
        side=order.side,
        offset=order.offset,
        fill_id="f",
        order_id=order.order_id,
        fill_price=100,
        fill_quantity=1,
        trading_date=DAY,
    )
    with pytest.raises(ValidationError):
        fill.fill_price = 101


def test_position_pnl_cost_and_quantity():
    args = {
        "symbol": "CFFEX.IF2506",
        "direction": "SHORT",
        "quantity": 2,
        "td_quantity": 1,
        "yd_quantity": 1,
        "avg_price": 100,
        "open_trading_date": DAY,
        "margin": 50,
    }
    position = Position(**args)
    assert position.entry_price == 100
    position.avg_price = 95
    position.update_pnl(90, multiplier=10)
    assert position.unrealized_pnl == 100
    assert position.entry_price == 100
    with pytest.raises(ValidationError):
        Position(**(args | {"yd_quantity": 0}))


def test_account_cash_and_freeze_guards():
    account = PhysicalAccount(balance=100)
    account.freeze_margin(40)
    account.freeze_cash_for_order(30)
    assert account.available_cash == 30
    with pytest.raises(ValueError):
        account.freeze_margin(31)
    with pytest.raises(ValueError):
        account.release_margin(41)
    with pytest.raises(ValueError):
        account.release_cash_for_order(-1)
    account.release_margin(10)
    account.release_cash_for_order(20)
    account.update_balance(-5)
    assert account.available_cash == 55
    assert account.model_dump()["available_cash"] == 55
