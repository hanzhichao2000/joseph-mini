from datetime import date, datetime

import pytest

from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.economics import ProductCommissionConfig
from joseph_mini.trading.ledger import EntryType, LedgerStore
from joseph_mini.trading.models import Fill
from joseph_mini.trading.position import PositionManager


def make_fill(fill_id: str, side: str, offset: str, price: float, quantity: float) -> Fill:
    return Fill.model_validate(
        {
            "fill_id": fill_id,
            "order_id": fill_id,
            "timestamp": datetime(2025, 1, 2, 10),
            "trading_date": date(2025, 1, 2),
            "symbol": "CFFEX.IF2503",
            "side": side,
            "offset": offset,
            "fill_price": price,
            "fill_quantity": quantity,
        }
    )


def test_open_and_partial_close_update_fees_pnl_ledger_and_margin() -> None:
    ledger = LedgerStore(10000)
    positions = PositionManager()
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=positions)
    fees = ProductCommissionConfig(rate=0.01, close_today_rate=0.02)
    opening = accounting.apply(
        make_fill("f1", "BUY", "OPEN", 100, 2),
        multiplier=10,
        margin_rate=0.1,
        commission_config=fees,
    )
    assert opening.commission == 20
    assert opening.capital == 9980
    assert opening.frozen_margin == 200
    closing = accounting.apply(
        make_fill("f2", "SELL", "CLOSE_TODAY", 110, 1),
        multiplier=10,
        margin_rate=0.1,
        commission_config=fees,
    )
    assert closing.commission == 22
    assert closing.realized_pnl == 100
    assert closing.capital == 10058
    assert closing.frozen_margin == 100
    assert closing.positions[0].quantity == 1
    assert [(entry.entry_type, entry.amount) for entry in ledger.entries()] == [
        (EntryType.INIT, 10000),
        (EntryType.COMMISSION, -20),
        (EntryType.COMMISSION, -22),
        (EntryType.FILL_PNL, 100),
    ]
    assert positions.daily_commission == 42
    assert positions.daily_realized_pnl == 100


def test_invalid_close_does_not_mutate_ledger() -> None:
    ledger = LedgerStore(10000)
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=PositionManager())
    with pytest.raises(ValueError):
        accounting.apply(
            make_fill("f", "SELL", "CLOSE", 100, 1),
            multiplier=10,
            margin_rate=0.1,
            commission_config=ProductCommissionConfig(rate=0.01),
        )
    assert ledger.balance() == 10000
    assert len(ledger.entries()) == 1


def test_group_margin_failure_occurs_after_fill_is_booked() -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    accounting = FuturesFillAccounting(
        ledger=ledger, position_manager=manager, margin_basis="cffex_index_larger_side"
    )
    fill = make_fill("outside", "BUY", "OPEN", 100, 1).model_copy(update={"symbol": "SHFE.RB2503"})

    with pytest.raises(ValueError, match="outside the qualified CFFEX"):
        accounting.apply(
            fill,
            multiplier=10,
            margin_rate=0.1,
            commission_config=ProductCommissionConfig(rate=0.01),
        )

    assert manager.get_all_positions()[0].symbol == "SHFE.RB2503"
    assert manager.daily_commission == 10
    assert ledger.balance() == 9990
    assert [(entry.entry_type, entry.amount) for entry in ledger.entries()] == [
        (EntryType.INIT, 10000),
        (EntryType.COMMISSION, -10),
    ]


def test_hedged_group_margin_and_flat_close() -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    accounting = FuturesFillAccounting(
        ledger=ledger, position_manager=manager, margin_basis="cffex_index_larger_side"
    )
    config = ProductCommissionConfig(rate=0)
    for fill in (make_fill("a", "BUY", "OPEN", 100, 2), make_fill("b", "SELL", "OPEN", 100, 1)):
        result = accounting.apply(fill, multiplier=10, margin_rate=0.1, commission_config=config)
    assert result.frozen_margin == 200
    result = accounting.apply(
        make_fill("c", "SELL", "CLOSE", 100, 2),
        multiplier=10,
        margin_rate=0.1,
        commission_config=config,
    )
    assert result.frozen_margin == 100
    assert result.realized_pnl == 0
    assert len(ledger.entries()) == 4
    assert result.positions[0].direction == "SHORT"
    assert result.updated_position.quantity == 0
    assert result.updated_position.margin == 0
