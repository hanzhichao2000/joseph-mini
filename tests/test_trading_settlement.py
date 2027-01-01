from datetime import date, datetime

import pytest

from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.economics import account_collateral_margin
from joseph_mini.trading.ledger import EntryType, LedgerStore
from joseph_mini.trading.models import Fill
from joseph_mini.trading.position import PositionManager
from joseph_mini.trading.settlement import settle_day


def fill(name: str, side: str, offset: str, price: float, day: int) -> Fill:
    return Fill.model_validate(
        {
            "fill_id": name,
            "order_id": name,
            "timestamp": datetime(2025, 1, day, 10),
            "trading_date": date(2025, 1, day),
            "symbol": "CFFEX.IF2503",
            "side": side,
            "offset": offset,
            "fill_price": price,
            "fill_quantity": 1,
            "fee": 0,
        }
    )


@pytest.mark.parametrize(
    ("side", "close_side", "expected"), [("BUY", "SELL", 100), ("SELL", "BUY", -100)]
)
def test_cross_day_settlement_and_close(side: str, close_side: str, expected: int) -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=manager)
    accounting.apply(fill("open", side, "OPEN", 100, 2), multiplier=10, margin_rate=0.1)
    position = manager.get_all_positions()[0]
    position.update_pnl(105, 10)
    pnl = settle_day(
        manager, ledger, {"CFFEX.IF2503": 110}, {"CFFEX.IF2503": 10}, datetime(2025, 1, 2, 15)
    )
    assert pnl == expected
    assert ledger.balance() == 10000 + expected
    assert position.avg_price == 110
    assert position.entry_price == 100
    assert position.unrealized_pnl == 0
    assert (position.td_quantity, position.yd_quantity) == (0, 1)
    result = accounting.apply(
        fill("close", close_side, "CLOSE_YESTERDAY", 115, 3),
        multiplier=10,
        margin_rate=0.1,
    )
    assert result.realized_pnl == expected / 2
    assert result.capital == 10000 + expected * 1.5
    assert not manager.get_all_positions()
    assert [entry.entry_type for entry in ledger.entries()] == [
        EntryType.INIT,
        EntryType.COMMISSION,
        EntryType.SETTLEMENT,
        EntryType.COMMISSION,
        EntryType.FILL_PNL,
    ]


def test_missing_settlement_does_not_mutate_inventory_or_ledger() -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    manager.update(fill("open", "BUY", "OPEN", 100, 2), multiplier=10)
    with pytest.raises(ValueError):
        settle_day(manager, ledger, {}, {"CFFEX.IF2503": 10}, datetime(2025, 1, 2, 15))
    position = manager.get_all_positions()[0]
    assert (position.avg_price, position.td_quantity, position.yd_quantity) == (100, 1, 0)
    assert ledger.balance() == 10000


def test_zero_pnl_rolls_position_without_ledger_entry() -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    manager.update(fill("open", "BUY", "OPEN", 100, 2), multiplier=10)
    assert (
        settle_day(
            manager, ledger, {"CFFEX.IF2503": 100}, {"CFFEX.IF2503": 10}, datetime(2025, 1, 2, 15)
        )
        == 0
    )
    assert manager.get_all_positions()[0].yd_quantity == 1
    assert len(ledger.entries()) == 1


@pytest.mark.parametrize("invalid", [True, False, float("nan"), float("inf"), 0, -1])
def test_invalid_price_does_not_mutate(invalid: float) -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    manager.update(fill("open", "BUY", "OPEN", 100, 2), multiplier=10)
    with pytest.raises(ValueError):
        settle_day(
            manager,
            ledger,
            {"CFFEX.IF2503": invalid},
            {"CFFEX.IF2503": 10},
            datetime(2025, 1, 2, 15),
        )
    position = manager.get_all_positions()[0]
    assert (position.avg_price, position.td_quantity, position.yd_quantity) == (100, 1, 0)
    assert len(ledger.entries()) == 1
    assert ledger.balance() == 10000


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_explicit_rates_revalue_gross_leg_margin(side: str) -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    manager.update(fill("open", side, "OPEN", 100, 2), multiplier=10, margin_rate=0.1)
    settle_day(
        manager,
        ledger,
        {"CFFEX.IF2503": 110},
        {"CFFEX.IF2503": 10},
        datetime(2025, 1, 2, 15),
        margin_rates={"CFFEX.IF2503": 0.2},
    )
    assert manager.get_all_positions()[0].margin == 220


def test_revaluation_preserves_account_larger_side_aggregation() -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    manager.update(fill("long", "BUY", "OPEN", 100, 2), multiplier=10, margin_rate=0.1)
    manager.update(fill("short", "SELL", "OPEN", 100, 2), multiplier=10, margin_rate=0.1)
    settle_day(
        manager,
        ledger,
        {"CFFEX.IF2503": 110},
        {"CFFEX.IF2503": 10},
        datetime(2025, 1, 2, 15),
        margin_rates={"CFFEX.IF2503": 0.2},
    )
    positions = manager.get_all_positions()
    assert [position.margin for position in positions] == [220, 220]
    assert account_collateral_margin(positions, margin_basis="cffex_index_larger_side") == 220
    assert account_collateral_margin(positions, margin_basis="gross") == 440


@pytest.mark.parametrize("rate", [0, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_rate_rejected_without_mutation(rate: float) -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    manager.update(fill("open", "BUY", "OPEN", 100, 2), multiplier=10, margin_rate=0.1)
    position = manager.get_all_positions()[0]
    before = position.model_dump()
    with pytest.raises(ValueError):
        settle_day(
            manager,
            ledger,
            {"CFFEX.IF2503": 110},
            {"CFFEX.IF2503": 10},
            datetime(2025, 1, 2, 15),
            margin_rates={"CFFEX.IF2503": rate},
        )
    assert position.model_dump() == before
    assert len(ledger.entries()) == 1


def test_missing_rate_rejected_without_mutation() -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    manager.update(fill("open", "BUY", "OPEN", 100, 2), multiplier=10, margin_rate=0.1)
    position = manager.get_all_positions()[0]
    before = position.model_dump()
    with pytest.raises(ValueError):
        settle_day(
            manager,
            ledger,
            {"CFFEX.IF2503": 110},
            {"CFFEX.IF2503": 10},
            datetime(2025, 1, 2, 15),
            margin_rates={},
        )
    assert position.model_dump() == before
    assert len(ledger.entries()) == 1


def test_without_rates_preserves_existing_margin() -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    manager.update(fill("open", "BUY", "OPEN", 100, 2), multiplier=10, margin_rate=0.1)
    settle_day(
        manager,
        ledger,
        {"CFFEX.IF2503": 110},
        {"CFFEX.IF2503": 10},
        datetime(2025, 1, 2, 15),
    )
    assert manager.get_all_positions()[0].margin == 100
