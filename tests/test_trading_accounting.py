from datetime import date, datetime

import pytest

from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.ledger import EntryType, LedgerStore
from joseph_mini.trading.models import Fill
from joseph_mini.trading.position import PositionManager


def make_fill(
    fill_id: str, side: str, offset: str, price: float, quantity: float, fee: float = 0
) -> Fill:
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
            "fee": fee,
        }
    )


def test_open_and_partial_close_update_fees_pnl_ledger_and_margin() -> None:
    ledger = LedgerStore(10000)
    positions = PositionManager()
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=positions)
    opening = accounting.apply(
        make_fill("f1", "BUY", "OPEN", 100, 2, fee=20),
        multiplier=10,
        margin_rate=0.1,
    )
    assert opening.commission == 20
    assert opening.capital == 9980
    assert opening.frozen_margin == 200
    closing = accounting.apply(
        make_fill("f2", "SELL", "CLOSE_TODAY", 110, 1, fee=22),
        multiplier=10,
        margin_rate=0.1,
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
        )
    assert ledger.balance() == 10000
    assert len(ledger.entries()) == 1


def test_group_margin_failure_occurs_after_fill_is_booked() -> None:
    ledger = LedgerStore(10000)
    manager = PositionManager()
    accounting = FuturesFillAccounting(
        ledger=ledger, position_manager=manager, margin_basis="cffex_index_larger_side"
    )
    fill = make_fill("outside", "BUY", "OPEN", 100, 1, fee=10).model_copy(
        update={"symbol": "SHFE.RB2503"}
    )

    with pytest.raises(ValueError, match="outside the qualified CFFEX"):
        accounting.apply(
            fill,
            multiplier=10,
            margin_rate=0.1,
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
    for fill in (make_fill("a", "BUY", "OPEN", 100, 2), make_fill("b", "SELL", "OPEN", 100, 1)):
        result = accounting.apply(fill, multiplier=10, margin_rate=0.1)
    assert result.frozen_margin == 200
    result = accounting.apply(
        make_fill("c", "SELL", "CLOSE", 100, 2),
        multiplier=10,
        margin_rate=0.1,
    )
    assert result.frozen_margin == 100
    assert result.realized_pnl == 0
    assert len(ledger.entries()) == 4
    assert result.positions[0].direction == "SHORT"
    assert result.updated_position.quantity == 0
    assert result.updated_position.margin == 0


def test_funded_trade_cash_and_fee_are_booked_once_without_variation():
    ledger = LedgerStore(101)
    positions = PositionManager()
    account = FuturesFillAccounting(ledger=ledger, position_manager=positions, funded=True)
    buy = make_fill("buy", "BUY", "OPEN", 10, 10, fee=1).model_copy(
        update={"symbol": "NYSE_ARCA.SPY"}
    )
    first = account.apply(buy, multiplier=1, margin_rate=0)
    assert first.frozen_margin == first.capital == 0
    assert account.apply(buy, multiplier=1, margin_rate=0) is first
    positions.rollover()
    sell = make_fill("sell", "SELL", "CLOSE", 12, 4, fee=1).model_copy(
        update={
            "symbol": buy.symbol,
            "timestamp": datetime(2025, 1, 3, 10),
            "trading_date": date(2025, 1, 3),
        }
    )
    result = account.apply(sell, multiplier=1, margin_rate=0)
    assert result.realized_pnl == 8
    assert result.capital == 47
    assert result.positions[0].quantity == 6
    assert [e.amount for e in ledger.entries()] == [101, -100, -1, 48, -1]


@pytest.mark.parametrize("side,qty", [("SELL", 1), ("BUY", 1.5), ("BUY", 10)])
def test_invalid_funded_fill_is_atomic(side, qty):
    ledger = LedgerStore(100)
    positions = PositionManager()
    account = FuturesFillAccounting(ledger=ledger, position_manager=positions, funded=True)
    order = make_fill("open", side, "OPEN", 10, qty, fee=1).model_copy(
        update={"symbol": "NYSE_ARCA.SPY"}
    )
    with pytest.raises(ValueError):
        account.apply(order, multiplier=1, margin_rate=0)
    assert not positions.get_all_positions()
    assert len(ledger.entries()) == 1


@pytest.mark.parametrize("balance,price,qty,fee", [(100.01, 100, 1, 0.01), (0.3, 0.1, 3, 0)])
def test_exact_cash_budget(balance, price, qty, fee):
    ledger = LedgerStore(balance)
    account = FuturesFillAccounting(ledger=ledger, position_manager=PositionManager(), funded=True)
    buy = make_fill("buy", "BUY", "OPEN", price, qty, fee=fee).model_copy(
        update={"symbol": "NYSE_ARCA.SPY"}
    )
    assert account.apply(buy, multiplier=1, margin_rate=0).capital == 0


def test_checked_ledger_keeps_decimal_fees_and_exact_weighted_basis_across_days():
    from fractions import Fraction

    from joseph_mini.trading.settlement import settle_day

    ledger = LedgerStore(500.40)
    ledger.enable_checked_precision()
    manager = PositionManager()
    manager.enable_checked_precision()
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=manager)
    first = make_fill("one", "BUY", "OPEN", 100, 2, fee=0.16)
    accounting.apply(first, multiplier=10, margin_rate=0.1)
    assert ledger.balance() == 500.24
    accounting.apply(first, multiplier=10, margin_rate=0.1)
    assert ledger.balance() == 500.24
    accounting.apply(make_fill("two", "BUY", "OPEN", 100.01, 1), multiplier=10, margin_rate=0.1)
    position = manager.get_all_positions()[0]
    assert manager.checked_price(position) == Fraction(30001, 300)
    result = accounting.apply(
        make_fill("close", "SELL", "CLOSE_TODAY", 100.02, 1), multiplier=10, margin_rate=0.1
    )
    assert result.realized_pnl == float(Fraction(1, 6))
    before = ledger.balance()
    snapshot = ledger._fork()
    snapshot.append(EntryType.COMMISSION, -0.08)
    assert ledger.balance() == before
    settle_day(
        manager,
        ledger,
        {position.symbol: 100.03},
        {position.symbol: 10},
        datetime(2025, 1, 2, 15),
        margin_rates={position.symbol: 0.1},
    )
    assert manager.checked_price(manager.get_all_positions()[0]) == Fraction("100.03")
    assert manager.get_all_positions()[0].yd_quantity == 2
    assert ledger.balance() == 500.94


@pytest.mark.parametrize("initial,required", [(500.40, 500.24), (500.37, 500.29)])
def test_checked_cash_keeps_predecessor_below_required_after_fee(initial, required):
    from fractions import Fraction
    from math import inf, nextafter

    fee = 0.16 if initial == 500.40 else 0.08
    exact = LedgerStore(initial)
    exact.enable_checked_precision()
    exact.append(EntryType.COMMISSION, -fee)
    assert Fraction(str(exact.balance())) == Fraction(str(required))
    short = LedgerStore(nextafter(initial, -inf))
    short.enable_checked_precision()
    short.append(EntryType.COMMISSION, -fee)
    assert Fraction(str(short.balance())) < Fraction(str(required))


def test_checked_cash_never_rounds_exact_fraction_up_at_float_boundary():
    from fractions import Fraction

    ledger = LedgerStore(1)
    ledger.enable_checked_precision()
    ledger.append(EntryType.FILL_PNL, -Fraction(2, 7))
    assert Fraction(str(ledger.balance())) <= Fraction(5, 7)
    assert ledger.balance() < float(Fraction(5, 7))
    ledger.append(EntryType.FILL_PNL, Fraction(2, 7))
    assert ledger.balance() == 1
