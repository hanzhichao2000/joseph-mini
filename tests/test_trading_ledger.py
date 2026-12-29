from datetime import datetime

import pytest
from pydantic import ValidationError

from joseph_mini.trading.ledger import EntryType, LedgerStore


def test_order_balances_filters_and_copy() -> None:
    t1 = datetime(2024, 1, 2, 9)
    t2 = datetime(2024, 1, 2, 10)
    store = LedgerStore(1000, init_timestamp=t1)
    pnl = store.append(EntryType.FILL_PNL, 200, symbol="IF", timestamp=t2, source_id="f1")
    fee = store.append(EntryType.COMMISSION, -5, symbol="IF", source_id="f1")
    store.append(EntryType.SETTLEMENT, -20, symbol="IH")
    entries = store.entries()
    assert [e.entry_id for e in entries] == ["L000001", "L000002", "L000003", "L000004"]
    assert [e.balance_after for e in entries] == [1000, 1200, 1195, 1175]
    assert store.balance() == 1175
    assert store.entries_for_symbol("IF") == [pnl, fee]
    assert store.entries_between(t2, t2) == entries[1:]
    entries.clear()
    assert len(store.entries()) == 4
    with pytest.raises(ValidationError):
        pnl.amount = 1


def test_reset_carries_balance_sequence_and_clock() -> None:
    t1 = datetime(2024, 1, 2, 9)
    t2 = datetime(2024, 1, 3, 9)
    store = LedgerStore(100, init_timestamp=t1)
    store.append(EntryType.CORRECTION, -10, timestamp=t2)
    store.reset()
    carry = store.entries()[0]
    assert (
        carry.entry_id,
        carry.timestamp,
        carry.entry_type,
        carry.amount,
        carry.balance_after,
    ) == ("L000003", t2, EntryType.INIT, 90, 90)
    assert carry.note == "Day boundary carry-forward"
    assert store.append(EntryType.COMMISSION, -2).entry_id == "L000004"
    assert store.balance() == 88


def test_default_clock_and_explicit_reset_clock() -> None:
    store = LedgerStore(1)
    assert store.entries()[0].timestamp == datetime.min
    timestamp = datetime(2024, 2, 1)
    store.reset(timestamp=timestamp)
    assert store.append(EntryType.FILL_PNL, 2).timestamp == timestamp
    assert store.balance() == 3


@pytest.mark.parametrize("capital", [-1, float("nan"), float("inf"), -float("inf")])
def test_initial_capital_rejects_invalid_amounts(capital) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        LedgerStore(capital)


def test_zero_initial_capital_is_a_valid_opening() -> None:
    opening = LedgerStore(0).entries()[0]
    assert (opening.entry_type, opening.amount, opening.balance_after) == (EntryType.INIT, 0, 0)
