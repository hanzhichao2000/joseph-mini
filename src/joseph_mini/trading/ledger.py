from __future__ import annotations

from copy import copy
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from math import isfinite

from pydantic import BaseModel, Field


class EntryType(StrEnum):
    DIVIDEND = "DIVIDEND"
    INIT = "INIT"
    TRADE_VALUE = "TRADE_VALUE"
    FILL_PNL = "FILL_PNL"
    COMMISSION = "COMMISSION"
    SETTLEMENT = "SETTLEMENT"
    CORRECTION = "CORRECTION"
    PORTFOLIO_TRANSFER = "PORTFOLIO_TRANSFER"


class LedgerEntry(BaseModel, frozen=True):
    entry_id: str = Field(..., description="Unique entry identifier")
    timestamp: datetime = Field(..., description="When this entry was recorded")
    entry_type: EntryType = Field(..., description="Type of capital mutation")
    amount: float = Field(..., description="Signed amount (positive=credit, negative=debit)")
    balance_after: float = Field(..., description="Running balance after this entry")
    source_id: str | None = Field(default=None, description="Associated fill_id")
    symbol: str | None = Field(default=None, description="Associated symbol")
    strategy_id: str | None = Field(default=None, description="Strategy ID (v1=None)")
    note: str = Field(default="", description="Optional note")


class LedgerStore:
    def __init__(self, initial_capital: float, init_timestamp: datetime | None = None) -> None:
        if not isfinite(initial_capital) or initial_capital < 0:
            raise ValueError("Initial capital must be finite and nonnegative")
        self._entries: list[LedgerEntry] = []
        self._balance: float = 0.0
        self._seq = 0
        self._last_ts = init_timestamp or datetime.min
        self._append_internal(
            EntryType.INIT, initial_capital, note="Initial capital", timestamp=self._last_ts
        )

    def append(
        self,
        entry_type: EntryType,
        amount: float | Decimal,
        *,
        source_id: str | None = None,
        symbol: str | None = None,
        strategy_id: str | None = None,
        note: str = "",
        timestamp: datetime | None = None,
    ) -> LedgerEntry:
        return self._append_internal(
            entry_type, amount, source_id, symbol, strategy_id, note, timestamp
        )

    def _fork(self) -> LedgerStore:
        """Copy the append/reset state while sharing immutable ledger entries."""
        result = copy(self)
        result._entries = self._entries.copy()
        return result

    def balance(self) -> float:
        return self._balance

    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    def entries_for_symbol(self, symbol: str) -> list[LedgerEntry]:
        return [entry for entry in self._entries if entry.symbol == symbol]

    def entries_between(self, start: datetime, end: datetime) -> list[LedgerEntry]:
        return [entry for entry in self._entries if start <= entry.timestamp <= end]

    def reset(self, *, timestamp: datetime | None = None) -> None:
        carry = self._balance
        self._entries.clear()
        self._balance = 0.0
        self._append_internal(
            EntryType.INIT,
            carry,
            note="Day boundary carry-forward",
            timestamp=timestamp or self._last_ts,
        )

    def _append_internal(
        self,
        entry_type: EntryType,
        amount: float | Decimal,
        source_id: str | None = None,
        symbol: str | None = None,
        strategy_id: str | None = None,
        note: str = "",
        timestamp: datetime | None = None,
    ) -> LedgerEntry:
        self._seq += 1
        if isinstance(amount, Decimal):
            self._balance = float(Decimal(str(self._balance)) + amount)
        else:
            self._balance += amount
        entry = LedgerEntry(
            entry_id=f"L{self._seq:06d}",
            timestamp=timestamp or self._last_ts,
            entry_type=entry_type,
            amount=float(amount),
            balance_after=self._balance,
            source_id=source_id,
            symbol=symbol,
            strategy_id=strategy_id,
            note=note,
        )
        self._last_ts = entry.timestamp
        self._entries.append(entry)
        return entry
