"""Bind one trusted checked-session factory to a frozen fee window."""

from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Any

from joseph_dal.execution_costs import CostRecord


class FrozenFeeBinding:
    def __init__(self, factory: Any, inputs: Any, *, start: datetime, end: datetime) -> None:
        self._factory = factory
        self._inputs = inputs
        revision: Any = getattr(inputs, "revision", None)
        window_start: Any = getattr(inputs, "window_start", None)
        window_end: Any = getattr(inputs, "window_end", None)
        from joseph_mini.batch_tick_costs import FrozenResearchTickCosts

        self._research = type(inputs) is FrozenResearchTickCosts
        self._terms: dict[str, tuple[Any, ...]] = {}
        self._records: dict[tuple[str, date], tuple[Any, ...]] = {}
        if (
            not isinstance(revision, str)
            or not revision.strip()
            or not callable(getattr(inputs, "cost", None))
            or not isinstance(window_start, datetime)
            or not isinstance(window_end, datetime)
            or not isinstance(start, datetime)
            or not isinstance(end, datetime)
            or any(value.utcoffset() is None for value in (window_start, window_end, start, end))
            or not (window_start.tzinfo == window_end.tzinfo == start.tzinfo == end.tzinfo)
            or not window_start <= start <= end <= window_end
        ):
            raise ValueError("invalid or uncovered frozen fee window")
        self.revision: str = revision
        self.window_start: datetime = window_start
        self.window_end: datetime = window_end
        self.checked_start = start
        self.checked_end = end
        self.verify(start)
        self.verify(end)

    def uses(self, inputs: Any) -> bool:
        return inputs is self._inputs

    def verify(self, at: datetime) -> None:
        if (
            getattr(self._factory, "cost_inputs", None) is not self._inputs
            or getattr(self._inputs, "revision", None) != self.revision
            or getattr(self._inputs, "window_start", None) != self.window_start
            or getattr(self._inputs, "window_end", None) != self.window_end
            or not isinstance(at, datetime)
            or at.utcoffset() is None
            or at.tzinfo != self.window_start.tzinfo
            or not self.checked_start <= at <= self.checked_end
        ):
            raise ValueError("frozen fee identity, revision or window changed")

    def verify_record(self, symbol: str, trading_day: date, at: datetime, record: Any) -> None:
        self.verify(at)
        if self._research:
            self._verify_research_record(symbol, trading_day, at, record)
            return
        known_at = getattr(record, "known_at", None)
        if (
            not isinstance(record, CostRecord)
            or record.symbol != symbol
            or getattr(record, "trading_date", None) != trading_day
            or not isinstance(known_at, datetime)
            or known_at.utcoffset() is None
            or known_at.tzinfo != self.window_start.tzinfo
            or known_at > self.window_start
        ):
            raise ValueError("missing, mismatched or late frozen fee record")
        rates: tuple[Any, ...] = tuple(
            getattr(record, name, None) for name in ("rate", "close_rate", "close_today_rate")
        )
        if any(
            type(value) not in (int, float) or not isfinite(value) or value != 0 for value in rates
        ):
            raise ValueError("frozen fee rates must be explicitly zero")
        fixed: tuple[Any, ...] = tuple(
            getattr(record, name, None)
            for name in ("fixed_per_lot", "close_fixed_per_lot", "close_today_fixed_per_lot")
        )
        multiplier: Any = getattr(record, "multiplier", None)
        if type(multiplier) not in (int, float) or not isfinite(multiplier) or multiplier <= 0:
            raise ValueError("invalid frozen fee multiplier")
        for value in fixed:
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("invalid frozen per-lot fee")
            try:
                numerator, denominator = Decimal(str(value)).as_integer_ratio()
                if numerator * 100 % denominator:
                    raise ValueError("frozen per-lot fees must be whole cents")
            except InvalidOperation as exc:
                raise ValueError("invalid frozen per-lot fee") from exc
        signature = tuple(float(value) for value in (*rates, *fixed, multiplier))
        previous = self._terms.setdefault(symbol, signature)
        if previous != signature:
            raise ValueError("frozen contract fees or multiplier changed")
        record_signature = (known_at, *signature)
        previous_record = self._records.setdefault((symbol, trading_day), record_signature)
        if previous_record != record_signature:
            raise ValueError("frozen daily fee record changed")

    def _verify_research_record(
        self, symbol: str, trading_day: date, at: datetime, record: Any
    ) -> None:
        from joseph_mini.batch_tick_costs import ResearchCostRecord

        if (
            getattr(self._inputs, "research_mode", None) != "im-b"
            or getattr(self._inputs, "research_assumption_id", None) != "im-b"
            or getattr(self._inputs, "research_availability_validated", None) is not True
            or type(record) is not ResearchCostRecord
            or self._inputs._records.get((symbol, trading_day)) is not record
            or record.symbol != symbol
            or record.trading_date != trading_day
            or not record.effective_from <= at < record.effective_until
            or at < record.research_available_at
        ):
            raise ValueError("unverified or mismatched frozen research fee record")
        previous = self._records.setdefault((symbol, trading_day), (record,))
        if previous != (record,):
            raise ValueError("frozen daily research fee record changed")
