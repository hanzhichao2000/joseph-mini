from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, Inexact, localcontext

from joseph_mini.trading.models import Fill


@dataclass(frozen=True)
class Distribution:
    event_id: str
    symbol: str
    publication_date: date
    record_date: date
    ex_date: date
    payment_date: date
    amount_per_unit: Decimal


class SpotLedger:
    def __init__(self, initial_cash: Decimal) -> None:
        self._validate_decimal(initial_cash, nonnegative=True)
        self._cash = initial_cash
        self._positions: dict[str, Decimal] = {}
        self._fills: dict[str, Fill] = {}
        self._events: dict[str, Distribution] = {}
        self._entitlements: dict[str, Decimal] = {}
        self._receivables: dict[str, Decimal] = {}
        self._paid: set[str] = set()
        self._day: date | None = None
        self._activity_day: date | None = None
        self._published: dict[date, dict[str, object]] = {}

    @property
    def cash(self) -> Decimal:
        return self._cash

    def holding(self, symbol: str) -> Decimal:
        return self._positions.get(symbol, Decimal(0))

    @staticmethod
    def _validate_decimal(value: Decimal, *, nonnegative: bool = False) -> None:
        if not isinstance(value, Decimal) or not value.is_finite() or (nonnegative and value < 0):
            raise ValueError("invalid decimal")
        exponent = value.as_tuple().exponent
        if not isinstance(exponent, int) or len(value.as_tuple().digits) > 50 or abs(exponent) > 50:
            raise ValueError("decimal precision out of range")

    def add_distribution(self, event: Distribution, visible_on: date) -> None:
        self._validate_decimal(event.amount_per_unit, nonnegative=True)
        if (
            not event.event_id
            or not event.symbol
            or not event.publication_date <= event.record_date < event.ex_date <= event.payment_date
            or visible_on < event.publication_date
            or visible_on > event.record_date
            or (self._day is not None and visible_on <= self._day)
        ):
            raise ValueError("unavailable, late or invalid distribution")
        existing = self._events.get(event.event_id)
        if existing is not None and existing != event:
            raise ValueError("conflicting distribution")
        if self._activity_day is not None and visible_on < self._activity_day:
            raise ValueError("cannot introduce distribution in the past")
        self._events[event.event_id] = event
        self._activity_day = visible_on

    def apply_fill(self, fill: Fill) -> None:
        existing = self._fills.get(fill.fill_id)
        if existing is not None:
            if existing != fill:
                raise ValueError("conflicting fill")
            return
        fill = Fill.model_validate(fill.model_dump())
        if (
            fill.exact_quantity is None
            or fill.trading_date is None
            or (self._day is not None and fill.trading_date <= self._day)
        ):
            raise ValueError("exact quantity and unpublished trading day required")
        if self._activity_day is not None and fill.trading_date < self._activity_day:
            raise ValueError("cannot apply fill in the past")
        for event in self._events.values():
            if any(
                (self._day is None or milestone > self._day) and milestone < fill.trading_date
                for milestone in (event.record_date, event.ex_date, event.payment_date)
            ):
                raise ValueError("unpublished distribution date")
        units = Decimal(fill.exact_quantity)
        price = Decimal(str(fill.fill_price))
        fee = Decimal(str(fill.fee))
        for value in (units, price, fee):
            self._validate_decimal(value, nonnegative=True)
        if units <= 0 or price <= 0:
            raise ValueError("invalid fill economics")
        with localcontext() as ctx:
            ctx.prec = 256
            ctx.traps[Inexact] = True
            held = self._positions.get(fill.symbol, Decimal(0))
            principal = units * price
            if fill.side == "BUY":
                cash = self._cash - principal - fee
                position = held + units
            else:
                cash = self._cash + principal - fee
                position = held - units
            if cash < 0 or position < 0:
                raise ValueError("overdraft or oversell")
            self._cash = cash
            if position:
                self._positions[fill.symbol] = position
            else:
                self._positions.pop(fill.symbol, None)
            self._fills[fill.fill_id] = fill
            self._activity_day = fill.trading_date

    def publish(self, day: date, prices: Mapping[str, Decimal]) -> dict[str, object]:
        import copy

        if day in self._published:
            return copy.deepcopy(self._published[day])
        if self._activity_day is not None and day < self._activity_day:
            raise ValueError("cannot publish past date")
        for symbol in self._positions:
            if symbol not in prices:
                raise ValueError("missing price")
            self._validate_decimal(prices[symbol], nonnegative=True)
            if prices[symbol] <= 0:
                raise ValueError("invalid price")
        for event in self._events.values():
            for milestone in (event.record_date, event.ex_date, event.payment_date):
                if (self._day is None or milestone > self._day) and milestone < day:
                    raise ValueError("missed distribution date")
        with localcontext() as ctx:
            ctx.prec = 256
            ctx.traps[Inexact] = True
            entitlements = self._entitlements.copy()
            receivables = self._receivables.copy()
            paid = self._paid.copy()
            cash = self._cash
            for event in self._events.values():
                if day == event.record_date:
                    entitlements[event.event_id] = (
                        self._positions.get(event.symbol, Decimal(0)) * event.amount_per_unit
                    )
                if day == event.ex_date:
                    receivables[event.event_id] = entitlements[event.event_id]
                if day == event.payment_date and event.event_id not in paid:
                    cash += receivables.pop(event.event_id)
                    paid.add(event.event_id)
            nav = (
                cash
                + sum(receivables.values(), Decimal(0))
                + sum(
                    (units * prices[symbol] for symbol, units in self._positions.items()),
                    Decimal(0),
                )
            )
            rows: dict[str, object] = {
                "day": day.isoformat(),
                "positions": [
                    {"symbol": symbol, "exact_quantity": str(units)}
                    for symbol, units in sorted(self._positions.items())
                ],
                "cash": {"amount": str(cash)},
                "receivables": [
                    {"event_id": key, "amount": str(value)}
                    for key, value in sorted(receivables.items())
                ],
                "nav": {"amount": str(nav)},
            }
            self._cash, self._entitlements, self._receivables, self._paid = (
                cash,
                entitlements,
                receivables,
                paid,
            )
            self._day = day
            self._activity_day = day
            self._published[day] = copy.deepcopy(rows)
            return rows
