"""Offline single-position strategies with next-session close execution."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal

from joseph_mini.cash import Settlement, _amount, settle


@dataclass(frozen=True)
class CashSession:
    day: date
    prices: Mapping[str, float]
    dividends: Mapping[str, float]
    splits: Mapping[str, float]
    pay_dates: Mapping[str, date] = field(default_factory=dict)
    split_rounding: Mapping[str, str] = field(default_factory=dict)
    suspended: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CashDay:
    day: date
    signal: date | None
    target: str
    settlement: Settlement
    receivable: float


def run_cash_batch(
    sessions: Iterable[CashSession],
    decide: Callable[[date, date], str | None],
    *,
    previous_day: date,
    capital: float,
    fee_bp: float,
    slip_bp: float = 0,
) -> list[CashDay]:
    """Decide from the previous close and the next calendar date, before fills.

    None holds, "" exits. The caller supplies a complete calendar and limits
    its strategy history to previous_day. Pay dates default to the ex-date.
    Unpaid income remains in NAV after a sale but cannot finance purchases.
    """
    cash, held, shares = capital, "", 0
    pending: dict[date, Decimal] = {}
    ledger = []
    for session in sessions:
        day = session.day
        if day <= previous_day or any(d < day for d in pending):
            raise ValueError("Expected increasing sessions including dividend payment dates")
        decision = decide(previous_day, day)
        target = held if decision is None else decision
        paid = pending.pop(day, Decimal(0))
        cash = float(_amount(cash) + paid)
        dividends = session.dividends
        if held and held in session.pay_dates:
            payment = session.pay_dates[held]
            if payment < day:
                raise ValueError("Payment precedes ex-date")
            if payment > day:
                if held not in dividends:
                    raise ValueError(f"Missing dividend for {held}")
                amount = _amount(dividends[held])
                pending[payment] = pending.get(payment, Decimal(0)) + shares * amount
                dividends = {held: 0.0}
        blocked = held in session.suspended or target in session.suspended
        fill = settle(
            cash,
            held,
            shares,
            held if blocked else target,
            session.prices,
            dividends,
            session.splits,
            fee_bp,
            slip_bp,
            split_rounding=session.split_rounding.get(held),
        )
        if paid:
            fill = replace(fill, dividend=float(_amount(fill.dividend) + paid))
        cash, held, shares = fill.cash, fill.symbol, fill.shares
        ledger.append(
            CashDay(
                day,
                previous_day if decision is not None else None,
                target,
                fill,
                float(sum(pending.values())),
            )
        )
        previous_day = day
    return ledger
