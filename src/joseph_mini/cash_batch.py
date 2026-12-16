"""Offline single-position strategies with next-session close execution."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date

from joseph_mini.cash import Settlement, settle


@dataclass(frozen=True)
class CashSession:
    day: date
    prices: Mapping[str, float]
    dividends: Mapping[str, float]
    splits: Mapping[str, float]
    pay_dates: Mapping[str, date] = field(default_factory=dict)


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
    pending: dict[date, float] = {}
    ledger = []
    for session in sessions:
        day = session.day
        if day <= previous_day or any(d < day for d in pending):
            raise ValueError("Expected increasing sessions including dividend payment dates")
        decision = decide(previous_day, day)
        target = held if decision is None else decision
        paid = pending.pop(day, 0.0)
        cash += paid
        dividends = session.dividends
        if held and held in session.pay_dates:
            payment = session.pay_dates[held]
            if payment < day:
                raise ValueError("Payment precedes ex-date")
            if payment > day:
                amount = dividends[held]
                if not 0 <= amount < float("inf"):
                    raise ValueError("Invalid deferred dividend")
                pending[payment] = pending.get(payment, 0.0) + shares * amount
                dividends = {held: 0.0}
        fill = settle(
            cash, held, shares, target, session.prices, dividends, session.splits, fee_bp, slip_bp
        )
        if paid:
            fill = replace(fill, dividend=fill.dividend + paid)
        cash, held, shares = fill.cash, fill.symbol, fill.shares
        ledger.append(
            CashDay(
                day,
                previous_day if decision is not None else None,
                target,
                fill,
                sum(pending.values(), 0.0),
            )
        )
        previous_day = day
    return ledger
