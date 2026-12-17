"""Equal-weight benchmark for the offline daily cash engine."""

from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from decimal import Decimal

from joseph_mini.cash import _amount, settle
from joseph_mini.cash_batch import CashSession


def run_equal_weight(
    sessions: Iterable[CashSession],
    allocations: Mapping[date, Sequence[str]],
    *,
    capital: float,
    fee_bp: float,
) -> dict[date, float]:
    """Daily equity for a fully funded, whole-unit benchmark.

    Supply eligible symbols keyed by execution close, decided in advance.
    Reinvest available cash only at reviews. A halt skips the whole rebalance.
    """
    cash = _amount(capital)
    rate = _amount(fee_bp) / 10000
    if not cash or rate >= 1:
        raise ValueError("Expected positive capital and costs below 10000 bp")
    units: dict[str, int] = {}
    pending: dict[date, Decimal] = {}
    result: dict[date, float] = {}
    previous = None
    for row in sessions:
        day = row.day
        if previous is not None and day <= previous:
            raise ValueError("Expected increasing sessions")
        previous = day
        for symbol, count in units.items():
            marked = settle(
                0,
                symbol,
                count,
                symbol,
                row.prices,
                row.dividends,
                row.splits,
                0,
                split_rounding=row.split_rounding.get(symbol),
            )
            units[symbol] = marked.shares
            if marked.dividend:
                pay = row.pay_dates.get(symbol, day)
                if pay < day:
                    raise ValueError("Payment precedes ex-date")
                pending[pay] = pending.get(pay, Decimal(0)) + _amount(marked.dividend)
        cash += pending.pop(day, Decimal(0))
        if any(d < day for d in pending):
            raise ValueError("Missing payment session")
        members = allocations.get(day, ())
        if day in allocations and (not members or len(set(members)) != len(members)):
            raise ValueError("Expected distinct nonempty holdings")
        symbols = set(units).union(members)
        prices = {s: _amount(row.prices.get(s, 0)) for s in symbols}
        if not all(prices.values()):
            raise ValueError("Missing closing price")
        wealth = cash + sum(prices[s] * n for s, n in units.items())
        if members and not symbols.intersection(row.suspended):
            # Cost increases with the common budget, even for net sales.
            low, high = Decimal(0), wealth / len(members)
            budget = high
            while True:
                target = {s: int(budget // prices[s]) for s in members}
                turnover = sum(prices[s] * abs(target.get(s, 0) - units.get(s, 0)) for s in symbols)
                invested = sum(prices[s] * n for s, n in target.items())
                cost = turnover * rate
                if invested + cost <= wealth:
                    low = budget
                    if all((target[s] + 1) * prices[s] > high for s in members):
                        break
                else:
                    high = max(prices[s] * n for s, n in target.items()).next_minus()
                budget = (high + low) / 2
            cash = wealth - invested - cost
            units = {s: n for s, n in target.items() if n}
            wealth -= cost
        result[day] = float(wealth + sum(pending.values()))
    if set(allocations).difference(result):
        raise ValueError("Rebalance outside the session calendar")
    return result
