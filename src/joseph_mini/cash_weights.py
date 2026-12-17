"""Weight execution for independent, close-settled cash accounts."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from sys import float_info
from typing import Protocol

from joseph_mini.cash import _amount, settle
from joseph_mini.cash_batch import CashSession


class CashGateway(Protocol):
    def quote(
        self, *, symbol: str, previous_day: date, day: date, close: Decimal, quantity: int
    ) -> tuple[Decimal, Decimal]: ...


@dataclass(frozen=True)
class CashAccountPlan:
    """A decision returns None to hold, or target weights on a review day."""

    previous_day: date
    capital: float
    fee_bp: float
    decide: Callable[[date, date], Mapping[str, float] | None]
    gateway: CashGateway | None = None


@dataclass(frozen=True)
class CashWeightDay:
    day: date
    nav: float
    cash: float
    receivable: float
    holdings: Mapping[str, int]
    fees: float


def run_cash_weights(sessions: Iterable[CashSession], plan: CashAccountPlan) -> list[CashWeightDay]:
    """Execute prior-close decisions at each next close, without borrowing.

    A suspended holding or target postpones the entire rebalance. Cash dividends
    are receivables until their payment session and cannot fund purchases.
    """
    cash = _amount(plan.capital)
    rate = _amount(plan.fee_bp) / 10000
    if not cash or rate >= 1:
        raise ValueError("Expected positive capital and fee below 10000 bp")
    units: dict[str, int] = {}
    pending: dict[date, Decimal] = {}
    previous = plan.previous_day
    result = []
    for row in sessions:
        if row.day <= previous or any(day < row.day for day in pending):
            raise ValueError("Expected increasing sessions including dividend payment dates")
        decision = plan.decide(previous, row.day)
        weights: dict[str, Decimal] | None = None
        if decision is not None:
            weights = {}
            for symbol, value in decision.items():
                if not isinstance(symbol, str) or not symbol:
                    raise ValueError("Expected nonempty symbols")
                weight = _amount(value)
                if weight:
                    weights[symbol] = weight
            total = sum(weights.values(), Decimal(0))
            if total > 1:
                if total - 1 > Decimal(str(8 * float_info.epsilon)):
                    raise ValueError("Weights exceed one")
                weights = {symbol: weight / total for symbol, weight in weights.items()}
        for symbol, count in list(units.items()):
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
            if marked.shares:
                units[symbol] = marked.shares
            else:
                del units[symbol]
            if marked.dividend:
                pay = row.pay_dates.get(symbol, row.day)
                if pay < row.day:
                    raise ValueError("Payment precedes ex-date")
                pending[pay] = pending.get(pay, Decimal(0)) + _amount(marked.dividend)
        cash += pending.pop(row.day, Decimal(0))
        symbols = set(units) | (set(weights) if weights is not None else set())
        prices = {s: _amount(row.prices.get(s, 0)) for s in symbols}
        if not all(prices.values()):
            raise ValueError("Missing closing price")
        wealth = cash + sum((prices[s] * n for s, n in units.items()), Decimal(0))
        fees = Decimal(0)
        # A repeated fully invested single-asset target preserves existing units.
        unchanged_single = (
            weights is not None
            and len(weights) == 1
            and len(units) == 1
            and set(weights) == set(units)
            and next(iter(weights.values())) == 1
        )
        if weights is not None and not unchanged_single and not symbols.intersection(row.suspended):

            def target_at(budget: Decimal) -> dict[str, int]:
                return {s: int(budget * w // prices[s]) for s, w in weights.items()}  # noqa: B023

            def cost(target: dict[str, int]) -> tuple[Decimal, Decimal, Decimal]:
                invested = sum((prices[s] * n for s, n in target.items()), Decimal(0))  # noqa: B023
                if plan.gateway is None:
                    turnover = sum(
                        (prices[s] * abs(target.get(s, 0) - units.get(s, 0)) for s in symbols),  # noqa: B023
                        Decimal(0),
                    )
                    return invested, turnover * rate, turnover * rate
                costs = Decimal(0)
                commissions = Decimal(0)
                for s in symbols:  # noqa: B023
                    quantity = target.get(s, 0) - units.get(s, 0)  # noqa: B023
                    notional, commission = plan.gateway.quote(
                        symbol=s,
                        previous_day=previous,  # noqa: B023
                        day=row.day,  # noqa: B023
                        close=prices[s],  # noqa: B023
                        quantity=quantity,
                    )
                    costs += notional - prices[s] * quantity + commission  # noqa: B023
                    commissions += commission
                return invested, costs, commissions

            full_target = target_at(wealth)
            full_invested, full_fee, _ = cost(full_target)
            if full_invested + full_fee <= wealth:
                target = full_target
            else:
                low, high = Decimal(0), wealth
                # Fixed iterations bound rounding error below a share for ordinary inputs.
                for _ in range(128):
                    mid = (low + high) / 2
                    invested, fee, _ = cost(target_at(mid))
                    if invested + fee <= wealth:
                        low = mid
                    else:
                        high = mid
                target = target_at(low)
            invested, trading_cost, fees = cost(target)
            cash = wealth - invested - trading_cost
            units = {s: n for s, n in target.items() if n}
            wealth -= trading_cost
        result.append(
            CashWeightDay(
                row.day,
                float(wealth + sum(pending.values())),
                float(cash),
                float(sum(pending.values())),
                dict(units),
                float(fees),
            )
        )
        previous = row.day
    return result
