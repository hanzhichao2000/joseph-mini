"""Read-only historical portfolio diagnostics on admitted daily observations."""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from statistics import fmean, stdev

from joseph_dal.daily_inputs import DailyReport
from joseph_dal.demand import DailyInput, DailyWindow, plan_daily


@dataclass(frozen=True)
class PortfolioVolatility:
    """Sample volatility of daily simple returns, rebalanced to equal weights each day."""

    source: str
    version: str
    symbols: tuple[str, ...]
    returns: int

    def __post_init__(self) -> None:
        if type(self.returns) is not int or self.returns < 2:
            raise ValueError("sample volatility requires at least two daily returns")
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("portfolio symbols must be nonempty and unique")
        self.window()

    def window(self) -> DailyWindow:
        closes = DailyInput(self.source, self.version, ("close",), self.symbols)
        return DailyWindow(DailyWindow(closes, 2), self.returns)

    def calculate(
        self,
        report: DailyReport,
        *,
        consumer: str,
        sessions: Sequence[date],
        evaluation: date,
        cutoff: datetime,
    ) -> float:
        """Compute unannualized volatility using only the requested, complete decision."""
        plan = plan_daily(
            {consumer: [self.window()]}, sessions=sessions, cutoffs={evaluation: cutoff}
        )
        if plan.issues or len(plan.groups) != 1:
            raise ValueError("insufficient portfolio history")
        group = plan.groups[0]
        prices: dict[tuple[str, date], float] = {}
        for row in report.rows_for(consumer, evaluation):
            key = (row.symbol, row.day)
            if (
                row.source != self.source
                or row.version != self.version
                or row.cutoff != group.cutoff
                or row.fields != ("close",)
                or key in prices
            ):
                raise ValueError("unexpected portfolio observation")
            close = row.values.get("close")
            if (
                isinstance(close, bool)
                or not isinstance(close, (float, int))
                or not isfinite(close)
                or close <= 0
            ):
                raise ValueError("positive finite closes required")
            prices[key] = close
        if prices.keys() != group.keys:
            raise ValueError("incomplete or mismatched portfolio coverage")

        days = sorted({day for _, day in prices})
        daily = [
            fmean(prices[s, today] / prices[s, yesterday] - 1 for s in self.symbols)
            for yesterday, today in itertools.pairwise(days)
        ]
        if not all(map(isfinite, daily)):
            raise ValueError("nonfinite portfolio returns")
        return stdev(daily)
