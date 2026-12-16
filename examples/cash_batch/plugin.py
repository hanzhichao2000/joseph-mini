"""Synthetic local implementations of the component and provider contracts."""
from datetime import date
from decimal import Decimal

from joseph_mini.cash_batch import CashSession


class Momentum:
    def __init__(self, lookback):
        self.lookback = lookback

    def compute(self, closes):
        return closes[-1] / closes[0] - 1


class TopK:
    def __init__(self, factor, k, threshold, rebalance_interval):
        self.factor, self.k = factor, k
        self.threshold, self.rebalance_interval = threshold, rebalance_interval

    def select(self, scores):
        return sorted((s for s in scores if scores[s] > self.threshold),
                      key=lambda s: scores[s], reverse=True)[:self.k]


class EqualWeight:
    factor = None

    def allocate(self, selected, vols):
        return {s: 1 / len(selected) for s in selected} if selected else {}


class CashBarGateway:
    def __init__(self, *, fill_timing="next_close", commission_bp=5, slippage_bp=0):
        self.commission = Decimal(str(commission_bp)) / 10000
        self.slippage = Decimal(str(slippage_bp)) / 10000
        if fill_timing != "next_close" or not (0 <= self.commission < 1 and 0 <= self.slippage < 1):
            raise ValueError("invalid gateway settings")

    def quote(self, *, symbol, previous_day, day, close, quantity):
        if not symbol or previous_day >= day or not close.is_finite() or close <= 0:
            raise ValueError("invalid quote")
        notional = close * quantity * (1 + self.slippage if quantity > 0 else 1 - self.slippage)
        return notional, abs(notional) * self.commission


def build(config, factors, strategies, portfolios):
    sessions = [
        CashSession(date(2024, 1, 2), {"A": 10, "B": 20}, {}, {}),
        CashSession(date(2024, 1, 3), {"A": 11, "B": 19}, {"A": 0, "B": 0}, {"A": 1, "B": 1}),
    ]
    prior = date(2023, 12, 29)
    def decide(previous, day):
        return {"A": 0.5, "B": 0.5} if previous == prior else None
    def benchmark(previous, day):
        return {"A": 1.0} if previous == prior else None
    return sessions, prior, {**{key: decide for key in strategies}, "benchmark": benchmark}


FACTORS = {"Momentum": Momentum}
STRATEGIES = {"TopK": TopK}
PORTFOLIOS = {"EqualWeight": EqualWeight}
CASH_GATEWAYS = {"CashBarGateway": CashBarGateway}
DAILY_INPUTS = {"synthetic": build}
