"""Synthetic example of an external cash-plan factory."""

from datetime import date

from joseph_mini.cash_batch import CashSession
from joseph_mini.cash_cli import CashBatchInput
from joseph_mini.cash_weights import CashAccountPlan


def build(config):
    sessions = [
        CashSession(date(2024, 1, 2), {"A": 10, "B": 20}, {}, {}),
        CashSession(date(2024, 1, 3), {"A": 11, "B": 19}, {"A": 0, "B": 0}, {"A": 1, "B": 1}),
    ]
    prior = date(2023, 12, 29)

    def strategy(previous, day):
        # Production adapters must restrict signals to data available on previous.
        return {"A": 0.5, "B": 0.5} if previous == prior else None

    def benchmark(previous, day):
        return {"A": 1.0} if previous == prior else None

    def account(decide):
        return CashAccountPlan(
            prior, config["account"]["initial_capital"], config["fee_bp"], decide
        )

    return CashBatchInput(
        sessions, {"strategy": account(strategy), "benchmark": account(benchmark)}
    )
