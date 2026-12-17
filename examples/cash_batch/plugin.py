"""A local input adapter using only prices observed by the previous close."""

from datetime import date

from joseph_mini.cash_batch import CashSession


def build(config, factors, strategies, portfolios):
    sessions = [
        CashSession(date(2024, 1, 2), {"A": 10, "B": 20}, {}, {}),
        CashSession(date(2024, 1, 3), {"A": 11, "B": 19}, {"A": 0, "B": 0}, {"A": 1, "B": 1}),
    ]
    prior = date(2023, 12, 29)
    history = {"A": [8, 10], "B": [19, 20]}

    def callback(name, rule):
        def decide(previous, day):
            if previous != prior:
                return None
            trend = factors[rule.factor]
            scores = {s: trend.compute(values) for s, values in history.items()}
            return portfolios[name].allocate(rule.select(scores, granularity="asset"), {})

        return decide

    return sessions, prior, {name: callback(name, rule) for name, rule in strategies.items()}


def validate_cash_universe(config):
    return all(item["symbol"] in {"A", "B"} for item in config["universe"])


build.validate_cash_universe = validate_cash_universe
DAILY_INPUTS = {"synthetic": build}
