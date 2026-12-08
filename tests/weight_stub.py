"""A weight strategy stub for batch tests: one target per signal bar, no factor library."""

from collections.abc import Iterable
from datetime import date, datetime
from zoneinfo import ZoneInfo

from joseph_dal.coverage import CoverageCell

ZONE = ZoneInfo("Asia/Shanghai")


class WeightStub:
    target_kind = "weights"
    products = ("IF",)
    timezone = "Asia/Shanghai"
    planning = "calendar"
    warmup_sessions = 1
    clock = "example-bars"
    lookback_sessions = 0
    session_admission = False
    decision_timing = "same_close"

    def __init__(
        self,
        weight: float = 0.6,
        products: tuple[str, ...] = ("IF",),
        weights_by_day: dict[str, float] | None = None,
        primary_instrument: str = "CFFEX.IF2502",
    ):
        self.weight = weight
        self.weights_by_day = weights_by_day or {}
        self.products = tuple(products)
        self.primary_instrument = primary_instrument
        self.decisions: list[dict] = []
        self._clock_calls: dict[datetime, int] = {}

    def plan(self, sessions, warmup_sessions):
        self.sessions = list(sessions)
        self.warmup_dates = list(warmup_sessions)

    def build_targets(self, as_of, weights, context):
        targets = []
        for product, weight in weights:
            contract = context.main(product, as_of)
            if contract is None:
                targets.append(
                    type("Target", (), {"contract": None, "quantity": None, "reason": None})()
                )
                continue
            quantity = context.allocation.target(
                product,
                contract,
                weight,
                context.price(contract, as_of),
                context.multiplier(contract, as_of),
            )
            targets.append(type("Target", (), {"contract": contract, "quantity": quantity})())
        return targets

    def demands(self, start: date, end: date) -> Iterable[CoverageCell]:
        return [
            CoverageCell("example-bars", day, product)
            for day in self.sessions
            for product in self.products
        ]

    def decide(self, as_of, view):
        signal_rows = [
            row
            for row in view.rows(self.clock)
            if datetime.fromisoformat(row["timestamp"]) == as_of
        ]
        at_stamp = self._clock_calls.get(as_of, 0)
        self._clock_calls[as_of] = at_stamp + 1
        if at_stamp >= len(signal_rows):
            return []
        row = signal_rows[at_stamp]
        day = date.fromisoformat(row["day"])
        stamp = as_of.astimezone(ZONE).replace(tzinfo=None)
        weight = self.weights_by_day.get(day.isoformat(), self.weight)
        index = sum(record["trading_date"] == day for record in self.decisions)
        self.decisions.append(
            {
                "decision_id": f"{day.isoformat()}#{index}",
                "trading_date": day,
                "timestamp": stamp,
                "symbol": row["subject"],
                "weight": weight,
                "inputs": {},
            }
        )
        return [(row["subject"], weight)]


STRATEGIES = {"WeightStub": WeightStub}
