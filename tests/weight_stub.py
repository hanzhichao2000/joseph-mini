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
    session_admission = False
    decision_timing = "same_close"

    def __init__(
        self,
        weight: float = 0.6,
        products: tuple[str, ...] = ("IF",),
        weights_by_day: dict[str, float] | None = None,
    ):
        self.weight = weight
        self.weights_by_day = weights_by_day or {}
        self.products = tuple(products)
        self.decisions: list[dict] = []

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

    def prepare(self, start, end, events):
        plans = {}
        for row in events["example-bars"]:
            day = date.fromisoformat(row["day"])
            stamp = datetime.fromisoformat(row["timestamp"]).astimezone(ZONE).replace(tzinfo=None)
            weight = self.weights_by_day.get(day.isoformat(), self.weight)
            plans.setdefault(day, []).append((stamp, row["subject"], weight))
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
        return plans


STRATEGIES = {"WeightStub": WeightStub}
