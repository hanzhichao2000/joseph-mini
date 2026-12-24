"""Minute-interval batch stubs: a provider that serves 1- and 5-minute cells and weight strategies."""

import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import ClassVar

from batch_fixture import FixtureProvider, _Rows
from joseph_dal import Window, publish_revision
from joseph_dal.coverage import Coverage, CoverageCell
from weight_stub import ZONE, WeightStub

MINUTE = {"spot-bar-minute", "future-bar-minute"}


def _cell(capability, row):
    interval = row.get("cell_interval", row.get("interval", 5)) if capability in MINUTE else None
    return CoverageCell(capability, date.fromisoformat(row["day"]), row["subject"], interval)


class IntervalProvider(FixtureProvider):
    provider_id = "fixture"
    supported_intervals = (1, 5)
    capabilities = FixtureProvider.capabilities

    @staticmethod
    def coverage(revision):
        data = (
            "coverage.json" if revision.record.capability_id == "execution-costs" else "rows.json"
        )
        with revision.open_verified(data) as stream:
            rows = json.load(stream)
        capability = revision.record.capability_id
        return Coverage("fixture", "1", frozenset(_cell(capability, row) for row in rows), True)

    @staticmethod
    def iter_events(revision, capability):
        data = (
            "coverage.json" if revision.record.capability_id == "execution-costs" else "rows.json"
        )
        with revision.open_verified(data) as stream:
            rows = json.load(stream)
        for row in rows:
            yield _cell(capability, row), datetime.fromisoformat(row["timestamp"]), row

    def acquire(self, cells, *, target_dir):
        capability = next(iter(cells)).capability_id
        dataset = json.loads(Path(os.environ["JOSEPH_BATCH_FIXTURE_DATA"]).read_text("utf-8"))
        rows = [row for row in dataset.get(capability, []) if _cell(capability, row) in cells]
        if not rows:
            return ()
        rows.sort(key=lambda row: (datetime.fromisoformat(row["timestamp"]), row["subject"]))
        strip = ("day", "subject", "timestamp") if capability == "execution-costs" else ()
        days = sorted({row["day"] for row in rows}) if strip else [None]
        destinations = []
        for day in days:
            scoped = [row for row in rows if day is None or row["day"] == day]
            batch = _Rows(scoped, strip)
            covered = [_cell(capability, row).day for row in scoped]
            destination = target_dir / f"{capability}-{day}-{batch.digest}"
            publish_revision(
                batch,
                capability,
                Window(start=min(covered), end=max(covered)),
                destination,
                receipt_name="receipt.json",
            )
            destinations.append(destination)
        return tuple(destinations)


class MinuteClockStub(WeightStub):
    """Decides on each primary-contract bar of a `future-bar-minute` clock."""

    clock = "future-bar-minute"
    interval = 1
    extra_demand = ""

    def demands(self, start, end):
        cells = [
            CoverageCell(self.clock, day, product, self.interval)
            for day in self.sessions
            for product in self.products
        ]
        if self.extra_demand:
            cells += [
                CoverageCell(self.extra_demand, day, product, 5)
                for day in self.sessions
                for product in self.products
            ]
        return cells

    def decide(self, as_of, view):
        rows = [
            row
            for row in view.rows(self.clock)
            if row["symbol"] == self.primary_instrument
            and datetime.fromisoformat(row["timestamp"]) == as_of
        ]
        calls = self._clock_calls.get(as_of, 0)
        self._clock_calls[as_of] = calls + 1
        if calls >= len(rows):
            return []
        row = rows[calls]
        day = date.fromisoformat(row["day"])
        index = sum(record["trading_date"] == day for record in self.decisions)
        self.decisions.append(
            {
                "decision_id": f"{day.isoformat()}#{index}",
                "trading_date": day,
                "timestamp": as_of.astimezone(ZONE).replace(tzinfo=None),
                "symbol": row["subject"],
                "weight": self.weight,
                "inputs": {},
            }
        )
        return [(row["subject"], self.weight)]


class DualIntervalStub(MinuteClockStub):
    """Demands one product's clock cell at both 1 and 5 minutes."""

    executed: ClassVar[list] = []

    def demands(self, start, end):
        return [
            CoverageCell(self.clock, day, product, interval)
            for day in self.sessions
            for product in self.products
            for interval in (1, 5)
        ]

    def decide(self, as_of, view):
        type(self).executed.append(as_of)
        return super().decide(as_of, view)


class FiveMinuteClockStub(MinuteClockStub):
    interval = 5


class MixedDemandStub(MinuteClockStub):
    extra_demand = "spot-bar-minute"


STRATEGIES = {
    "MinuteClockStub": MinuteClockStub,
    "FiveMinuteClockStub": FiveMinuteClockStub,
    "MixedDemandStub": MixedDemandStub,
    "DualIntervalStub": DualIntervalStub,
}
DAL_PROVIDERS = {"fixture": IntervalProvider}
