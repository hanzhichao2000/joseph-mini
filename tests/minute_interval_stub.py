"""Minute-interval batch stubs: a provider that serves 1- and 5-minute cells and weight strategies."""

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import ClassVar

from batch_fixture import _BAR_SPEC, _CATALOG_SPEC, _TERMS_SPEC, FixtureProvider, _Rows
from joseph_dal import Window, publish_revision
from joseph_dal.coverage import Coverage, CoverageCell
from weight_stub import ZONE, WeightStub

from joseph_mini.oms import InputRequirement, TimerDecision, TimerSubscription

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


class WeightTimerStub(MinuteClockStub):
    """Decides product weights only at session-relative timers; records no decisions itself.

    ``timers`` maps a subscription id to ``[minutes from the close, weight or None]``; ``requires``
    lists symbols whose completed bar must be visible; ``scope`` maps ids to managed symbols.
    ``request`` is ``[id, ISO instant, weight]``: the first decision schedules that once timer.
    """

    decision_timing = "next_open"
    seen: ClassVar[list] = []

    def __init__(
        self, timers=None, requires=(), on_missing="fail", scope=None, request=None, **params
    ):
        super().__init__(**params)
        self.request = request
        self.requested = False
        del self.decisions
        self.timers = timers or {"entry": [-119, self.weight], "exit": [-5, 0.0]}
        self.timer_subscriptions = tuple(
            TimerSubscription(
                name,
                "session_relative",
                anchor="close",
                offset=timedelta(minutes=minutes),
                requires=tuple(
                    InputRequirement(symbol, timedelta(minutes=1)) for symbol in requires
                ),
                on_missing_input=on_missing,
                scope=tuple((scope or {}).get(name, ())),
            )
            for name, (minutes, _) in self.timers.items()
        )

    def decide_timer(self, invocation, view):
        at = invocation.boundary
        bars = {
            row["symbol"]: row["volume"]
            for row in view.rows(self.clock)
            if datetime.fromisoformat(row["timestamp"]) == at
        }
        type(self).seen.append((invocation.subscription_id, at, bars))
        schedule = ()
        if self.request is not None:
            name, at, weight = self.request
            if invocation.subscription_id == name:
                return [(product, weight) for product in self.products]
            if not self.requested:
                self.requested = True
                schedule = (TimerSubscription(name, "once", at=datetime.fromisoformat(at)),)
        weight = self.timers[invocation.subscription_id][1]
        targets = {} if weight is None else dict.fromkeys(self.products, weight)
        return TimerDecision(targets=targets, schedule=schedule)


STRATEGIES = {
    "WeightTimerStub": WeightTimerStub,
    "MinuteClockStub": MinuteClockStub,
    "FiveMinuteClockStub": FiveMinuteClockStub,
    "MixedDemandStub": MixedDemandStub,
    "DualIntervalStub": DualIntervalStub,
}
DAL_PROVIDERS = {
    "fixture": IntervalProvider,
    _BAR_SPEC.provider_id: _BAR_SPEC,
    _CATALOG_SPEC.provider_id: _CATALOG_SPEC,
    _TERMS_SPEC.provider_id: _TERMS_SPEC,
}
