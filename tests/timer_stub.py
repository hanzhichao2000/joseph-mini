"""A pure-timer direct-quantity strategy over admitted one-minute bars."""

import os
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from joseph_dal import CoverageCell
from minute_interval_stub import IntervalProvider

from joseph_mini.batch import ReplayDay
from joseph_mini.oms import InputRequirement, TimerDecision, TimerSubscription
from joseph_mini.trading.models import Bar

ZONE = ZoneInfo("Asia/Shanghai")
DAY = date(2025, 1, 2)
NEXT = date(2025, 1, 3)
CONTRACTS = ("CFFEX.IF2503", "CFFEX.IH2503", "CFFEX.IC2503", "CFFEX.IM2503", "CFFEX.IF2506")


class TimerStub:
    session_admission = False
    decision_timing = "next_open"
    planning = "calendar"
    timezone = "Asia/Shanghai"
    warmup_sessions = 0

    def __init__(self, *, on_missing_input="fail", scenario="hourly"):
        self.scenario = scenario
        self.intervals = dict.fromkeys(CONTRACTS, 5 if scenario == "five_minute" else 1)
        self.demand = self.intervals
        if scenario == "capital":
            # One fire targets a one-minute and a five-minute contract, after a held position.
            # Both are admitted as minute rows; the strategy reads the second as five-minute bars.
            self.intervals = {CONTRACTS[0]: 1, CONTRACTS[1]: 5}
            self.demand = dict.fromkeys(self.intervals, 1)
            hold = TimerSubscription(
                "hold", "once", at=datetime.combine(DAY, time(10, 36), tzinfo=ZONE)
            )
            mid = TimerSubscription(
                "mid", "once", at=datetime.combine(DAY, time(13, 1, 30), tzinfo=ZONE)
            )
            self.timer_subscriptions = (hold, mid)
        elif scenario == "roll":
            # The old contract is still held after the new one opens, and closes later.
            self.timer_subscriptions = (
                TimerSubscription("open", "once", at=_at(10, 30)),
                TimerSubscription(
                    "roll",
                    "once",
                    at=_at(13, 30),
                    requires=tuple(
                        InputRequirement(s, timedelta(minutes=1))
                        for s in (CONTRACTS[0], CONTRACTS[4])
                    ),
                    on_missing_input=on_missing_input,
                ),
                TimerSubscription("close_old", "once", at=_at(14, 30)),
            )
        elif scenario == "empty":
            self.timer_subscriptions = ()
        elif scenario == "runtime":
            self.timer_subscriptions = (TimerSubscription("open", "once", at=_at(10, 30)),)
        elif scenario == "flatten":
            self.timer_subscriptions = (
                TimerSubscription("open", "once", at=_at(10, 30)),
                TimerSubscription("flatten", "once", at=_at(13, 1, 30)),
            )
        elif scenario == "night":
            self.timer_subscriptions = (
                TimerSubscription("hourly", "periodic", every=timedelta(hours=1)),
            )
        elif scenario == "mid_bar":
            mid = TimerSubscription(
                "mid",
                "once",
                at=datetime.combine(DAY, time(13, 1, 30), tzinfo=ZONE),
                on_missing_input=on_missing_input,
            )
            self.timer_subscriptions = (mid,)
        elif scenario == "five_minute":
            minutely = TimerSubscription(
                "minutely",
                "periodic",
                every=timedelta(minutes=1),
                expires_at=datetime.combine(DAY, time(10, 31), tzinfo=ZONE),
            )
            self.timer_subscriptions = (minutely,)
        else:
            hourly = TimerSubscription(
                "hourly",
                "periodic",
                every=timedelta(hours=1),
                requires=tuple(InputRequirement(s, timedelta(minutes=1)) for s in CONTRACTS),
                on_missing_input=on_missing_input,
                expires_at=datetime.combine(DAY, time(14), tzinfo=ZONE),
            )
            late = TimerSubscription(
                "late", "once", at=datetime.combine(DAY, time(14, 30), tzinfo=ZONE)
            )
            self.timer_subscriptions = (hourly, late)
        self.views = {}

    def execution_cutoff(self, day):
        return datetime.combine(day, time(9, 35), tzinfo=ZONE)

    def demands(self, start, end):
        return [
            CoverageCell("future-bar-minute", day, s, interval)
            for day in self.sessions
            for s, interval in self.demand.items()
        ]

    def decide_timer(self, invocation, view):
        self.views[invocation.identity] = view
        if self.scenario == "roll":
            return {
                "open": {CONTRACTS[0]: 3.0},
                "roll": {CONTRACTS[4]: 3.0},
                "close_old": {CONTRACTS[0]: 0.0},
            }[invocation.subscription_id]
        if self.scenario == "runtime" and invocation.subscription_id == "open":
            # The flatten time is chosen at run time.
            later = TimerSubscription("flatten", "once", at=_at(13, 1, 30))
            return TimerDecision(targets={CONTRACTS[0]: 2.0}, schedule=(later,))
        if self.scenario in ("flatten", "runtime", "empty"):
            quantity = 2.0 if invocation.subscription_id == "open" else 0.0
            return {CONTRACTS[0]: quantity}
        if self.scenario == "night":
            local = invocation.boundary.astimezone(ZONE)
            if (local.date(), local.hour) == (DAY, 22):
                return {CONTRACTS[0]: 1.0}
            if (local.date(), local.hour) == (NEXT, 10):
                return {CONTRACTS[0]: 0.0}
            return {}
        if invocation.subscription_id == "minutely":
            first = invocation.boundary.time() == time(10, 31)
            return {CONTRACTS[0]: 1.0} if first else {}
        if invocation.subscription_id == "hold":
            return {CONTRACTS[0]: 1000.0}
        if invocation.subscription_id == "mid" and self.scenario == "capital":
            return {CONTRACTS[0]: 1500.0, CONTRACTS[1]: 100000.0}
        if invocation.subscription_id == "mid":
            return {CONTRACTS[0]: 1.0}
        if invocation.subscription_id == "late":
            return TimerDecision(targets={CONTRACTS[0]: 0.0})
        hour = invocation.boundary.hour
        return {symbol: float(hour - 9 + index) for index, symbol in enumerate(CONTRACTS)}

    def prepare(self, start, end, events):
        bars = []
        for row in events["future-bar-minute"]:
            stamp = datetime.fromisoformat(row["timestamp"])
            bars.append(
                Bar(
                    symbol=row["symbol"],
                    timestamp=stamp,
                    open_time=stamp - timedelta(minutes=self.intervals[row["symbol"]]),
                    trading_date=date.fromisoformat(row["day"]),
                    open=row["open"],
                    high=max(row["open"], row["close"]),
                    low=min(row["open"], row["close"]),
                    close=row["close"],
                    volume=100,
                )
            )
        bars.sort(key=lambda bar: (bar.timestamp, bar.symbol))
        plans = {}
        for day in sorted({bar.trading_date for bar in bars}):
            today = [bar for bar in bars if bar.trading_date == day]
            last = {bar.symbol: bar for bar in today}
            plans[day] = ReplayDay(
                opportunities=[],
                settlement_price={s: bar.close for s, bar in last.items()},
                margin_rates=dict.fromkeys(last, 0.1),
                multiplier=dict.fromkeys(last, 10),
                settlement_timestamp=max(bar.timestamp for bar in today),
                bars=[{bar.symbol: bar} for bar in today],
            )
        return {day: (lambda positions, plan=plan: plan) for day, plan in plans.items()}


def _at(hour, minute, second=0):
    return datetime.combine(DAY, time(hour, minute, second), tzinfo=ZONE)


class SplitProvider(IntervalProvider):
    """Publishes one admitted revision per contract when ``JOSEPH_TIMER_SPLIT`` is set."""

    def acquire(self, cells, *, target_dir):
        capability = next(iter(cells)).capability_id
        if capability != "future-bar-minute" or not os.environ.get("JOSEPH_TIMER_SPLIT"):
            return super().acquire(cells, target_dir=target_dir)
        destinations = []
        for subject in sorted({cell.symbol for cell in cells}):
            scoped = super().acquire(
                {cell for cell in cells if cell.symbol == subject}, target_dir=target_dir
            )
            destinations.extend(scoped)
        return tuple(destinations)


class UndecidedStub(TimerStub):
    """Declares no ``decide_timer``, so configured timers have nothing to call."""

    decide_timer = None


STRATEGIES = {"TimerStub": TimerStub, "UndecidedStub": UndecidedStub}
DAL_PROVIDERS = {
    "fixture": SplitProvider,
    "fixture-future-bar": __import__("batch_fixture")._BAR_SPEC,
    "fixture-catalog": __import__("batch_fixture")._CATALOG_SPEC,
    "fixture-terms": __import__("batch_fixture")._TERMS_SPEC,
}
