"""Opt-in timer subscriptions for direct-quantity batch strategies.

A strategy opts in by declaring ``timer_subscriptions`` and ``decide_timer``. The host
replays those subscriptions with :class:`joseph_mini.oms.TimerReplay` over the admitted
``future-bar-minute`` rows of the strategy's own demands, the admitted trading calendar and
the configured ``trading_sessions``. The strategy's ``prepare`` still supplies each day's
economics and execution bars, with no opportunities; the host turns every submitted timer
target into a next-open opportunity at the completed bar labelled with the decision time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from joseph_mini.as_of import _instant
from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_replay import ReplayDay
from joseph_mini.capabilities import FUTURE_BAR_MINUTE
from joseph_mini.oms import (
    BarInput,
    TimerInvocation,
    TimerReplay,
    TimerReplayError,
    TimerSubscription,
    TradingSessions,
)
from joseph_mini.trading.models import Bar, Position

TIMER_BARS = FUTURE_BAR_MINUTE

DayPlans = Mapping[date, Callable[[tuple[Position, ...]], ReplayDay]]


def is_timer_strategy(strategy: Any) -> bool:
    return getattr(strategy, "timer_subscriptions", None) is not None


def validate_timer_strategy(
    strategy: Any, config: BatchConfig, *, timing: str, weights: bool
) -> tuple[TimerSubscription, ...]:
    """Check the opt-in declaration before planning or admission starts."""
    if weights or hasattr(strategy, "on_opportunity") or hasattr(strategy, "decisions"):
        raise BatchError(
            "timer subscriptions require a direct-quantity strategy without on_opportunity "
            "or its own decision records"
        )
    if config.trading_sessions is None:
        raise BatchError("timer subscriptions require trading_sessions in the run config")
    if getattr(strategy, "planning", "none") != "calendar":
        raise BatchError("timer subscriptions require calendar planning")
    if timing != "next_open":
        raise BatchError("timer subscriptions require next_open decision timing")
    if not callable(getattr(strategy, "decide_timer", None)):
        raise BatchError("timer subscriptions require decide_timer")
    subscriptions = tuple(strategy.timer_subscriptions)
    if not subscriptions or not all(isinstance(s, TimerSubscription) for s in subscriptions):
        raise BatchError("timer_subscriptions must be a nonempty sequence of TimerSubscription")
    return subscriptions


def _bar_inputs(rows: Sequence[Any], intervals: set[int]) -> list[BarInput]:
    bars: list[BarInput] = []
    for row in rows:
        interval = row.get("interval")
        if interval is None and len(intervals) == 1:
            interval = next(iter(intervals))
        stamp = _instant(row.get("timestamp"))
        if type(interval) is not int or interval <= 0 or stamp is None:
            raise BatchError(f"{TIMER_BARS} rows need a positive interval and an aware timestamp")
        known = row.get("known_at")
        known_at = _instant(known) if known is not None else None
        if known is not None and known_at is None:
            raise BatchError(f"{TIMER_BARS} known_at must be timezone-aware")
        bars.append(
            BarInput(
                str(row["symbol"]),
                timedelta(minutes=interval),
                stamp,
                float(row["open"]),
                float(row["close"]),
                known_at,
            )
        )
    return bars


@dataclass
class _Pending:
    at: datetime
    invocation: TimerInvocation
    targets: tuple[tuple[str, float], ...]
    record: Mapping[str, Any]


@dataclass
class TimerHost:
    """Replay one strategy's timers and attach their targets to its prepared days."""

    strategy: Any
    subscriptions: tuple[TimerSubscription, ...]
    sessions: TradingSessions
    calendar: Mapping[date, tuple[bool, datetime | None]]
    rows: Sequence[Any]
    intervals: set[int]
    decisions: list[dict[str, Any]] = field(default_factory=list)
    not_executed: list[dict[str, Any]] = field(default_factory=list)

    @property
    def warnings(self) -> list[dict[str, Any]]:
        if not self.not_executed:
            return []
        return [{"code": "timer_boundaries_not_executed", "records": list(self.not_executed)}]

    def wrap(self, plans: DayPlans, start: date, end: date) -> dict[date, Any]:
        submitted: list[tuple[datetime, tuple[tuple[TimerInvocation, Mapping[str, float]], ...]]]
        submitted = []
        inputs = _bar_inputs(self.rows, self.intervals)
        replay = TimerReplay(
            self.subscriptions,
            sessions=self.sessions,
            calendar=self.calendar,
            start=start,
            end=end,
            decide=self.strategy.decide_timer,
            submit=lambda at, batch: submitted.append((at, batch)),
            bars=inputs,
        )
        try:
            records = replay.run()
        except TimerReplayError as exc:
            raise BatchError(f"timer replay failed: {exc}") from exc
        visible = {(bar.symbol, bar.timestamp): bar.visible_at for bar in inputs}
        for record in records:
            if record["status"] != "fired":
                self.not_executed.append(_summary(record))
        ledger = replay.ledger
        pending: dict[date, list[_Pending]] = {}
        for at, batch in submitted:
            for invocation, targets in batch:
                day = invocation.trading_day
                if day is None:
                    raise BatchError(f"timer {invocation.identity} has no trading day")
                pending.setdefault(day, []).append(
                    _Pending(
                        at,
                        invocation,
                        tuple(sorted(targets.items())),
                        ledger[invocation.identity],
                    )
                )
        if unplanned := sorted(pending.keys() - plans.keys()):
            raise BatchError(f"timer decision on {unplanned[0]} has no prepared replay day")
        zone = ZoneInfo(self.sessions.timezone)
        return {
            day: self._day(day, plans[day], pending.get(day, ()), visible, zone)
            for day in sorted(plans)
        }

    def _day(
        self,
        day: date,
        inner: Callable[[tuple[Position, ...]], ReplayDay],
        pending: Sequence[_Pending],
        visible: Mapping[tuple[str, datetime], datetime],
        zone: ZoneInfo,
    ) -> Callable[[tuple[Position, ...]], ReplayDay]:
        def plan(positions: tuple[Position, ...]) -> ReplayDay:
            prepared = inner(positions)
            if prepared.opportunities:
                raise BatchError("a timer strategy leaves opportunities to its timers")
            bars: dict[tuple[str, datetime], Bar] = {}
            for group in prepared.bars:
                for item_bar in group.values():
                    bars[(item_bar.symbol, _aware(item_bar.timestamp, zone))] = item_bar
            opportunities: list[tuple[str, float, set[str], Mapping[str, Bar]]] = []
            for item in pending:
                for symbol, quantity in item.targets:
                    bar = bars.get((symbol, item.at))
                    seen = visible.get((symbol, item.at))
                    if bar is None or seen is None or seen > item.at:
                        self.not_executed.append(
                            dict(
                                _summary(item.record),
                                status="not_placed",
                                symbol=symbol,
                                reason=(
                                    f"missed open: no visible completed {symbol} bar at "
                                    f"{item.at.isoformat()}; an earlier open is not backfilled"
                                ),
                            )
                        )
                        continue
                    self.decisions.append(
                        {
                            "decision_id": f"{day.isoformat()}#{len(opportunities)}",
                            "trading_date": day,
                            "timestamp": bar.timestamp,
                            "symbol": symbol,
                            "target_quantity": quantity,
                            "inputs": _times(item.record, zone),
                        }
                    )
                    opportunities.append((symbol, quantity, {symbol}, {symbol: bar}))
            return replace(prepared, opportunities=opportunities)

        return plan


def _aware(stamp: datetime, zone: ZoneInfo) -> datetime:
    return stamp if stamp.utcoffset() is not None else stamp.replace(tzinfo=zone)


_TIMES = (
    "subscription_id",
    "boundary",
    "scheduled_time",
    "fired_time",
    "event_time",
    "visible_time",
    "calendar_known_at",
)


def _times(record: Mapping[str, Any], zone: ZoneInfo) -> dict[str, Any]:
    """The record's identity and times, all stated in the session timezone."""
    times = {key: record.get(key) for key in _TIMES}
    for key in _TIMES[1:]:
        value = times[key]
        if isinstance(value, str):
            times[key] = datetime.fromisoformat(value).astimezone(zone).isoformat()
    return times


def _summary(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "subscription_id": record["subscription_id"],
        "boundary": record["boundary"],
        "status": record["status"],
        "reason": record["reason"],
    }
