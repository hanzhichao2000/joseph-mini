"""Opt-in timer subscriptions for direct-quantity and weight batch strategies.

A strategy opts in by declaring ``timer_subscriptions`` and ``decide_timer``. The host
replays those subscriptions with :class:`joseph_mini.oms.TimerReplay` over the admitted
``future-bar-minute`` rows of the strategy's own demands, the admitted trading calendar and
the configured ``trading_sessions``. The strategy's ``prepare`` still supplies each day's
economics and execution bars, with no opportunities; the host turns every submitted timer
target into a next-open opportunity at the completed bar labelled with the decision time.

A weight strategy opts in the same way: :class:`WeightTimers` asks it only at fired
boundaries, over its decision view as of the fire time, and hands the returned weights to
the existing weight replay as decisions at that time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, cast
from zoneinfo import ZoneInfo

from joseph_mini.as_of import _instant
from joseph_mini.batch_config import BatchConfig, TimerConfig
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_replay import ReplayDay
from joseph_mini.capabilities import FUTURE_BAR_MINUTE
from joseph_mini.oms import (
    BarInput,
    TimerDecision,
    TimerInvocation,
    TimerReplay,
    TimerReplayError,
    TimerSubscription,
    TradingSessions,
    subscription_record,
)
from joseph_mini.trading.models import Bar, Position
from joseph_mini.weight_types import WeightDecision

TIMER_BARS = FUTURE_BAR_MINUTE

DayPlans = Mapping[date, Callable[[tuple[Position, ...]], ReplayDay]]


def is_timer_strategy(strategy: Any, configured: Sequence[TimerConfig] = ()) -> bool:
    """Timers are on when the strategy declares ``timer_subscriptions`` or the config ``timers``."""
    return getattr(strategy, "timer_subscriptions", None) is not None or bool(configured)


@dataclass(frozen=True)
class EffectiveTimers:
    """The initial subscriptions of one strategy instance and where each comes from."""

    subscriptions: tuple[TimerSubscription, ...]
    sources: tuple[str, ...]

    @property
    def record(self) -> list[dict[str, Any]]:
        return [
            {**subscription_record(item), "source": source}
            for item, source in zip(self.subscriptions, self.sources, strict=True)
        ]


def merge_timers(
    declared: Sequence[TimerSubscription], configured: Sequence[TimerConfig]
) -> EffectiveTimers:
    """Merge configured timers into the declared ones by id.

    A new id is appended in config order; a declared id is replaced in place only with
    ``replace: true``, and ``replace`` must name a declared id.
    """
    merged: dict[str, tuple[TimerSubscription, str]] = {
        item.subscription_id: (item, "strategy") for item in declared
    }
    for entry in configured:
        name = entry.id
        if entry.replace and name not in merged:
            raise BatchError(f"configured timer {name} replaces no strategy timer")
        if not entry.replace and name in merged:
            raise BatchError(
                f"configured timer {name} conflicts with a strategy timer; set replace: true"
            )
        merged[name] = (entry.subscription(), "config-replace" if entry.replace else "config")
    items = tuple(merged.values())
    return EffectiveTimers(tuple(item for item, _ in items), tuple(src for _, src in items))


def validate_timer_strategy(
    strategy: Any,
    config: BatchConfig,
    *,
    timing: str,
    weights: bool,
    configured: Sequence[TimerConfig] = (),
) -> EffectiveTimers:
    """Check the opt-in declaration before planning or admission starts.

    The strategy's ``timer_subscriptions`` may be empty, but the effective initial set
    after merging the configured ``timers`` must not be.
    """
    declared = (
        _validate_weight_timers(strategy, config, timing=timing)
        if weights
        else _validate_direct_timers(strategy, config, timing=timing)
    )
    effective = merge_timers(declared, configured)
    if not effective.subscriptions:
        raise BatchError("timer subscriptions need at least one strategy or configured timer")
    return effective


def _validate_direct_timers(
    strategy: Any, config: BatchConfig, *, timing: str
) -> tuple[TimerSubscription, ...]:
    if hasattr(strategy, "on_opportunity") or hasattr(strategy, "decisions"):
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
    subscriptions = tuple(getattr(strategy, "timer_subscriptions", None) or ())
    if not all(isinstance(s, TimerSubscription) for s in subscriptions):
        raise BatchError("timer_subscriptions must be a sequence of TimerSubscription")
    return subscriptions


def _validate_weight_timers(
    strategy: Any, config: BatchConfig, *, timing: str
) -> tuple[TimerSubscription, ...]:
    if (
        hasattr(strategy, "decisions")
        or callable(getattr(strategy, "decide_composite", None))
        or callable(getattr(strategy, "selection_evidence", None))
        or getattr(strategy, "selection_history", False)
    ):
        raise BatchError(
            "weight timer subscriptions require a strategy without its own decision records, "
            "composite decisions or selection evidence"
        )
    if getattr(strategy, "clock", None) != TIMER_BARS:
        raise BatchError(f"weight timer subscriptions require the {TIMER_BARS} clock")
    if config.trading_sessions is None:
        raise BatchError("timer subscriptions require trading_sessions in the run config")
    if timing != "next_open":
        raise BatchError("timer subscriptions require next_open decision timing")
    if not callable(getattr(strategy, "decide_timer", None)):
        raise BatchError("timer subscriptions require decide_timer")
    subscriptions = tuple(getattr(strategy, "timer_subscriptions", None) or ())
    if not all(isinstance(s, TimerSubscription) for s in subscriptions):
        raise BatchError("timer_subscriptions must be a sequence of TimerSubscription")
    return subscriptions


def _bar_inputs(rows: Sequence[Any], intervals: set[int]) -> list[BarInput]:
    bars: list[BarInput] = []
    for row in rows:
        interval = row.get("interval")
        if interval is None and len(intervals) == 1:
            interval = next(iter(intervals))
        stamp = _instant(row.get("bar_timestamp", row.get("timestamp")))
        if type(interval) is not int or interval <= 0 or stamp is None:
            raise BatchError(f"{TIMER_BARS} rows need a positive interval and an aware timestamp")
        known = row.get("known_at")
        if known is None and row.get("bar_timestamp") is not None:
            known = row.get("timestamp")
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

    spot_rows: Sequence[Any] = ()
    spot_intervals: set[int] = field(default_factory=set)
    spot_symbols: set[str] = field(default_factory=set)
    requested: tuple[TimerSubscription, ...] = ()

    @property
    def _by_id(self) -> dict[str, TimerSubscription]:
        return {item.subscription_id: item for item in (*self.subscriptions, *self.requested)}

    @property
    def warnings(self) -> list[dict[str, Any]]:
        if not self.not_executed:
            return []
        return [{"code": "timer_boundaries_not_executed", "records": list(self.not_executed)}]

    def wrap(self, plans: DayPlans, start: date, end: date) -> dict[date, Any]:
        submitted: list[tuple[datetime, tuple[tuple[TimerInvocation, Mapping[str, float]], ...]]]
        submitted = []
        inputs = _bar_inputs(self.rows, self.intervals) + _bar_inputs(
            self.spot_rows, self.spot_intervals
        )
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
        self.requested = replay.subscriptions[len(self.subscriptions) :]
        visible = {(bar.symbol, bar.timestamp): bar.visible_at for bar in inputs}
        for record in records:
            if record["status"] != "fired":
                self.not_executed.append(_summary(record))
        ledger = replay.ledger
        pending: dict[date, list[_Pending]] = {}
        for at, batch in submitted:
            for invocation, targets in batch:
                if forbidden := self.spot_symbols.intersection(targets):
                    raise BatchError(
                        f"spot timer input cannot be an order target: {sorted(forbidden)}"
                    )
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
            series: dict[str, dict[datetime, Bar]] = {}
            for group in prepared.bars:
                for bar in group.values():
                    series.setdefault(bar.symbol, {})[_aware(bar.timestamp, zone)] = bar
            # Each bar reaches the replay when it becomes visible, never before an earlier bar.
            arrived: dict[tuple[str, datetime], datetime] = {}
            arrivals: dict[tuple[str, datetime], datetime] = {}
            for symbol, by_stamp in series.items():
                latest: datetime | None = None
                for stamp in sorted(by_stamp):
                    at = max(stamp, visible.get((symbol, stamp), stamp))
                    latest = at if latest is None else max(latest, at)
                    arrived[(symbol, stamp)] = latest
                    bar = by_stamp[stamp]
                    arrivals[(symbol, bar.timestamp)] = _like(latest, bar.timestamp, zone)
            opportunities: list[tuple[str, float, set[str], Mapping[str, Bar]]] = []
            submissions: list[tuple[datetime, datetime]] = []
            for item in pending:
                for symbol, quantity in item.targets:
                    placed = self._place(day, item, symbol, series.get(symbol, {}), arrived)
                    if placed is None:
                        continue
                    anchor, release = placed
                    clock = anchor.timestamp
                    self.decisions.append(
                        {
                            "decision_id": f"{day.isoformat()}#{len(opportunities)}",
                            "trading_date": day,
                            "timestamp": _like(item.at, clock, zone),
                            "symbol": symbol,
                            "target_quantity": quantity,
                            "inputs": _times(item.record, zone),
                        }
                    )
                    opportunities.append((symbol, quantity, {symbol}, {symbol: anchor}))
                    submissions.append((_like(release, clock, zone), _like(item.at, clock, zone)))
            return replace(
                prepared,
                opportunities=opportunities,
                submissions=submissions,
                arrivals=arrivals if submissions else {},
            )

        return plan

    def _place(
        self,
        day: date,
        item: _Pending,
        symbol: str,
        bars: Mapping[datetime, Bar],
        arrived: Mapping[tuple[str, datetime], datetime],
    ) -> tuple[Bar, datetime] | None:
        """Anchor a target on its latest arrived bar and release it after every earlier open.

        The order is admitted at the fire time and fills only at a bar that opens at or
        after it; an open that already passed is never used.
        """
        at = item.at
        seen = [stamp for stamp in bars if arrived[(symbol, stamp)] <= at]
        if not seen:
            reason = f"no visible completed {symbol} bar at or before {at.isoformat()}"
            subscription = self._by_id[item.invocation.subscription_id]
            if subscription.on_missing_input == "fail":
                raise BatchError(f"timer {item.invocation.identity}: {reason}")
            self._note(item, symbol, "skipped", reason)
            return None
        zone = at.tzinfo
        opened = {stamp: _aware(bar.open_time, cast(ZoneInfo, zone)) for stamp, bar in bars.items()}
        if not any(start >= at for start in opened.values()):
            reason = (
                f"no {symbol} bar on {day.isoformat()} opens at or after {at.isoformat()}; "
                "an earlier open is not backfilled"
            )
            self._note(item, symbol, "not_placed", reason)
            return None
        release = max(
            [at, *(arrived[(symbol, stamp)] for stamp, start in opened.items() if start < at)]
        )
        return bars[max(seen)], release

    def _note(self, item: _Pending, symbol: str, status: str, reason: str) -> None:
        self.not_executed.append(
            dict(_summary(item.record), status=status, symbol=symbol, reason=reason)
        )


def _like(stamp: datetime, reference: datetime, zone: ZoneInfo) -> datetime:
    """State ``stamp`` in the same clock convention as the strategy's bar ``reference``."""
    if reference.utcoffset() is None:
        return stamp.astimezone(zone).replace(tzinfo=None)
    return stamp.astimezone(reference.tzinfo)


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


Resolve = Callable[[str, TimerInvocation], str | None]


def _weight_targets(result: Any) -> TimerDecision:
    """A weight timer decision: a TimerDecision, a mapping or ``(symbol, weight)`` pairs."""
    if isinstance(result, TimerDecision):
        return result
    if isinstance(result, Mapping):
        return TimerDecision(result)
    targets: dict[str, float] = {}
    for symbol, weight in result:
        if symbol in targets:
            raise ValueError(f"duplicate weight for {symbol}")
        targets[symbol] = weight
    return TimerDecision(targets)


def _carried(record: Mapping[str, Any]) -> bool:
    """Fired records whose cancels or requested timers reach later windows."""
    return record["status"] == "fired" and bool(record.get("cancel") or record.get("schedule"))


@dataclass
class WeightTimers:
    """Replay one weight strategy's timers day by day over its admitted clock rows.

    Every boundary must be a period end of the clock bars, because the weight replay anchors
    a decision on the completed bar labelled with its time; the order fills at the next bar's
    open. A target resolves through the day's admitted selection and needs its contract's
    bar ending at the boundary visible, else the boundary fails or is skipped with a reason.
    """

    strategy: Any
    subscriptions: tuple[TimerSubscription, ...]
    sessions: TradingSessions
    calendar: Mapping[date, tuple[bool, datetime | None]]
    interval: int
    spot_rows: Sequence[Any] = ()
    spot_intervals: set[int] = field(default_factory=set)
    spot_symbols: set[str] = field(default_factory=set)
    resolve: Resolve | None = None
    ledger: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    not_executed: list[dict[str, Any]] = field(default_factory=list)
    _counts: dict[date, int] = field(default_factory=dict, init=False, repr=False)
    _carry: dict[str, Mapping[str, Any]] | None = field(default=None, init=False, repr=False)

    @property
    def warnings(self) -> list[dict[str, Any]]:
        if not self.not_executed:
            return []
        return [{"code": "timer_boundaries_not_executed", "records": list(self.not_executed)}]

    def day(
        self, day: date, rows: Sequence[Any], view: Callable[[datetime], Any]
    ) -> tuple[list[WeightDecision], dict[datetime, Any]]:
        step = timedelta(minutes=self.interval)
        views: dict[datetime, Any] = {}
        submitted: list[tuple[datetime, tuple[tuple[TimerInvocation, Mapping[str, float]], ...]]]
        submitted = []

        def decide(invocation: TimerInvocation, _: Any) -> TimerDecision:
            at = invocation.boundary
            if at not in views:
                views[at] = view(at)
            decision = _weight_targets(self.strategy.decide_timer(invocation, views[at]))
            if forbidden := self.spot_symbols.intersection(decision.targets):
                raise BatchError(f"spot timer input cannot be an order target: {sorted(forbidden)}")
            return decision

        bars = _bar_inputs(rows, {self.interval}) + _bar_inputs(
            [row for row in self.spot_rows if str(row.get("day"))[:10] == day.isoformat()],
            self.spot_intervals,
        )

        def replay_with(ledger: Mapping[str, Mapping[str, Any]]) -> TimerReplay:
            return TimerReplay(
                self.subscriptions,
                sessions=self.sessions,
                calendar=self.calendar,
                start=day,
                end=day,
                decide=decide,
                submit=lambda at, batch: submitted.append((at, batch)),
                bars=bars,
                ledger=ledger,
                resolve=self.resolve,
                target_interval=step,
            )

        # Hand the replay only the records it can read: fired records carrying cancels or
        # requests and records of this window's own boundaries, not the whole accumulated ledger.
        if self._carry is None:
            self._carry = {k: v for k, v in self.ledger.items() if _carried(v)}
        replay = replay_with(self._carry)
        restored = {
            identity: self.ledger[identity]
            for identity in (planned.invocation.identity for planned in replay.plan)
            if identity in self.ledger and identity not in self._carry
        }
        if restored:
            replay = replay_with({**self._carry, **restored})
        grid = set(replay.period_ends(step))
        for planned in replay.plan:
            boundary = planned.invocation.boundary
            if planned.status == "scheduled" and boundary not in grid:
                raise BatchError(
                    f"timer {planned.invocation.identity}: {boundary.isoformat()} is not the end "
                    f"of a {self.interval}-minute clock bar; weight timers fire on the clock grid"
                )
        try:
            records = replay.run()
        except TimerReplayError as exc:
            raise BatchError(f"timer replay failed: {exc}") from exc
        finally:
            window = replay.ledger
            self.ledger.update(window)
            self._carry.update((k, v) for k, v in window.items() if _carried(v))
        for _, batch in submitted:
            # Timers requested at run time are held to the same clock grid.
            for invocation, _ in batch:
                if invocation.boundary not in grid:
                    raise BatchError(
                        f"timer {invocation.identity} is not the end of a {self.interval}-minute "
                        "clock bar; weight timers fire on the clock grid"
                    )
        self.not_executed.extend(_summary(r) for r in records if r["status"] != "fired")
        zone = ZoneInfo(self.sessions.timezone)
        decisions: list[WeightDecision] = []
        for at, batch in submitted:
            weights: list[tuple[str, float]] = []
            for invocation, targets in batch:
                record = self.ledger[invocation.identity]
                for symbol, weight in sorted(targets.items()):
                    index = self._counts.get(day, 0)
                    self._counts[day] = index + 1
                    self.decisions.append(
                        {
                            "decision_id": f"{day.isoformat()}#{index}",
                            "trading_date": day,
                            "timestamp": at.astimezone(zone).replace(tzinfo=None),
                            "symbol": symbol,
                            "weight": weight,
                            "inputs": _times(record, zone),
                        }
                    )
                    weights.append((symbol, weight))
            if weights:
                decisions.append(WeightDecision(at, tuple(weights)))
        return decisions, views
