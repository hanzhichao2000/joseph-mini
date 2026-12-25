"""Host-scheduled timer subscriptions replayed through the run clock.

Strategies declare subscriptions; the host derives boundaries from the admitted trading
calendar and a session template, and pushes each scheduled boundary into the single
:class:`RunClockQueue` as a ``timer`` event. Strategies hold no clock of their own.

Each invocation is identified by ``(subscription_id, boundary instant)``. A boundary is
decided at most once per run and its targets are submitted at most once, also across a
restore from :meth:`TimerReplay.ledger`. Boundaries outside trading sessions, on non-trading
days or after cancellation are recorded with a reason instead of firing.
"""

import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date, datetime, time, timedelta
from types import MappingProxyType
from typing import Any, Literal
from zoneinfo import ZoneInfo

from .run_clock import RunClockQueue, ScheduledEvent

TimerKind = Literal["once", "periodic", "session_relative"]
MissingInputPolicy = Literal["fail", "skip"]
CalendarSchedule = Mapping[date, tuple[bool, datetime | None]]

_PREVIOUS_DAY_SEARCH = 31
_OUTSIDE = "outside replay window"


class TimerReplayError(Exception):
    """A timer replay cannot continue; the message states the reason."""


@dataclass(frozen=True, slots=True)
class SessionWindow:
    """A continuous trading window in exchange-local wall time.

    ``previous_evening`` windows belong to the next trading day and are held on the
    evening of the previous trading day. An ``end`` at or before ``start`` crosses midnight.
    """

    start: time
    end: time
    previous_evening: bool = False


@dataclass(frozen=True, slots=True)
class TradingSessions:
    """Session template applied to every trading day of the admitted calendar.

    Windows held on the previous evening form the night session and the others the day
    session; breaks are the gaps between windows of one session. A previous-evening session
    is held only when every civil day between the previous trading day and the trading day
    is a Saturday or Sunday.
    """

    timezone: str
    windows: tuple[SessionWindow, ...]

    def __post_init__(self) -> None:
        if not self.windows:
            raise TimerReplayError("trading sessions need at least one window")
        if all(window.previous_evening for window in self.windows):
            raise TimerReplayError("trading sessions need at least one same-day window")
        ZoneInfo(self.timezone)


@dataclass(frozen=True, slots=True)
class InputRequirement:
    """A completed bar the decision needs: one physical symbol at one interval."""

    symbol: str
    interval: timedelta


@dataclass(frozen=True, slots=True)
class TimerSubscription:
    """A declared timer.

    ``once`` fires at ``at``; ``periodic`` fires every ``every`` from each session open;
    ``session_relative`` fires at ``offset`` from the trading day's open or close. Window
    endpoints fire according to ``include_open`` and ``include_close``; the open defaults to
    excluded for periodic timers and included otherwise. Boundaries inside a session break
    are skipped unless ``fire_in_breaks``. Boundaries after ``expires_at`` are cancelled.
    ``scope`` lists further symbols, physical or logical, that the subscription manages besides
    its targets; two subscriptions firing at one instant must not manage one contract.
    """

    subscription_id: str
    kind: TimerKind
    at: datetime | None = None
    every: timedelta | None = None
    anchor: Literal["open", "close"] | None = None
    offset: timedelta = timedelta(0)
    include_open: bool | None = None
    include_close: bool = True
    fire_in_breaks: bool = False
    requires: tuple[InputRequirement, ...] = ()
    on_missing_input: MissingInputPolicy = "fail"
    expires_at: datetime | None = None
    scope: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        name = self.subscription_id
        if not isinstance(name, str) or not name:
            raise TimerReplayError(f"invalid subscription id {name!r}")
        if self.kind == "once":
            if self.at is None or self.at.utcoffset() is None:
                raise TimerReplayError(f"once timer {name} needs a timezone-aware at")
        elif self.kind == "periodic":
            if self.every is None or self.every <= timedelta(0):
                raise TimerReplayError(f"periodic timer {name} needs a positive every")
        elif self.kind == "session_relative":
            if self.anchor not in ("open", "close"):
                raise TimerReplayError(f"session timer {name} needs anchor open or close")
        else:
            raise TimerReplayError(f"timer {name} has unknown kind {self.kind!r}")
        if self.on_missing_input not in ("fail", "skip"):
            raise TimerReplayError(f"timer {name} has unknown on_missing_input")
        if self.expires_at is not None and self.expires_at.utcoffset() is None:
            raise TimerReplayError(f"timer {name} needs a timezone-aware expires_at")
        if isinstance(self.scope, str) or not all(
            isinstance(item, str) and item for item in self.scope
        ):
            raise TimerReplayError(f"timer {name} scope must be a sequence of symbols")

    @property
    def opens(self) -> bool:
        return self.kind != "periodic" if self.include_open is None else self.include_open


@dataclass(frozen=True, slots=True)
class BarInput:
    """A completed bar labelled by its period end and visible from ``known_at``.

    Download or ingest time is never a visibility or readiness input.
    """

    symbol: str
    interval: timedelta
    timestamp: datetime
    open: float
    close: float
    known_at: datetime | None = None

    @property
    def visible_at(self) -> datetime:
        return self.timestamp if self.known_at is None else self.known_at


@dataclass(frozen=True, slots=True)
class TimerInvocation:
    subscription_id: str
    boundary: datetime
    trading_day: date | None

    @property
    def identity(self) -> str:
        return f"{self.subscription_id}@{self.boundary.isoformat()}"


@dataclass(frozen=True, slots=True)
class TimerView:
    """Bars visible at ``at``: every bar whose ``known_at`` is not after ``at``."""

    at: datetime
    bars: tuple[BarInput, ...]


@dataclass(frozen=True, slots=True)
class TimerDecision:
    """Targets to submit, subscriptions to cancel and new subscriptions to schedule.

    Each ``schedule`` entry gets a run-unique id and only boundaries strictly after the
    decision's clock; it cannot be cancelled by the decision that requests it.
    """

    targets: Mapping[str, float] = field(default_factory=dict)
    cancel: tuple[str, ...] = ()
    schedule: tuple[TimerSubscription, ...] = ()


_DURATION = re.compile(
    r"(-)?P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d{1,6})?)S)?)?", re.ASCII
)


def _parse_duration(text: Any, name: str) -> timedelta:
    match = _DURATION.fullmatch(text) if isinstance(text, str) else None
    if match is None or text.endswith(("P", "T")):
        raise TimerReplayError(f"{name} must be an ISO 8601 duration such as PT30M: {text!r}")
    days, hours, minutes, seconds = (float(part or 0) for part in match.groups()[1:])
    value = timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
    return -value if match.group(1) else value


def _format_duration(value: timedelta) -> str:
    sign, value = ("-", -value) if value < timedelta(0) else ("", value)
    hours, rest = divmod(value.seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    text = f"{sign}P{value.days}D" if value.days else f"{sign}P"
    clock = "".join(f"{amount}{unit}" for amount, unit in ((hours, "H"), (minutes, "M")) if amount)
    if value.microseconds:
        clock += f"{seconds}.{value.microseconds:06d}".rstrip("0") + "S"
    elif seconds or (not clock and not value.days):
        clock += f"{seconds}S"
    return text + (f"T{clock}" if clock else "")


def subscription_record(subscription: TimerSubscription) -> dict[str, Any]:
    """JSON values of a subscription: ISO 8601 durations and timezone-aware instants."""
    record: dict[str, Any] = {}
    for item in fields(subscription):
        value = getattr(subscription, item.name)
        if isinstance(value, datetime):
            value = value.isoformat()
        elif isinstance(value, timedelta):
            value = _format_duration(value)
        elif item.name == "requires":
            value = [
                {"symbol": need.symbol, "interval": _format_duration(need.interval)}
                for need in value
            ]
        elif isinstance(value, tuple):
            value = list(value)
        record["id" if item.name == "subscription_id" else item.name] = value
    return record


_INSTANTS = ("at", "expires_at")
_DURATIONS = ("every", "offset")


def subscription_from_record(record: Mapping[str, Any]) -> TimerSubscription:
    """Inverse of :func:`subscription_record`; the record's times must be timezone-aware."""
    values: dict[str, Any] = {}
    names = {item.name for item in fields(TimerSubscription)} - {"subscription_id"}
    for key, value in record.items():
        if key not in names | {"id"}:
            raise TimerReplayError(f"unknown timer field {key!r}")
        if value is None:
            continue
        if key in _INSTANTS:
            if isinstance(value, str):
                try:
                    value = datetime.fromisoformat(value)
                except ValueError as exc:
                    raise TimerReplayError(f"invalid timer {key}: {exc}") from None
            if not isinstance(value, datetime) or value.utcoffset() is None:
                raise TimerReplayError(f"timer {key} must be a timezone-aware instant")
        elif key in _DURATIONS:
            value = _parse_duration(value, key)
        elif key == "requires":
            value = tuple(
                InputRequirement(str(need["symbol"]), _parse_duration(need["interval"], "interval"))
                for need in value
            )
        elif isinstance(value, list):
            value = tuple(value)
        values["subscription_id" if key == "id" else key] = value
    return TimerSubscription(**values)


Decide = Callable[[TimerInvocation, TimerView], TimerDecision | Mapping[str, float]]
Submit = Callable[[datetime, tuple[tuple[TimerInvocation, Mapping[str, float]], ...]], None]
Resolve = Callable[[str, TimerInvocation], str | None]


@dataclass(frozen=True, slots=True)
class PlannedBoundary:
    invocation: TimerInvocation
    order: int
    status: Literal["scheduled", "skipped", "cancelled"]
    reason: str | None = None
    calendar_known_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class _Window:
    start: datetime
    end: datetime
    night: bool


@dataclass(frozen=True, slots=True)
class _Day:
    day: date
    windows: tuple[_Window, ...]
    known_at: datetime | None


def _row(calendar: CalendarSchedule, day: date) -> tuple[bool, datetime | None]:
    # The trading calendar is exempt from point-in-time checks; known_at is provenance only.
    if day not in calendar:
        raise TimerReplayError(f"trading calendar has no row for {day}")
    return calendar[day]


def _previous_trading_day(calendar: CalendarSchedule, day: date) -> date:
    for back in range(1, _PREVIOUS_DAY_SEARCH + 1):
        current = day - timedelta(days=back)
        if _row(calendar, current)[0]:
            return current
    raise TimerReplayError(f"no previous trading day within {_PREVIOUS_DAY_SEARCH} days of {day}")


def _window(base: date, window: SessionWindow, zone: ZoneInfo, night: bool) -> _Window:
    start = datetime.combine(base, window.start, tzinfo=zone)
    end = datetime.combine(base, window.end, tzinfo=zone)
    if end <= start:
        end += timedelta(days=1)
    return _Window(start, end, night)


def _session_days(
    sessions: TradingSessions, calendar: CalendarSchedule, start: date, end: date
) -> tuple[list[_Day], list[tuple[date, datetime, str, datetime | None]]]:
    """Return trading days with held windows and closures as ``(day, at, reason, known_at)``."""
    zone = ZoneInfo(sessions.timezone)
    day_template = [w for w in sessions.windows if not w.previous_evening]
    night_template = [w for w in sessions.windows if w.previous_evening]
    days: list[_Day] = []
    closures: list[tuple[date, datetime, str, datetime | None]] = []
    current = start
    while current <= end:
        trading, known_at = _row(calendar, current)
        same_day = [_window(current, w, zone, False) for w in day_template]
        if not trading:
            closures.append((current, same_day[0].start, "non-trading day", known_at))
        else:
            night: list[_Window] = []
            if night_template:
                previous = _previous_trading_day(calendar, current)
                held = [_window(previous, w, zone, True) for w in night_template]
                gap = (previous + timedelta(days=n) for n in range(1, (current - previous).days))
                if all(item.weekday() >= 5 for item in gap):
                    night = held
                else:
                    reason = "previous-evening session not held after a market closure"
                    closures.append((current, held[0].start, reason, known_at))
            days.append(_Day(current, tuple(night + same_day), known_at))
        current += timedelta(days=1)
    return days, closures


def _classify(
    point: datetime, windows: Sequence[_Window], subscription: TimerSubscription
) -> str | None:
    """Return ``None`` when ``point`` fires, else the skip reason."""
    endpoint = False
    for window in windows:
        if window.start < point < window.end:
            return None
        if point == window.start:
            if subscription.opens:
                return None
            endpoint = True
        if point == window.end:
            if subscription.include_close:
                return None
            endpoint = True
    if endpoint:
        return "session endpoint excluded"
    sessions = [[w for w in windows if w.night], [w for w in windows if not w.night]]
    for group in sessions:
        if group and group[0].start < point < group[-1].end:
            return None if subscription.fire_in_breaks else "session break"
    return "outside trading session"


def plan_boundaries(
    subscriptions: Sequence[TimerSubscription],
    *,
    sessions: TradingSessions,
    calendar: CalendarSchedule,
    start: date,
    end: date,
    first_order: int = 0,
) -> tuple[PlannedBoundary, ...]:
    """Derive every subscription boundary in ``[start, end]`` from the admitted calendar.

    Orders count from ``first_order`` in declaration order.

    The trading calendar is not checked point-in-time: each boundary carries the ``known_at``
    of the calendar row it derives from as provenance only.
    """
    names = [item.subscription_id for item in subscriptions]
    if len(names) != len(set(names)):
        raise TimerReplayError(f"duplicate timer subscription ids: {sorted(names)}")
    zone = ZoneInfo(sessions.timezone)
    days, closures = _session_days(sessions, calendar, start, end)
    planned: dict[tuple[str, datetime], PlannedBoundary] = {}

    def add(
        order: int,
        subscription: TimerSubscription,
        point: datetime,
        day: date | None,
        reason: str | None,
        known_at: datetime | None,
    ) -> None:
        point = point.astimezone(zone)
        status: Literal["scheduled", "skipped", "cancelled"] = "scheduled"
        if reason is not None:
            status = "skipped"
        if subscription.expires_at is not None and point > subscription.expires_at:
            status, reason = "cancelled", "subscription expired"
        invocation = TimerInvocation(subscription.subscription_id, point, day)
        planned.setdefault(
            (subscription.subscription_id, point),
            PlannedBoundary(invocation, order, status, reason, known_at),
        )

    for order, subscription in enumerate(subscriptions, start=first_order):
        if subscription.kind == "once":
            assert subscription.at is not None
            point = subscription.at.astimezone(zone)
            hit = next((d for d in days if d.windows[0].start <= point <= d.windows[-1].end), None)
            if hit is not None:
                reason = _classify(point, hit.windows, subscription)
                add(order, subscription, point, hit.day, reason, hit.known_at)
            elif start <= point.date() <= end:
                trading, known_at = _row(calendar, point.date())
                why = "outside trading session" if trading else "non-trading day"
                add(order, subscription, point, None, why, known_at)
            else:
                add(order, subscription, point, None, _OUTSIDE, None)
            continue
        for closure_day, at, reason, known_at in closures:
            add(order, subscription, at, closure_day, reason, known_at)
        for day in days:
            if subscription.kind == "session_relative":
                base = (
                    day.windows[0].start if subscription.anchor == "open" else day.windows[-1].end
                )
                point = base + subscription.offset
                add(
                    order,
                    subscription,
                    point,
                    day.day,
                    _classify(point, day.windows, subscription),
                    day.known_at,
                )
                continue
            assert subscription.every is not None
            for group in (
                [w for w in day.windows if w.night],
                [w for w in day.windows if not w.night],
            ):
                if not group:
                    continue
                point = group[0].start
                while point <= group[-1].end:
                    add(
                        order,
                        subscription,
                        point,
                        day.day,
                        _classify(point, day.windows, subscription),
                        day.known_at,
                    )
                    point += subscription.every
    return tuple(sorted(planned.values(), key=lambda p: (p.invocation.boundary, p.order)))


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _period_ends(days: Sequence[_Day], interval: timedelta) -> list[datetime]:
    ends: list[datetime] = []
    for day in days:
        for window in day.windows:
            point = window.start + interval
            while point < window.end:
                ends.append(point)
                point += interval
            ends.append(window.end)
    return sorted(set(ends))


class TimerReplay:
    """Replay timer subscriptions and completed bars through one :class:`RunClockQueue`.

    The batch input is complete when the replay starts, so the queue closes its input before
    draining and every clock's bucket is closed before its timers run. Bars enter the queue
    at ``known_at`` (``bar-known-at``, rank 1) and timers at their boundary (``timer``,
    rank 2) with the declaration index as source sequence. Required inputs are checked
    after the bucket at the boundary closes: a missing completed bar fails the run by
    default or, with ``on_missing_input="skip"``, skips the boundary with the reason. No
    other symbol or interval substitutes it. Targets of all invocations at one clock are
    submitted together at the owner step; two subscriptions whose targets or ``scope``
    manage one contract at the same clock fail the run.

    ``resolve`` maps a required, target or scope symbol to the physical contract it names
    for an invocation, or ``None`` when it names none; by default every symbol is physical.
    Cancellations recorded in a restored ``ledger`` apply also to boundaries the ledger does
    not contain, so a replay may be split into consecutive windows that share one ledger.
    With ``target_interval``, every decided target also needs its contract's completed bar
    of that interval visible at the boundary, under the subscription's missing-input policy.

    A decision's ``schedule`` registers new subscriptions while the queue drains. Their
    source sequence continues after the initial subscriptions in request order, so at one
    instant initial timers run first. Only boundaries strictly after the requesting clock
    enter the queue; a requested boundary outside the replay window is left to the window
    that contains it. The requester's ``fired`` record keeps the request, and before
    draining, requests in a restored ``ledger`` are registered again in record order.
    """

    def __init__(
        self,
        subscriptions: Sequence[TimerSubscription],
        *,
        sessions: TradingSessions,
        calendar: CalendarSchedule,
        start: date,
        end: date,
        decide: Decide,
        submit: Submit,
        bars: Iterable[BarInput] = (),
        ledger: Mapping[str, Mapping[str, Any]] | None = None,
        resolve: Resolve | None = None,
        target_interval: timedelta | None = None,
    ) -> None:
        self._subscriptions = list(subscriptions)
        self._plan = plan_boundaries(
            self._subscriptions, sessions=sessions, calendar=calendar, start=start, end=end
        )
        self._planned = list(self._plan)
        self._window = (sessions, calendar, start, end)
        self._days, _ = _session_days(sessions, calendar, start, end)
        self._bars = tuple(bars)
        self._decide = decide
        self._submit = submit
        self._ledger: dict[str, dict[str, Any]] = {
            key: dict(value) for key, value in (ledger or {}).items()
        }
        self._order = {s.subscription_id: i for i, s in enumerate(self._subscriptions)}
        self._resolve = resolve
        self._target_interval = target_interval

    @property
    def plan(self) -> tuple[PlannedBoundary, ...]:
        """Boundaries of the initial subscriptions."""
        return self._plan

    def period_ends(self, interval: timedelta) -> tuple[datetime, ...]:
        """Every period end of ``interval`` bars in the replayed sessions."""
        return tuple(_period_ends(self._days, interval))

    def _physical(self, symbol: str, invocation: TimerInvocation) -> str | None:
        return symbol if self._resolve is None else self._resolve(symbol, invocation)

    @property
    def subscriptions(self) -> tuple[TimerSubscription, ...]:
        """Initial subscriptions followed by those requested at run time, in request order."""
        return tuple(self._subscriptions)

    def _invalid(self, cancel: Sequence[str], schedule: Sequence[Any], at: datetime) -> str | None:
        requested: list[str] = []
        for item in schedule:
            if not isinstance(item, TimerSubscription):
                return f"schedule entry {item!r} is not a TimerSubscription"
            name = item.subscription_id
            if name in self._order or name in requested:
                return f"schedules duplicate subscription id {name}"
            requested.append(name)
            if item.kind == "once" and item.at is not None and item.at <= at:
                return (
                    f"schedules once timer {name} at {item.at.isoformat()}, not strictly after "
                    f"{at.isoformat()}"
                )
        if same := [name for name in cancel if name in requested]:
            return f"cancels subscription {same[0]} requested by the same decision"
        unknown = [name for name in cancel if name not in self._order]
        return f"cancels unknown subscription {unknown[0]}" if unknown else None

    @property
    def ledger(self) -> Mapping[str, Mapping[str, Any]]:
        """Persistable decision records keyed by invocation identity."""
        return MappingProxyType({key: dict(value) for key, value in self._ledger.items()})

    def _record(self, planned: PlannedBoundary, status: str, **values: Any) -> dict[str, Any]:
        invocation = planned.invocation
        known_at = planned.calendar_known_at
        record: dict[str, Any] = {
            "subscription_id": invocation.subscription_id,
            "boundary": invocation.boundary.isoformat(),
            "trading_day": None if invocation.trading_day is None else str(invocation.trading_day),
            "status": status,
            "reason": None,
            "scheduled_time": invocation.boundary.isoformat(),
            "fired_time": None,
            "event_time": None,
            "visible_time": None,
            "targets": {},
            "cancel": [],
            "submitted": False,
            "calendar_known_at": None if known_at is None else known_at.isoformat(),
        }
        record.update(values)
        self._ledger[invocation.identity] = record
        return record

    def run(self) -> tuple[Mapping[str, Any], ...]:
        """Run to the end of input and return the decision records in schedule order."""
        queue: RunClockQueue[BarInput | PlannedBoundary] = RunClockQueue(watermarked=True)
        unique: dict[tuple[str, timedelta, datetime], BarInput] = {}
        for bar in self._bars:
            key = (bar.symbol, bar.interval, bar.timestamp)
            if key in unique:
                raise TimerReplayError(
                    f"duplicate bar for {bar.symbol} {bar.interval} ending "
                    f"{bar.timestamp.isoformat()}; rows are not deduplicated"
                )
            unique[key] = bar
        keys = sorted(unique.items())
        for sequence, (_, bar) in enumerate(keys):
            if bar.timestamp.utcoffset() is None or bar.visible_at < bar.timestamp:
                raise TimerReplayError(
                    f"bar {bar.symbol} {bar.timestamp} must be timezone-aware and known no "
                    "earlier than its period end"
                )
            queue.push(bar.visible_at, "bar-known-at", sequence, bar)
        for planned in self._plan:
            identity = planned.invocation.identity
            if planned.status == "scheduled":
                queue.push(planned.invocation.boundary, "timer", planned.order, planned)
            elif identity not in self._ledger:
                self._record(planned, planned.status, reason=planned.reason)
        queue.close_input()
        visible: dict[tuple[str, timedelta, datetime], BarInput] = {}
        ends: dict[timedelta, list[datetime]] = {}
        cancelled: dict[str, datetime] = {}
        for record in self._ledger.values():
            if record["status"] == "fired":
                fired_at = datetime.fromisoformat(record["fired_time"])
                for name in record.get("cancel", ()):
                    if name not in cancelled or fired_at < cancelled[name]:
                        cancelled[name] = fired_at
        pending: list[str] = []
        sessions, calendar, start, end = self._window

        def register(schedule: Sequence[TimerSubscription], at: datetime) -> None:
            first = len(self._subscriptions)
            planned = plan_boundaries(
                schedule,
                sessions=sessions,
                calendar=calendar,
                start=start,
                end=end,
                first_order=first,
            )
            for index, item in enumerate(schedule, start=first):
                self._subscriptions.append(item)
                self._order[item.subscription_id] = index
            for boundary in planned:
                if boundary.invocation.boundary <= at or boundary.reason == _OUTSIDE:
                    continue
                self._planned.append(boundary)
                if boundary.status == "scheduled":
                    queue.push(boundary.invocation.boundary, "timer", boundary.order, boundary)
                elif boundary.invocation.identity not in self._ledger:
                    self._record(boundary, boundary.status, reason=boundary.reason)

        for identity, record in list(self._ledger.items()):
            if record["status"] == "fired" and record.get("schedule"):
                try:
                    restored = [subscription_from_record(item) for item in record["schedule"]]
                except (TimerReplayError, TypeError, KeyError) as exc:
                    raise TimerReplayError(
                        f"timer {identity}: invalid recorded schedule: {exc}"
                    ) from exc
                register(restored, datetime.fromisoformat(record["fired_time"]))

        def completed(
            name: str, interval: timedelta, invocation: TimerInvocation, at: datetime, what: str
        ) -> tuple[str | None, BarInput | None]:
            grid = ends.setdefault(interval, _period_ends(self._days, interval))
            index = bisect_right(grid, at)
            if index == 0:
                return f"{what} {name} {interval} has no period end", None
            symbol = self._physical(name, invocation)
            if symbol is None:
                return f"{what} {name} resolves to no contract", None
            named = name if symbol == name else f"{name} ({symbol})"
            bar = visible.get((symbol, interval, grid[index - 1]))
            if bar is None:
                reason = (
                    f"{what} {named} {interval} ending "
                    f"{grid[index - 1].isoformat()} missing at {at.isoformat()}"
                )
                return reason, None
            return None, bar

        def ready(planned: PlannedBoundary, at: datetime) -> tuple[str | None, list[BarInput]]:
            subscription = self._subscriptions[planned.order]
            found: list[BarInput] = []
            for need in subscription.requires:
                reason, bar = completed(
                    need.symbol, need.interval, planned.invocation, at, "required input"
                )
                if bar is None:
                    return reason, []
                found.append(bar)
            return None, found

        def on_event(event: ScheduledEvent[BarInput | PlannedBoundary]) -> None:
            payload = event.payload
            if isinstance(payload, BarInput):
                visible[(payload.symbol, payload.interval, payload.timestamp)] = payload
                return
            invocation = payload.invocation
            identity = invocation.identity
            previous = self._ledger.get(identity)
            if previous is not None:
                if previous["status"] == "failed":
                    raise TimerReplayError(f"timer {identity}: {previous['reason']}")
                if previous["status"] == "fired":
                    fired_at = datetime.fromisoformat(previous["fired_time"])
                    for name in previous.get("cancel", ()):
                        cancelled.setdefault(name, fired_at)
                    if not previous["submitted"]:
                        pending.append(identity)
                return
            subscription_id = invocation.subscription_id
            if subscription_id in cancelled and event.clock > cancelled[subscription_id]:
                self._record(
                    payload,
                    "cancelled",
                    reason=f"cancelled at {cancelled[subscription_id].isoformat()}",
                )
                return
            reason, found = ready(payload, event.clock)
            if reason is not None:
                if self._subscriptions[payload.order].on_missing_input == "skip":
                    self._record(payload, "skipped", reason=reason)
                    return
                self._record(payload, "failed", reason=reason)
                raise TimerReplayError(f"timer {identity}: {reason}")
            view = TimerView(event.clock, tuple(visible.values()))
            try:
                result = self._decide(invocation, view)
            except Exception as exc:
                raise TimerReplayError(f"timer {identity} decision failed: {exc}") from exc
            # Validate before the ledger records "fired": a restart replays fired records.
            invalid: str | None
            try:
                decision = result if isinstance(result, TimerDecision) else TimerDecision(result)
                targets = {str(k): float(v) for k, v in decision.targets.items()}
                cancel = [str(name) for name in decision.cancel]
                schedule = tuple(decision.schedule)
            except (TypeError, ValueError, AttributeError) as exc:
                invalid = f"invalid decision: {exc}"
            else:
                invalid = self._invalid(cancel, schedule, event.clock)
            if invalid is not None:
                self._record(payload, "failed", reason=invalid)
                raise TimerReplayError(f"timer {identity}: {invalid}")
            if self._target_interval is not None:
                for symbol in sorted(targets):
                    reason, bar = completed(
                        symbol, self._target_interval, invocation, event.clock, "target"
                    )
                    if bar is None:
                        if self._subscriptions[payload.order].on_missing_input == "skip":
                            self._record(payload, "skipped", reason=reason)
                            return
                        self._record(payload, "failed", reason=reason)
                        raise TimerReplayError(f"timer {identity}: {reason}")
                    found.append(bar)
            self._record(
                payload,
                "fired",
                fired_time=event.clock.isoformat(),
                event_time=_iso(max((b.timestamp for b in found), default=None)),
                visible_time=_iso(max((b.visible_at for b in found), default=None)),
                targets=targets,
                cancel=cancel,
                **(
                    {"schedule": [subscription_record(item) for item in schedule]}
                    if schedule
                    else {}
                ),
            )
            for name in cancel:
                cancelled.setdefault(name, event.clock)
            if schedule:
                register(schedule, event.clock)
            pending.append(identity)

        def on_step(at: datetime) -> None:
            if not pending:
                return
            owners: dict[str, tuple[str, bool]] = {}
            batch: list[tuple[TimerInvocation, Mapping[str, float]]] = []
            for identity in pending:
                record = self._ledger[identity]
                name = record["subscription_id"]
                invocation = TimerInvocation(
                    name,
                    datetime.fromisoformat(record["boundary"]),
                    date.fromisoformat(record["trading_day"]) if record["trading_day"] else None,
                )
                scope = self._subscriptions[self._order[name]].scope
                claims = [(symbol, True) for symbol in record["targets"]]
                claims += [(symbol, False) for symbol in scope]
                for symbol, targeted in claims:
                    physical = self._physical(symbol, invocation) or symbol
                    owner = owners.get(physical)
                    if owner is not None and owner[0] != name:
                        what = "targets" if targeted and owner[1] else "managed scope"
                        raise TimerReplayError(
                            f"overlapping {what} for {physical} at {at.isoformat()} from "
                            f"subscriptions {owner[0]} and {name}"
                        )
                    owners.setdefault(physical, (name, targeted))
                batch.append((invocation, MappingProxyType(dict(record["targets"]))))
            self._submit(at, tuple(batch))
            for identity in pending:
                self._ledger[identity]["submitted"] = True
            pending.clear()

        queue.drain(on_event, on_step)
        ordered = sorted(self._planned, key=lambda p: (p.invocation.boundary, p.order))
        return tuple(
            dict(self._ledger[p.invocation.identity])
            for p in ordered
            if p.invocation.identity in self._ledger
        )
