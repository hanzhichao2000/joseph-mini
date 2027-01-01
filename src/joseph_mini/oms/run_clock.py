"""Host-owned backtest run clock and deterministic event queue.

Events are ordered by ``(clock, category_rank, source_sequence)``. The owner step at a clock
runs after every event at that clock, and the run clock never moves backwards.

A watermarked queue closes the bucket at a clock explicitly: events are taken only up to the
watermark until the input is closed, and no event may be pushed at or before the watermark.
After the input closes, only host-scheduled ``timer`` events strictly later than the current
run clock may still be pushed; market events are refused.
An exception raised while processing an event or an owner step stops the queue; the event has
already been consumed, so every later operation fails instead of continuing a partial clock.
"""

import heapq
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from importlib import import_module
from types import MappingProxyType
from typing import Generic, Literal, TypeVar

from .host import OrderOwnerError

EventCategory = Literal["tick", "bar-known-at", "timer"]
CATEGORY_RANK = MappingProxyType({"tick": 0, "bar-known-at": 1, "timer": 2})

PayloadT = TypeVar("PayloadT")


class RunClockError(OrderOwnerError):
    """An event would move the run clock backwards or reorder consumed events."""


@dataclass(frozen=True, slots=True)
class ScheduledEvent(Generic[PayloadT]):
    clock: datetime
    category: EventCategory
    source_sequence: int
    payload: PayloadT = field(compare=False)

    @property
    def key(self) -> tuple[datetime, int, int]:
        return self.clock, CATEGORY_RANK[self.category], self.source_sequence


class RunClockQueue(Generic[PayloadT]):
    """Single run clock advanced only by taking events from the schedule.

    ``source_sequence`` is the deterministic stream or timer-schedule ordinal of the
    event; ordering never depends on insertion, hash, dict or set iteration order.
    A pushed event whose key is at or before an already-consumed position is refused
    with :class:`RunClockError`; the clock stays where it is.

    With ``watermarked=True`` the source declares when a clock is complete through
    :meth:`advance_watermark` or :meth:`close_input`. Without it, the queue treats its
    current contents as the whole input, as before.
    """

    def __init__(self, *, watermarked: bool = False, precision: str = "microsecond") -> None:
        if precision not in ("microsecond", "nanosecond"):
            raise RunClockError(f"unsupported run clock precision {precision!r}")
        self._exact_clock: type[datetime] | None = None
        if precision == "nanosecond":
            try:
                EpochNanosecond = import_module("joseph_api.clock").EpochNanosecond
            except ImportError:
                raise RunClockError("nanosecond clock support is unavailable") from None
            self._exact_clock = EpochNanosecond
        self._heap: list[tuple[tuple[datetime, int, int], ScheduledEvent[PayloadT]]] = []
        self._keys: set[tuple[datetime, int, int]] = set()
        self._clock: datetime | None = None
        self._last_key: tuple[datetime, int, int] | None = None
        self._stepped: datetime | None = None
        self._ticks_closed: datetime | None = None
        self._aware: bool | None = None
        self._watermarked = watermarked
        self._watermark: datetime | None = None
        self._input_closed = False
        self._failure: str | None = None
        self._draining = False

    @property
    def clock(self) -> datetime | None:
        return self._clock

    @property
    def watermark(self) -> datetime | None:
        return self._watermark

    @property
    def input_closed(self) -> bool:
        return self._input_closed

    def __len__(self) -> int:
        return len(self._heap)

    def _check_running(self) -> None:
        if self._failure is not None:
            raise RunClockError(f"run clock stopped: {self._failure}")

    def advance_watermark(self, clock: datetime) -> None:
        """Declare that no further event will arrive at or before ``clock``."""
        self._check_running()
        if not self._watermarked:
            raise RunClockError("advance_watermark requires a watermarked queue")
        if self._exact_clock is not None and not isinstance(clock, self._exact_clock):
            raise RunClockError("nanosecond watermark requires an exact epoch clock")
        if self._input_closed:
            raise RunClockError("input is closed")
        if self._watermark is not None and clock < self._watermark:
            raise RunClockError(
                f"watermark {clock.isoformat()} is before {self._watermark.isoformat()}"
            )
        self._watermark = clock

    def close_input(self) -> None:
        """Declare the end of input; every queued clock may now close."""
        self._check_running()
        self._input_closed = True

    def _ready(self, clock: datetime) -> bool:
        if not self._watermarked or self._input_closed:
            return True
        return self._watermark is not None and clock <= self._watermark

    def push(
        self,
        clock: datetime,
        category: EventCategory,
        source_sequence: int,
        payload: PayloadT,
    ) -> ScheduledEvent[PayloadT]:
        return self._push(clock, category, source_sequence, payload, host_timer=False)

    def _push_host_timer(self, clock: datetime, source_sequence: int, payload: PayloadT) -> None:
        """Schedule host-owned work without changing the closed market input."""
        self._push(clock, "timer", source_sequence, payload, host_timer=True)

    def _push(
        self,
        clock: datetime,
        category: EventCategory,
        source_sequence: int,
        payload: PayloadT,
        *,
        host_timer: bool,
    ) -> ScheduledEvent[PayloadT]:
        self._check_running()
        if not isinstance(clock, datetime):
            raise RunClockError(f"event clock must be a datetime, got {clock!r}")
        if self._exact_clock is not None and not isinstance(clock, self._exact_clock):
            raise RunClockError("nanosecond event requires an exact epoch clock")
        if category not in CATEGORY_RANK:
            raise RunClockError(f"unknown event category {category!r}")
        if type(source_sequence) is not int or source_sequence < 0:
            raise RunClockError(f"source_sequence must be a non-negative int: {source_sequence!r}")
        aware = clock.utcoffset() is not None
        if self._aware is not None and aware != self._aware:
            raise RunClockError("event clocks must be consistently naive or timezone-aware")
        event = ScheduledEvent(clock, category, source_sequence, payload)
        key = event.key
        if self._stepped is not None and clock <= self._stepped:
            raise RunClockError(
                f"{category} event at {clock.isoformat()} is not after the owner step at "
                f"{self._stepped.isoformat()}; the run clock does not move backwards"
            )
        if category == "tick" and self._ticks_closed is not None and clock <= self._ticks_closed:
            raise RunClockError(f"tick group at {clock.isoformat()} is already closed")
        if self._last_key is not None and key <= self._last_key:
            raise RunClockError(
                f"{category} event {key!r} is not after consumed event {self._last_key!r}"
            )
        if key in self._keys:
            raise RunClockError(f"duplicate event key {key!r}")
        if self._input_closed:
            # Only the host schedules after the input closes: a timer strictly later than now.
            if category != "timer":
                raise RunClockError(f"{category} event at {clock.isoformat()} after input closed")
            if self._clock is not None and clock <= self._clock:
                raise RunClockError(
                    f"timer event at {clock.isoformat()} after input closed is not after the "
                    f"run clock {self._clock.isoformat()}"
                )
        elif not host_timer and self._watermark is not None and clock <= self._watermark:
            raise RunClockError(
                f"{category} event at {clock.isoformat()} is at or before the closed watermark "
                f"{self._watermark.isoformat()}"
            )
        self._aware = aware
        self._keys.add(key)
        heapq.heappush(self._heap, (key, event))
        return event

    def peek(self) -> ScheduledEvent[PayloadT] | None:
        return self._heap[0][1] if self._heap else None

    def pop(self) -> ScheduledEvent[PayloadT]:
        self._check_running()
        if self._draining:
            raise RunClockError("cannot pop while draining")
        return self._pop()

    def _pop(self) -> ScheduledEvent[PayloadT]:
        if not self._heap:
            raise RunClockError("event queue is empty")
        key, event = heapq.heappop(self._heap)
        self._keys.discard(key)
        self._last_key = key
        self._clock = event.clock
        return event

    def _begin_native_drain(self) -> None:
        """Reserve this queue for the native loop until its boundary completes."""
        self._check_running()
        if self._draining:
            raise RunClockError("cannot drain while draining")
        self._draining = True

    def _native_pop(self) -> ScheduledEvent[PayloadT]:
        self._check_running()
        if not self._draining:
            raise RunClockError("native drain is not active")
        head = self.peek()
        if head is None or not self._ready(head.clock):
            raise RunClockError("native event bucket is not closed")
        return self._pop()

    def _native_close_ticks(self, clock: datetime) -> None:
        self._check_running()
        if not self._draining or self._clock != clock:
            raise RunClockError("cannot close an inactive tick group")
        self._ticks_closed = clock

    def _native_step(self, clock: datetime) -> None:
        self._check_running()
        if not self._draining or self._clock != clock:
            raise RunClockError("cannot step an inactive run clock")
        self._stepped = clock

    def _end_native_drain(self, *, failed: bool) -> None:
        if self._draining:
            if failed:
                self._failure = "native tick driver failed"
            self._draining = False

    def drain(
        self,
        on_event: Callable[[ScheduledEvent[PayloadT]], None],
        on_step: Callable[[datetime], None],
        *,
        until: datetime | None = None,
        before_event: Callable[[ScheduledEvent[PayloadT]], None] | None = None,
        after_ticks: Callable[[datetime], None] | None = None,
    ) -> None:
        """Process events one at a time and step the owner after each clock.

        Events pushed by ``on_event`` join the same ordering. Events after ``until``
        stay queued. In a watermarked queue, events after the watermark stay queued until
        the watermark advances or the input closes. An exception from either callback stops
        the queue and propagates. ``before_event`` reconciles already-visible reports
        before the event decision. ``after_ticks`` runs once after the last tick at a
        closed clock, before bar and timer events. Neither callback schedules work.
        Callers must close complete input buckets and implement report visibility and
        accounting; the queue does not infer either from timestamps. For a tick-only
        bucket, ``after_ticks`` must reconcile any report already visible before it
        returns, so ``on_step`` sees it. Reports not yet visible must not be backdated.
        Nested ``drain`` and ``pop`` calls are refused; valid ``push`` calls remain allowed.
        """
        self._check_running()
        if (
            self._exact_clock is not None
            and until is not None
            and not isinstance(until, self._exact_clock)
        ):
            raise RunClockError("nanosecond drain requires an exact epoch clock")
        if self._draining:
            raise RunClockError("cannot drain while draining")
        self._draining = True
        try:
            self._drain(on_event, on_step, until, before_event, after_ticks)
        finally:
            self._draining = False

    def _drain(
        self,
        on_event: Callable[[ScheduledEvent[PayloadT]], None],
        on_step: Callable[[datetime], None],
        until: datetime | None,
        before_event: Callable[[ScheduledEvent[PayloadT]], None] | None,
        after_ticks: Callable[[datetime], None] | None,
    ) -> None:
        while self._heap:
            head = self._heap[0][1]
            if (until is not None and head.clock > until) or not self._ready(head.clock):
                return
            event = self._pop()
            try:
                if before_event is not None:
                    before_event(event)
                on_event(event)
            except BaseException as exc:
                self._failure = f"event {event.key!r} failed: {exc!r}"
                raise
            following = self.peek()
            if event.category == "tick" and (
                following is None or following.clock != event.clock or following.category != "tick"
            ):
                self._ticks_closed = event.clock
                if after_ticks is not None:
                    try:
                        after_ticks(event.clock)
                    except BaseException as exc:
                        self._failure = f"tick group at {event.clock.isoformat()} failed: {exc!r}"
                        raise
                following = self.peek()
            if following is None or following.clock != self._clock:
                clock = self._clock
                assert clock is not None
                self._stepped = clock
                try:
                    on_step(clock)
                except BaseException as exc:
                    self._failure = f"owner step at {clock.isoformat()} failed: {exc!r}"
                    raise
