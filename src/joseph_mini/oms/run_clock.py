"""Host-owned backtest run clock and deterministic event queue.

Events are ordered by ``(clock, category_rank, source_sequence)``. The owner step at a clock
runs after every event at that clock, and the run clock never moves backwards.
"""

import heapq
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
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
    """

    def __init__(self) -> None:
        self._heap: list[tuple[tuple[datetime, int, int], ScheduledEvent[PayloadT]]] = []
        self._keys: set[tuple[datetime, int, int]] = set()
        self._clock: datetime | None = None
        self._last_key: tuple[datetime, int, int] | None = None
        self._stepped: datetime | None = None
        self._aware: bool | None = None

    @property
    def clock(self) -> datetime | None:
        return self._clock

    def __len__(self) -> int:
        return len(self._heap)

    def push(
        self,
        clock: datetime,
        category: EventCategory,
        source_sequence: int,
        payload: PayloadT,
    ) -> ScheduledEvent[PayloadT]:
        if not isinstance(clock, datetime):
            raise RunClockError(f"event clock must be a datetime, got {clock!r}")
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
        if self._last_key is not None and key <= self._last_key:
            raise RunClockError(
                f"{category} event {key!r} is not after consumed event {self._last_key!r}"
            )
        if key in self._keys:
            raise RunClockError(f"duplicate event key {key!r}")
        self._aware = aware
        self._keys.add(key)
        heapq.heappush(self._heap, (key, event))
        return event

    def peek(self) -> ScheduledEvent[PayloadT] | None:
        return self._heap[0][1] if self._heap else None

    def pop(self) -> ScheduledEvent[PayloadT]:
        if not self._heap:
            raise RunClockError("event queue is empty")
        key, event = heapq.heappop(self._heap)
        self._keys.discard(key)
        self._last_key = key
        self._clock = event.clock
        return event

    def drain(
        self,
        on_event: Callable[[ScheduledEvent[PayloadT]], None],
        on_step: Callable[[datetime], None],
        *,
        until: datetime | None = None,
    ) -> None:
        """Process events one at a time and step the owner after each clock.

        Events pushed by ``on_event`` join the same ordering. Events after ``until``
        stay queued.
        """
        while self._heap:
            head = self._heap[0][1]
            if until is not None and head.clock > until:
                return
            on_event(self.pop())
            following = self.peek()
            if following is None or following.clock != self._clock:
                clock = self._clock
                assert clock is not None
                self._stepped = clock
                on_step(clock)
