"""Drive an admitted pure-Tick day through a restricted host port.

The host owns the account, source, checked session, rollback and publication.
This module does not discover or enable a Tick Batch runtime.
"""

from collections.abc import Callable, Iterable
from datetime import datetime
from inspect import signature
from typing import Any

from joseph_mini.batch_tick_memory import _OwnedQueue


def _drive_tick_day(
    queue: Any,
    *,
    port: Any,
    start: datetime,
    end: datetime,
    final_window: bool,
    mark_for: Callable[[Any], tuple[str, float, datetime] | None],
    decide: Callable[[Any], Iterable[Any]],
    after_step: Callable[[datetime], None] | None,
) -> None:
    """Process complete Tick groups and the admitted day-end boundary.

    A decision callback returns intents; it must not send physical orders. The
    host port revalidates each intent when submitted after its group is advanced
    and reconciled. The queue and checked source must be built from the same
    admitted input; this driver does not establish that identity.
    """
    if (
        not isinstance(start, datetime)
        or not isinstance(end, datetime)
        or start.utcoffset() is None
        or end.utcoffset() is None
        or start > end
        or type(final_window) is not bool
    ):
        raise ValueError("invalid tick day window")
    if not callable(mark_for) or not callable(decide):
        raise ValueError("tick day callbacks are required")  # noqa: TRY004
    drain = getattr(queue, "drain", None)
    peek = getattr(queue, "peek", None)
    required = ("begin_clock", "reconcile", "update_mark", "advance", "submit", "step", "finish")
    if (
        not callable(drain)
        or not callable(peek)
        or any(not callable(getattr(port, name, None)) for name in required)
    ):
        raise ValueError("tick day host port is unavailable")
    watermark = getattr(queue, "watermark", None)
    if getattr(queue, "input_closed", None) is not True and (
        not isinstance(watermark, datetime) or watermark < end
    ):
        raise ValueError("tick day input is not closed through its end")
    head = peek()
    if head is not None and head.clock < start:
        raise ValueError("tick event is before the day window")
    try:
        signature(drain).bind(
            decide, port.step, until=end, before_event=decide, after_ticks=port.step
        )
        signature(port.begin_clock).bind(start)
        signature(port.reconcile).bind(start)
        signature(port.update_mark).bind("symbol", 1.0, source_time=start, at=start)
        signature(port.advance).bind(until=start)
        signature(port.submit).bind(object(), at=start)
        signature(port.step).bind(start)
        signature(port.finish).bind(end)
    except (TypeError, ValueError):
        raise ValueError("tick day host port has incompatible signatures") from None

    active: datetime | None = None
    last_step: datetime | None = None
    intents: list[Any] = []

    def invoke(callback: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        # A host callback may catch a source error; do not let a poisoned input
        # continue to the next boundary, physical submission, or successful return.
        if isinstance(queue, _OwnedQueue):
            queue._owner._check()
        result = callback(*args, **kwargs)
        if isinstance(queue, _OwnedQueue):
            queue._owner._check()
        return result

    def before_event(event: Any) -> None:
        nonlocal active
        if event.category != "tick" or not start <= event.clock <= end:
            raise ValueError("event is outside the pure tick day")
        if active != event.clock:
            if intents:
                raise ValueError("tick intents remain from the previous clock")
            invoke(port.begin_clock, event.clock)
            active = event.clock
        invoke(port.reconcile, event.clock)

    def on_event(event: Any) -> None:
        mark = invoke(mark_for, event)
        if mark is not None:
            symbol, price, source_time = mark
            invoke(port.update_mark, symbol, price, source_time=source_time, at=event.clock)
        intents.extend(invoke(lambda: tuple(decide(event))))

    def after_ticks(at: datetime) -> None:
        invoke(port.advance, until=at)
        invoke(port.reconcile, at)

    def on_step(at: datetime) -> None:
        nonlocal last_step
        for intent in intents:
            invoke(port.submit, intent, at=at)
            invoke(port.reconcile, at)
        intents.clear()
        invoke(port.step, at)
        last_step = at
        if after_step is not None:
            invoke(after_step, at)

    drain(on_event, on_step, until=end, before_event=before_event, after_ticks=after_ticks)
    if last_step != end:
        invoke(port.begin_clock, end)
        invoke(port.reconcile, end)
        invoke(port.advance, until=end)
        invoke(port.reconcile, end)
        invoke(port.step, end)
    if final_window:
        invoke(port.finish, end)


def drive_tick_day(
    queue: Any,
    *,
    port: Any,
    start: datetime,
    end: datetime,
    final_window: bool,
    mark_for: Callable[[Any], tuple[str, float, datetime] | None],
    decide: Callable[[Any], Iterable[Any]],
    after_step: Callable[[datetime], None] | None = None,
) -> None:
    """Drive a day and invalidate an owned input on any failure, including its boundary."""
    try:
        _drive_tick_day(
            queue,
            port=port,
            start=start,
            end=end,
            final_window=final_window,
            mark_for=mark_for,
            decide=decide,
            after_step=after_step,
        )
    except BaseException:
        if isinstance(queue, _OwnedQueue):
            queue.abort()
        raise
