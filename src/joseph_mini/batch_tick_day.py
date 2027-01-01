"""Drive a pure-Tick day using the scheduler required by its profile.

The host owns account state, checked input, rollback and publication. Python
callbacks remain responsible for strategy decisions and the account port.
"""

from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from importlib import import_module
from inspect import signature
from typing import Any, cast

from joseph_mini.batch_tick_memory import _OwnedQueue

_DEADLINE_WAKEUP = object()


class _NativeQueue:
    """Expose only guarded queue operations to the Rust scheduler."""

    def __init__(self, queue: Any):
        self._queue = queue
        self._active = False
        self._failed = False
        self._last_event_clock: datetime | None = None

    def begin(self) -> None:
        self._queue._begin_native_drain()
        self._active = True

    def peek(self) -> Any:
        return self._queue.peek()

    def pop(self) -> Any:
        event = self._queue._native_pop()
        self._last_event_clock = event.clock
        return event

    def close_ticks(self, at: datetime) -> None:
        self._queue._native_close_ticks(at)

    def step(self, at: datetime) -> None:
        if self._last_event_clock == at:
            self._queue._native_step(at)

    def abort(self) -> None:
        self._failed = True
        self.close()
        if isinstance(self._queue, _OwnedQueue):
            self._queue.abort()

    def close(self) -> None:
        if self._active:
            self._queue._end_native_drain(failed=self._failed)
            self._active = False


class _NativeTickHost:
    def __init__(
        self,
        queue: Any,
        native_queue: _NativeQueue,
        port: Any,
        mark_for: Callable[..., Any],
        decide: Callable[..., Iterable[Any]],
        after_step: Callable[[datetime], None] | None,
        deadline_allowed: Callable[[datetime, datetime], bool] | None,
        deadline_supported: bool,
        oms_auto: Any,
        record_auto: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.queue = queue
        self.native_queue = native_queue
        self.port = port
        self.mark_for = mark_for
        self.decide = decide
        self.after_step_callback = after_step
        self.deadline_allowed = deadline_allowed
        self.deadline_supported = deadline_supported
        self.oms_auto = oms_auto
        self.record_auto = record_auto
        self.deadlines: set[datetime] = set()
        self.timer_sequence = 0
        self.end: datetime | None = None
        self.had_tick = False

    def invoke(self, callback: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        # A callback may catch a poisoned-source error; check both sides.
        if isinstance(self.queue, _OwnedQueue):
            self.queue._owner._check()
        result = callback(*args, **kwargs)
        if isinstance(self.queue, _OwnedQueue):
            self.queue._owner._check()
        return result

    def preflight(
        self,
        queue: Any,
        start: datetime,
        end: datetime,
        final: bool,
        advance_before: bool,
        *,
        native: bool = True,
    ) -> None:
        if (
            queue is not self.native_queue
            or not isinstance(start, datetime)
            or not isinstance(end, datetime)
            or start.utcoffset() is None
            or end.utcoffset() is None
            or start > end
            or type(final) is not bool
            or type(self.deadline_supported) is not bool
            or type(advance_before) is not bool
        ):
            raise ValueError("invalid tick day window")
        if not callable(self.mark_for) or not callable(self.decide):
            raise ValueError("tick day callbacks are required")  # noqa: TRY004
        required = (
            "begin_clock",
            "reconcile",
            "update_mark",
            "advance",
            "submit",
            "step",
            "finish",
        )
        if (
            any(not callable(getattr(self.port, name, None)) for name in required)
            or any(
                not callable(getattr(self.queue, name, None))
                for name in (
                    "peek",
                    "_begin_native_drain",
                    "_native_pop",
                    "_native_close_ticks",
                    "_native_step",
                    "_end_native_drain",
                )
            )
            or (advance_before and not callable(getattr(self.port, "advance_before", None)))
        ):
            raise ValueError("tick day host port is unavailable")
        watermark = getattr(self.queue, "watermark", None)
        if getattr(self.queue, "input_closed", None) is not True and (
            not isinstance(watermark, datetime) or watermark < end
        ):
            raise ValueError("tick day input is not closed through its end")
        head = self.invoke(self.queue.peek)
        if head is not None and head.clock < start:
            raise ValueError("tick event is before the day window")
        try:
            signature(self.port.begin_clock).bind(start)
            signature(self.port.reconcile).bind(start)
            signature(self.port.update_mark).bind("symbol", 1.0, source_time=start, at=start)
            signature(self.port.advance).bind(until=start)
            signature(self.port.submit).bind(object(), at=start)
            signature(self.port.step).bind(start)
            signature(self.port.finish).bind(end)
            if advance_before:
                signature(self.port.advance_before).bind(start)
        except (TypeError, ValueError):
            raise ValueError("tick day host port has incompatible signatures") from None
        self.end = end
        if native:
            self.invoke(self.native_queue.begin)

    def begin_clock(self, at: datetime) -> None:
        self.had_tick = False
        self.invoke(self.port.begin_clock, at)

    def advance_before(self, at: datetime) -> None:
        self.invoke(self.port.advance_before, at)

    def reconcile(self, at: datetime) -> None:
        self.invoke(self.port.reconcile, at)

    def on_tick(self, event: Any) -> tuple[Any, ...]:
        self.had_tick = True
        mark = self.invoke(self.mark_for, event)
        if mark is not None:
            symbol, price, source_time = mark[:3]
            if len(mark) == 4:
                self.invoke(
                    self.port.update_mark,
                    symbol,
                    price,
                    source_time=source_time,
                    at=event.clock,
                    exact=mark[3],
                )
            else:
                self.invoke(
                    self.port.update_mark, symbol, price, source_time=source_time, at=event.clock
                )
        return cast(tuple[Any, ...], self.invoke(lambda: tuple(self.decide(event))))

    def advance(self, at: datetime) -> None:
        if self.had_tick:
            self.invoke(self.native_queue.close_ticks, at)
        self.invoke(self.port.advance, until=at)

    def validate_timer(self, event: Any) -> None:
        def validate() -> None:
            if event.payload is not _DEADLINE_WAKEUP:
                raise ValueError("untrusted tick timer")

        self.invoke(validate)

    def validate_intents(self, intents: list[Any], at: datetime) -> None:
        self.invoke(self._validate_intents, intents, at)

    def _validate_intents(self, intents: list[Any], at: datetime) -> None:
        for intent in intents:
            deadline = getattr(intent, "deadline", None)
            if deadline is not None and not self.deadline_supported:
                raise ValueError("checked owner does not support deadlines")
            if deadline is not None and (
                not isinstance(deadline, datetime)
                or deadline.utcoffset() != timedelta(0)
                or self.end is None
                or not at < deadline <= self.end
                or (self.deadline_allowed is not None and not self.deadline_allowed(at, deadline))
            ):
                raise ValueError("tick order deadline is outside its admitted session")

    def _submit_physical(self, intent: Any, at: datetime) -> Any:
        if self.oms_auto is not None:
            from joseph_mini.batch_tick_auto import explicit_limit_reason

            reason = self.invoke(explicit_limit_reason, intent, self.port, at, self.oms_auto)
            if reason is not None:
                return self.invoke(self.port.reject_physical, intent, reason, at=at)
        deadline = getattr(intent, "deadline", None)
        admission = self.invoke(self.port.submit, intent, at=at)
        if (
            deadline is not None
            and getattr(admission, "admitted", None)
            and deadline not in self.deadlines
        ):
            schedule = getattr(self.queue, "_schedule_deadline", None)
            if schedule is None:
                schedule = self.queue._push_host_timer
            self.invoke(schedule, deadline, self.timer_sequence, _DEADLINE_WAKEUP)
            self.deadlines.add(deadline)
            self.timer_sequence += 1
        return admission

    def submit_intent(self, intent: Any, at: datetime) -> None:
        from joseph_mini.tick_strategy import TickCancelIntent, TickOrderIntent

        if isinstance(intent, TickCancelIntent):
            self.invoke(self.port.cancel, intent.order_id, at=at)
            return
        if isinstance(intent, TickOrderIntent):
            from joseph_mini.batch_tick_auto import (
                fallback_close_today_quantity,
                physical_child,
                plan_tick_auto,
            )

            if self.oms_auto is None or intent.offset != "AUTO":
                raise ValueError("automatic tick intent is not configured")
            plan = self.invoke(plan_tick_auto, intent, self.port, at, self.oms_auto)
            refused = plan["refused_quantity"]
            reasons = [plan["reason"]] if refused else []
            children = []

            def submit_child(child: Any) -> Any:
                admission = self._submit_physical(child, at)
                self.invoke(self.port.reconcile, at)
                if self.record_auto is not None:
                    children.append(
                        {
                            "order_id": child.order_id,
                            "offset": child.offset,
                            "quantity": int(child.quantity),
                            "reason": admission.refused[0].reason if admission.refused else None,
                        }
                    )
                return admission

            for index, leg in enumerate(plan["legs"]):
                child = physical_child(intent, leg, index)
                admission = submit_child(child)
                if admission.refused:
                    reasons.extend(item.reason for item in admission.refused)
                    remainder = leg["quantity"]
                    if (
                        leg["kind"] == "hedge_open"
                        and self.oms_auto.allow_close_today_fallback
                        and len(admission.refused) == 1
                        and self.invoke(
                            self.port.classify_automatic_refusal,
                            admission.refused[0].reason,
                            at=at,
                        )
                        == "risk_capacity"
                    ):
                        eligible = self.invoke(
                            fallback_close_today_quantity,
                            intent,
                            self.port,
                            at,
                            remainder,
                            self.oms_auto,
                        )
                        if eligible:
                            fallback = physical_child(
                                intent,
                                {"offset": "CLOSE_TODAY", "quantity": eligible},
                                len(plan["legs"]),
                            )
                            retry = submit_child(fallback)
                            if retry.admitted:
                                remainder -= eligible
                            else:
                                reasons.extend(item.reason for item in retry.refused)
                    refused += remainder + sum(
                        item["quantity"] for item in plan["legs"][index + 1 :]
                    )
                    break
            reason = "; ".join(reasons) if refused else None
            if refused:
                self.invoke(
                    self.port.record_auto_refusal,
                    intent.order_id,
                    f"automatic refused quantity {refused}: {reason}",
                    at=at,
                )
            if self.record_auto is not None:
                self.invoke(
                    self.record_auto,
                    {
                        "parent_order_id": intent.order_id,
                        "quantity": int(intent.quantity),
                        "refused_quantity": refused,
                        "reason": reason,
                        "children": children,
                    },
                )
            return
        self._submit_physical(intent, at)

    def step(self, at: datetime) -> None:
        self.invoke(self.native_queue.step, at)
        self.invoke(self.port.step, at)

    def after_step(self, at: datetime) -> None:
        if self.after_step_callback is not None:
            self.invoke(self.after_step_callback, at)

    def finish(self, end: datetime) -> None:
        self.invoke(self.port.finish, end)


def native_tick_driver() -> Callable[..., None]:
    """Require a compatible driver before opening advanced Tick input."""
    try:
        drive = import_module("gw_native._native").drive_tick_clocks
        signature(drive).bind(None, None, None, None, False, False)
    except (ImportError, AttributeError, TypeError, ValueError):
        raise ValueError("native tick clock scheduler is unavailable or incompatible") from None
    return cast(Callable[..., None], drive)


def _drive_microsecond_queue(
    host: _NativeTickHost, start: datetime, end: datetime, final: bool
) -> None:
    """Retain the original next-fresh-Tick path on the existing run clock."""
    host.preflight(host.native_queue, start, end, final, False, native=False)
    active: datetime | None = None
    last_step: datetime | None = None
    intents: list[Any] = []

    def before(event: Any) -> None:
        nonlocal active
        if event.category != "tick" or not start <= event.clock <= end:
            raise ValueError("event is outside the pure tick day")
        if active != event.clock:
            host.begin_clock(event.clock)
            active = event.clock
        host.reconcile(event.clock)

    def after_ticks(at: datetime) -> None:
        host.invoke(host.port.advance, until=at)
        host.reconcile(at)

    def step(at: datetime) -> None:
        nonlocal last_step
        host.validate_intents(intents, at)
        for intent in intents:
            host.submit_intent(intent, at)
            host.reconcile(at)
        intents.clear()
        host.invoke(host.port.step, at)
        last_step = at
        host.after_step(at)

    host.queue.drain(
        lambda event: intents.extend(host.on_tick(event)),
        step,
        until=end,
        before_event=before,
        after_ticks=after_ticks,
    )
    if last_step != end:
        host.begin_clock(end)
        host.reconcile(end)
        after_ticks(end)
        host.invoke(host.port.step, end)
    if final:
        host.finish(end)


def drive_tick_day(
    queue: Any,
    *,
    port: Any,
    start: datetime,
    end: datetime,
    final_window: bool,
    mark_for: Callable[
        [Any], tuple[str, float, datetime] | tuple[str, float, datetime, str | None] | None
    ],
    decide: Callable[[Any], Iterable[Any]],
    after_step: Callable[[datetime], None] | None = None,
    deadline_allowed: Callable[[datetime, datetime], bool] | None = None,
    deadline_supported: bool = False,
    advance_before_tick: bool = False,
    oms_auto: Any = None,
    record_auto: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Drive an admitted day; fail closed if the native scheduler is unavailable."""
    native_queue = _NativeQueue(queue)
    host = _NativeTickHost(
        queue,
        native_queue,
        port,
        mark_for,
        decide,
        after_step,
        deadline_allowed,
        deadline_supported,
        oms_auto,
        record_auto,
    )
    try:
        if type(final_window) is not bool or type(advance_before_tick) is not bool:
            raise ValueError("invalid tick day window")
        if (
            type(start) is datetime
            and type(end) is datetime
            and not advance_before_tick
            and not deadline_supported
            and oms_auto is None
        ):
            _drive_microsecond_queue(host, start, end, final_window)
        else:
            native_tick_driver()(native_queue, host, start, end, final_window, advance_before_tick)
    except BaseException:
        native_queue.abort()
        raise
    finally:
        native_queue.close()
