"""Restricted host-side callbacks for an explicitly selected intraday driver."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Any, NoReturn, cast

from joseph_api.execution import PhysicalOrder

from joseph_mini.oms import AdmissionResult, BatchRiskProjection


@dataclass(frozen=True, slots=True)
class IntradayVisibleFill:
    fill_id: str
    order_id: str
    timestamp: datetime
    visible_at: datetime
    trading_date: date | None
    symbol: str
    side: str
    offset: str
    price: float
    quantity: float
    fee: float | None


@dataclass(frozen=True, slots=True)
class IntradayVisibleSnapshot:
    account: BatchRiskProjection
    fills: tuple[IntradayVisibleFill, ...]


class IntradayReplayPort:
    """A time-ordered port that never exposes the gateway or its market source."""

    def __init__(
        self,
        *,
        start: datetime,
        end: datetime,
        final_window: bool,
        advance: Callable[[datetime], None],
        update_mark: Callable[[str, float, datetime, datetime], None],
        reconcile: Callable[[datetime], None],
        submit: Callable[[PhysicalOrder, datetime], AdmissionResult],
        step: Callable[[datetime], None],
        finish: Callable[[datetime], None],
        snapshot: Callable[[datetime], IntradayVisibleSnapshot],
    ) -> None:
        self._start = start
        self._end = end
        self._final_window = final_window
        self._advance = advance
        self._update_mark = update_mark
        self._reconcile = reconcile
        self._submit = submit
        self._step = step
        self._finish = finish
        self._snapshot = snapshot
        self._clock: datetime | None = None
        self._stepped: datetime | None = None
        self._advanced = False
        self._reconciled_after_advance = False
        self._event_ready = False
        self._mark_visible = False
        self._finished = False
        self._closed = False

    def _abort(self, reason: str) -> NoReturn:
        self._closed = True
        raise ValueError(reason)

    def _invoke(self, function: Callable[..., Any], *args: Any) -> Any:
        try:
            return function(*args)
        except BaseException:
            self._closed = True
            raise

    def _check(self, at: datetime, *, before_step: bool = False) -> None:
        if self._closed or self._finished or self._clock != at:
            self._abort("intraday clock is not active at this instant")
        if before_step and self._stepped == at:
            self._abort("intraday clock has already stepped")

    def begin_clock(self, at: datetime) -> None:
        if (
            self._closed
            or self._finished
            or not isinstance(at, datetime)
            or at.utcoffset() is None
            or at.tzinfo != self._start.tzinfo
            or not self._start <= at <= self._end
        ):
            self._abort("invalid intraday clock")
        if self._clock is not None and (at <= self._clock or self._stepped != self._clock):
            self._abort("previous intraday clock has not closed")
        self._clock = at
        self._advanced = False
        self._reconciled_after_advance = False
        self._event_ready = False
        self._mark_visible = False

    def advance(self, *, until: datetime) -> None:
        self._check(until, before_step=True)
        if self._advanced:
            self._abort("intraday clock is already advanced")
        self._invoke(self._advance, until)
        self._advanced = True

    def update_mark(
        self, symbol: str, price: float, *, source_time: datetime, at: datetime
    ) -> None:
        self._check(at, before_step=True)
        if self._advanced or not self._event_ready:
            self._abort("intraday mark requires reconciliation before its event")
        if (
            not isinstance(symbol, str)
            or not symbol
            or isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not isfinite(price)
            or price <= 0
        ):
            self._abort("invalid intraday mark")
        if (
            not isinstance(source_time, datetime)
            or source_time.utcoffset() is None
            or source_time.tzinfo != at.tzinfo
            or source_time > at
        ):
            self._abort("mark source time is after its visibility")
        self._invoke(self._update_mark, symbol, price, source_time, at)
        self._event_ready = False
        self._mark_visible = True

    def snapshot(self, at: datetime) -> IntradayVisibleSnapshot:
        """Return confirmed account facts after this event's mark and before advance."""
        self._check(at, before_step=True)
        if self._advanced or not self._mark_visible:
            self._abort("intraday snapshot requires a visible event mark")
        return cast(IntradayVisibleSnapshot, self._invoke(self._snapshot, at))

    def checkpoint_snapshot(self, at: datetime) -> IntradayVisibleSnapshot:
        """Host-only facts at the completed step, never a strategy decision view."""
        self._check(at)
        if self._stepped != at:
            self._abort("checkpoint requires a completed intraday step")
        return cast(IntradayVisibleSnapshot, self._invoke(self._snapshot, at))

    def reconcile(self, at: datetime) -> None:
        self._check(at)
        self._invoke(self._reconcile, at)
        if self._advanced:
            self._reconciled_after_advance = True
        else:
            self._event_ready = True
            self._mark_visible = False

    def submit(self, order: PhysicalOrder, *, at: datetime) -> AdmissionResult:
        self._check(at, before_step=True)
        if not self._advanced or not self._reconciled_after_advance:
            self._abort("intraday submission requires group-end reconciliation")
        if not isinstance(order, PhysicalOrder):
            self._abort("intraday submission requires a physical order")
        if order.as_of.utcoffset() is None or order.as_of.tzinfo != at.tzinfo or order.as_of > at:
            self._abort("order decision is after actual submission")
        result: AdmissionResult = self._invoke(self._submit, order, at)
        self._reconciled_after_advance = False
        return result

    def step(self, at: datetime) -> None:
        self._check(at, before_step=True)
        if not self._advanced or not self._reconciled_after_advance:
            self._abort("intraday step requires group-end reconciliation")
        self._invoke(self._step, at)
        self._stepped = at

    def finish(self, at: datetime) -> None:
        self._check(at)
        if not self._final_window or at != self._end or self._stepped != at:
            self._abort("window cannot finish before its last step")
        self._finished = True
        self._invoke(self._finish, at)
        self._invoke(self._reconcile, at)

    def close(self) -> None:
        if self._closed:
            raise ValueError("intraday driver failed")
        if not self._finished and (self._clock is None or self._clock < self._end):
            self.begin_clock(self._end)
            self.reconcile(self._end)
            self.advance(until=self._end)
            self.reconcile(self._end)
            self.step(self._end)
        if self._final_window and not self._finished:
            self.finish(self._end)
        if self._closed or self._clock != self._end or self._stepped != self._end:
            raise ValueError("intraday day did not reach its final step")
        if self._final_window != self._finished:
            raise ValueError("intraday window finalization does not match its declaration")
        self._closed = True
