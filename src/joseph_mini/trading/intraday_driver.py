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
    refusals: tuple[tuple[str, str], ...] = ()
    active_orders: tuple[tuple[Any, ...], ...] = ()
    cancellation_refusals: tuple[tuple[str, str], ...] = ()
    active_orders_available: bool = False
    margin_usage: Any = None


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
        cancel: Callable[[str, datetime], None] | None = None,
        advance_before: Callable[[datetime], None] | None = None,
        update_mark_exact: Callable[[str, float, datetime, datetime, str | None], None]
        | None = None,
        plan_auto: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        classify_auto_refusal: Callable[[str], str] | None = None,
        record_auto_refusal: Callable[[str, str], None] | None = None,
        reject_physical: Callable[[PhysicalOrder, str], AdmissionResult] | None = None,
        trading_day: date | None = None,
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
        self._cancel = cancel
        self._advance_before = advance_before
        self._plan_auto = plan_auto
        self._classify_auto_refusal = classify_auto_refusal
        self._record_auto_refusal = record_auto_refusal
        self._reject_physical = reject_physical
        self._trading_day = trading_day
        self._update_mark_exact = update_mark_exact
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

    def advance_before(self, before: datetime) -> None:
        """Advance the gateway strictly before a newly opened clock group."""
        self._check(before, before_step=True)
        if self._advanced or self._event_ready or self._advance_before is None:
            self._abort("intraday advance_before is unavailable")
        self._invoke(self._advance_before, before)

    def update_mark(
        self,
        symbol: str,
        price: float,
        *,
        source_time: datetime,
        at: datetime,
        exact: str | None = None,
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
        if exact is not None:
            if self._update_mark_exact is None:
                self._abort("exact intraday mark is unavailable")
            self._invoke(self._update_mark_exact, symbol, price, source_time, at, exact)
        else:
            self._invoke(self._update_mark, symbol, price, source_time, at)
        self._event_ready = False
        self._mark_visible = True

    def snapshot(self, at: datetime) -> IntradayVisibleSnapshot:
        """Return confirmed account facts after this event's mark and before advance."""
        self._check(at, before_step=True)
        if self._advanced or not self._mark_visible:
            self._abort("intraday snapshot requires a visible event mark")
        return cast(IntradayVisibleSnapshot, self._invoke(self._snapshot, at))

    def auto_trading_day(self, at: datetime) -> date:
        self._check(at, before_step=True)
        if (
            not self._advanced
            or not self._reconciled_after_advance
            or type(self._trading_day) is not date
        ):
            self._abort("automatic planning requires a trusted trading day")
        return self._trading_day

    def auto_snapshot(self, at: datetime) -> IntradayVisibleSnapshot:
        """Host-only, reconciled state used to plan an automatic intent at dispatch."""
        self._check(at, before_step=True)
        if not self._advanced or not self._reconciled_after_advance:
            self._abort("automatic planning requires group-end reconciliation")
        return cast(IntradayVisibleSnapshot, self._invoke(self._snapshot, at))

    def plan_automatic_offsets(self, request: dict[str, Any], *, at: datetime) -> dict[str, Any]:
        self._check(at, before_step=True)
        if not self._advanced or not self._reconciled_after_advance or self._plan_auto is None:
            self._abort("automatic offset planner is unavailable")
        return cast(dict[str, Any], self._invoke(self._plan_auto, request))

    def classify_automatic_refusal(self, reason: str, *, at: datetime) -> str:
        self._check(at, before_step=True)
        if (
            not self._advanced
            or not self._reconciled_after_advance
            or self._classify_auto_refusal is None
        ):
            self._abort("automatic refusal classification is unavailable")
        result = self._invoke(self._classify_auto_refusal, reason)
        if result not in ("risk_capacity", "other"):
            self._abort("invalid automatic refusal classification")
        return cast(str, result)

    def reject_physical(
        self, order: PhysicalOrder, reason: str, *, at: datetime
    ) -> AdmissionResult:
        self._check(at, before_step=True)
        if (
            not self._advanced
            or not self._reconciled_after_advance
            or self._reject_physical is None
        ):
            self._abort("physical limit refusal reporting is unavailable")
        return cast(AdmissionResult, self._invoke(self._reject_physical, order, reason))

    def record_auto_refusal(self, order_id: str, reason: str, *, at: datetime) -> None:
        self._check(at, before_step=True)
        if (
            not self._advanced
            or not self._reconciled_after_advance
            or self._record_auto_refusal is None
        ):
            self._abort("automatic refusal reporting is unavailable")
        self._invoke(self._record_auto_refusal, order_id, reason)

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

    def cancel(self, order_id: str, *, at: datetime) -> None:
        self._check(at, before_step=True)
        if not self._advanced or not self._reconciled_after_advance or self._cancel is None:
            self._abort("intraday cancellation requires group-end reconciliation and owner support")
        self._invoke(self._cancel, order_id, at)
        self._reconciled_after_advance = False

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
