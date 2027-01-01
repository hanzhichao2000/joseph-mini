"""Host-owned gateway session tracking and checked-send enforcement."""

import threading
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime
from typing import Any, cast
from uuid import uuid4

from joseph_api.execution import ExecutionReport, OrderCommand
from joseph_trading_gw import GatewaySession

from joseph_mini.oms.protocols import report_prefix_entry
from joseph_mini.trading.batch_account import MiniBatchAccountView, _ProjectionProgress
from joseph_mini.trading.day_context import FillAllocation
from joseph_mini.trading.frozen_fees import FrozenFeeBinding
from joseph_mini.trading.intraday_policy import check_risk_terms


class _OwnerSessionPort:
    """Stable, narrow owner capability; it does not forward host controls."""

    __slots__ = ("__cancel", "__reports", "__submit")

    def __init__(self, submit: Any, cancel: Any, reports: Any) -> None:
        object.__setattr__(self, "_OwnerSessionPort__submit", submit)
        object.__setattr__(self, "_OwnerSessionPort__cancel", cancel)
        object.__setattr__(self, "_OwnerSessionPort__reports", reports)

    def __getattribute__(self, name: str) -> Any:
        if name not in ("submit", "cancel", "reports", "__class__"):
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(name)

    def submit(self, command: OrderCommand) -> None:
        object.__getattribute__(self, "_OwnerSessionPort__submit")(command)

    def cancel(self, order_id: str) -> None:
        object.__getattribute__(self, "_OwnerSessionPort__cancel")(order_id)

    def reports(self) -> Iterator[ExecutionReport]:
        return cast(
            Iterator[ExecutionReport], object.__getattribute__(self, "_OwnerSessionPort__reports")()
        )


class _CountingSession:
    """The gateway session with a count of what was asked of it and of what it reported."""

    @property
    def _risk_failed(self) -> bool:
        return self.__risk_failed

    @_risk_failed.setter
    def _risk_failed(self, value: bool) -> None:
        self.__risk_failed = value
        if value and getattr(self, "_risk_view", None) is not None:
            self._refresh_projection()

    def __init__(self, session: GatewaySession) -> None:
        self._session = session
        self.owner_port = _OwnerSessionPort(self.submit, self.cancel, self.reports)
        self.calls = 0
        self.reports_seen = 0
        self.hold_until: datetime | None = None
        self._held: list[tuple[datetime, OrderCommand]] = []
        self._risk_owner: Any = None
        self._risk_required = False
        self._risk_failed = False
        self._risk_account_id: str | None = None
        self._reentry_count = 0
        self._sent_orders: set[str] = set()
        self._uncertain_orders: set[str] = set()
        self._uncertain_cancels: set[str] = set()
        self._cancel_requested: set[str] = set()
        self._risk_view: MiniBatchAccountView | None = None
        self._risk_thread: int | None = None
        self._risk_lock = threading.Lock()
        self._sending = False
        self._reconciling = False
        self._clock: datetime | None = None
        self._delivered: list[tuple[str, str]] = []
        self._reports_by_id: dict[str, ExecutionReport] = {}
        self._terminal_orders: set[str] = set()
        self._booked_prefix: tuple[tuple[str, str], ...] = ()
        self._booked_fills: set[str] = set()
        self._reported_fills: set[str] = set()
        self._booked_fill_order: tuple[str, ...] = ()
        self._validated_owner_fills: tuple[str, ...] | None = None
        self._validated_owner_prefix: tuple[tuple[str, str], ...] | None = None
        self._progress_known = False
        self.session_id = uuid4().hex
        self._checked_tick = False
        self._host_constructed_checked = False
        self._advanced_clock: datetime | None = None
        self._checked_finished = False
        self._risk_terms: Mapping[str, Any] | None = None
        self._fee_binding: FrozenFeeBinding | None = None
        self._checked_gateway_id: str | None = None
        self._cancel_intent: tuple[str, datetime] | None = None
        self._cancel_intent_sent = False
        self._cancel_intent_attempted = False
        self._intent_command: OrderCommand | None = None
        self._intent_at: datetime | None = None
        self._intent_attempted = False
        self._intent_sent = False
        self._used_checked_intents: set[str] = set()
        self._report_drains = 0
        self._report_scope = False
        self._active_report_token: object | None = None

    def begin_checked_cancel(self, order_id: str, at: datetime) -> None:
        self._check_thread()
        if (
            not self._checked_tick
            or self._risk_failed
            or self._cancel_intent is not None
            or self._intent_command is not None
            or self._clock != at
            or self._advanced_clock != at
        ):
            raise ValueError("checked cancellation intent is unavailable")
        self._cancel_intent = (order_id, at)
        self._cancel_intent_sent = False
        self._cancel_intent_attempted = False

    def end_checked_cancel(self) -> bool:
        sent = self._cancel_intent_sent
        self._cancel_intent = None
        self._cancel_intent_sent = False
        self._cancel_intent_attempted = False
        return sent

    def begin_checked_intent(self, command: OrderCommand, at: datetime) -> None:
        self._check_thread()
        if (
            not self._checked_tick
            or self._intent_command is not None
            or self._cancel_intent is not None
            or self._risk_failed
        ):
            raise ValueError("checked physical intent is unavailable")
        if command.order_id in self._used_checked_intents:
            self._risk_failed = True
            raise ValueError("checked physical order identity is already used")
        self._used_checked_intents.add(command.order_id)
        self._intent_command = command.model_copy(deep=True)
        self._intent_at = at
        self._intent_attempted = False
        self._intent_sent = False

    def end_checked_intent(self) -> tuple[bool, bool]:
        result = self._intent_attempted, self._intent_sent
        self._intent_command = None
        self._intent_at = None
        self._intent_attempted = False
        self._intent_sent = False
        return result

    def _check_checked_intent(self, command: OrderCommand, at: datetime) -> None:
        if not self._checked_tick:
            return
        if (
            self._intent_command is None
            or command != self._intent_command
            or at != self._intent_at
            or self._intent_attempted
            or self.hold_until is not None
        ):
            self._risk_failed = True
            raise ValueError("physical command does not match the authorized intent")

    def bind_risk(self, owner: Any, view: MiniBatchAccountView) -> None:
        declared = getattr(owner, "coherent_risk", False)
        if not isinstance(declared, bool):
            raise TypeError("coherent risk declaration must be boolean")
        if not declared:
            return
        if self._risk_failed:
            raise ValueError("checked gateway session has failed")
        if self._checked_tick and self._checked_finished:
            raise ValueError("checked tick session is already finished")
        names = ("reconcile_reports", "report_progress", "dispatch_guard")
        supported = tuple(callable(getattr(owner, name, None)) for name in names)
        if not all(supported):
            raise ValueError("incomplete coherent risk owner capability")
        if not isinstance(view._account_id, str) or not view._account_id.strip():
            raise ValueError("coherent risk requires an account identity")
        if self._risk_account_id is not None and self._risk_account_id != view._account_id:
            raise ValueError("coherent session cannot change account identity")
        if not self._risk_required and (self.calls or self.reports_seen):
            raise ValueError("coherent risk cannot bind after untracked gateway activity")
        if self._checked_tick and not self._risk_required and not self._host_constructed_checked:
            raise ValueError("checked session freshness was not established by the host")
        fresh = not self._risk_required
        self._risk_owner = owner
        self._risk_account_id = view._account_id
        self._risk_required = True
        self._risk_view = view
        self._risk_thread = threading.get_ident()
        self._progress_known = False
        self._refresh_projection()
        if self._checked_tick:
            if self._risk_terms is None or self._risk_terms["account_id"] != view._account_id:
                self._risk_failed = True
                raise ValueError("checked tick requires bound coherent risk terms")
            confirm = getattr(owner, "bind_risk_session", None)
            self._reconciling = True
            try:
                confirmed = callable(confirm) and confirm(self.session_id, fresh=fresh) is True
            finally:
                self._reconciling = False
            if not confirmed:
                self._risk_failed = True
                raise ValueError("owner did not confirm coherent session identity")

    def unbind_risk(self) -> None:
        if self._risk_view is not None:
            self._risk_view._active = False
        self._risk_owner = None
        self._risk_view = None
        self._risk_thread = None

    def _check_thread(self) -> None:
        if threading.get_ident() != self._risk_thread or self._sending:
            self._reentry_count += 1
            self._risk_failed = True
            raise ValueError("cross-thread or reentrant gateway operation")

    def _verified_progress(self) -> tuple[tuple[str, str], ...]:
        self._check_thread()
        prefix, fills = self._owner_progress()
        if (
            not self._progress_known
            or not isinstance(prefix, tuple)
            or not isinstance(fills, tuple)
            or len(self._delivered) != len(self._booked_prefix)
            or not self._prefix_matches(prefix, self._booked_prefix)
        ):
            raise ValueError("owner report progress is not synchronized")
        if not self._fills_match(fills, self._booked_fills):
            raise ValueError("host report progress is not synchronized")
        return self._booked_prefix

    def _fills_match(self, reported: tuple[str, ...], booked: set[str]) -> bool:
        if reported is self._validated_owner_fills and booked is self._booked_fills:
            return True
        identities = set(reported)
        return len(identities) == len(reported) and identities == booked

    def _prefix_matches(
        self, reported: tuple[tuple[str, str], ...], delivered: tuple[tuple[str, str], ...]
    ) -> bool:
        return (
            reported is self._validated_owner_prefix and delivered is self._booked_prefix
        ) or reported == delivered

    def _owner_progress(self) -> Any:
        if self._reconciling:
            raise ValueError("reentrant owner progress")
        self._reconciling = True
        try:
            return self._risk_owner.report_progress()
        finally:
            self._reconciling = False

    def projection_watermark(self) -> tuple[tuple[str, str], ...] | None:
        if (
            self._risk_failed
            or not self._progress_known
            or len(self._delivered) != len(self._booked_prefix)
        ):
            return None
        return self._booked_prefix

    def _refresh_projection(self) -> None:
        if self._risk_view is not None:
            fee = self._fee_binding
            self._risk_view._progress = _ProjectionProgress(
                session_id=self.session_id,
                thread_id=self._risk_thread,
                checked_tick=self._checked_tick,
                booked_fill_ids=self._booked_fill_order,
                watermark=self.projection_watermark(),
                fee_revision=fee.revision if fee is not None else None,
                fee_window_start=fee.window_start if fee is not None else None,
                fee_window_end=fee.window_end if fee is not None else None,
            )

    def verify_checked_fees(self, at: datetime) -> None:
        if not self._checked_tick:
            return
        if self._risk_failed or self._fee_binding is None or self._risk_view is None:
            self._risk_failed = True
            raise ValueError("checked frozen fees are unavailable")
        try:
            self._fee_binding.verify(at)
            context = self._risk_view._context
            if not self._fee_binding.uses(context.cost_inputs):
                raise ValueError("checked fee source identity changed")
            records = {}
            for symbol in context.multipliers:
                record = context.cost_inputs.cost(symbol, context.trading_date, at)
                self._fee_binding.verify_record(symbol, context.trading_date, at, record)
                context.check_multiplier(symbol, context.trading_date, record.multiplier)
                records[symbol] = record
            if self._risk_failed:
                raise ValueError("checked gateway session has failed")
            context.checked_costs = records
        except BaseException:
            self._risk_failed = True
            raise

    def _send(self, command: OrderCommand, at: datetime) -> None:
        if self._risk_owner is None:
            if self._risk_required or self._checked_tick:
                raise ValueError("coherent risk binding is inactive")
            self._session.submit(command)
            return
        if self._risk_failed:
            raise ValueError("checked gateway session has failed")
        handoff_started = False
        try:
            self._check_thread()
            if self._reconciling:
                raise ValueError("report reconciliation cannot submit")
            with self._risk_lock:
                self._verified_progress()
                if self._checked_tick and (self._checked_finished or self._advanced_clock != at):
                    raise ValueError("checked session is not advanced to send clock")
                self._sending = True
                try:
                    self.verify_checked_fees(at)
                    with self._risk_owner.dispatch_guard((command,), at=at, linked_kwargs=None):
                        if self._risk_failed:
                            raise ValueError("checked gateway session has failed")
                        try:
                            if self._checked_tick:
                                if self._checked_finished or self._advanced_clock != at:
                                    raise ValueError(
                                        "checked session is not advanced to send clock"
                                    )
                                self._check_checked_intent(command, at)
                                self.verify_checked_fees(at)
                                check_risk_terms(
                                    self._risk_terms,
                                    account_id=self._risk_account_id,
                                    command=command,
                                    at=at,
                                )
                                self._intent_attempted = True
                                handoff_started = True
                                self._session.submit(command, submitted_at=at)  # type: ignore[call-arg]
                                self.verify_checked_fees(at)
                                self._intent_sent = True
                            else:
                                handoff_started = True
                                self._session.submit(command)
                        except BaseException:
                            self._risk_failed = True
                            raise
                        self._sent_orders.add(command.order_id)
                        if self._risk_failed:
                            raise ValueError("checked gateway session has failed")
                    if self._risk_failed:
                        raise ValueError("checked gateway session has failed")
                finally:
                    self._sending = False
        except BaseException:
            if handoff_started:
                self._uncertain_orders.add(command.order_id)
            self._risk_failed = True
            raise

    def acknowledge(self, fills: Sequence[ExecutionReport]) -> None:
        if self._risk_owner is None:
            return
        if self._risk_failed:
            raise ValueError("checked gateway session has failed")
        self._check_thread()
        prefix, applied = self._owner_progress()
        # The delivery list only appends. A previously acknowledged prefix stays
        # valid until the next delivery, even across a day's account rebinding.
        delivered = (
            self._booked_prefix
            if len(self._delivered) == len(self._booked_prefix)
            else tuple(self._delivered)
        )
        if (
            not isinstance(prefix, tuple)
            or not isinstance(applied, tuple)
            or not self._prefix_matches(prefix, delivered)
        ):
            raise ValueError("owner report progress is not synchronized")
        if any(self._reports_by_id.get(report.report_id) != report for report in fills):
            raise ValueError("owner returned an undelivered or conflicting fill")
        booked = self._booked_fills
        if fills:
            booked = booked | {report.report_id for report in fills}
        if (
            (not self._progress_known or bool(fills)) and booked != self._reported_fills
        ) or not self._fills_match(applied, booked):
            raise ValueError("owner and host fill identities differ")
        if booked is not self._booked_fills:
            self._booked_fill_order = tuple(sorted(booked))
        self._booked_fills = booked
        self._validated_owner_fills = applied if type(applied) is tuple else None
        self._booked_prefix = delivered
        self._validated_owner_prefix = prefix if type(prefix) is tuple else None
        self._progress_known = True
        self._refresh_projection()

    def submit(self, command: OrderCommand) -> None:
        if self._cancel_intent is not None:
            self._risk_failed = True
            raise ValueError("submission during checked cancellation")
        if self._risk_failed:
            raise ValueError("checked gateway session has failed")
        if (self._risk_required or self._checked_tick) and self._risk_owner is None:
            raise ValueError("coherent risk binding is inactive")
        if self._risk_owner is not None:
            self._check_thread()
            if self._reconciling:
                raise ValueError("report reconciliation cannot submit")
            self._check_checked_intent(command, self._clock or command.as_of)
            self._verified_progress()
            if (
                command.order_id in self._sent_orders
                or command.order_id in self._uncertain_orders
                or any(item[1].order_id == command.order_id for item in self._held)
            ):
                raise ValueError("physical order identity is already used")
        self.calls += 1
        if self.hold_until is not None:
            # Admitted now, handed to the gateway only once ``release`` is reached.
            self._held.append((self.hold_until, command))
            return
        self._send(command, self._clock or command.as_of)

    def submit_linked_open(self, sell: OrderCommand, buy: OrderCommand, **kwargs: Any) -> None:
        if self._risk_required or self._checked_tick:
            if self._risk_owner is not None:
                self._check_thread()
            raise ValueError("linked orders are unsupported by coherent risk")
        if self.hold_until is not None:
            raise ValueError("a linked pair cannot be deferred")
        self.calls += 2
        submit_pair = getattr(self._session, "submit_linked_open", None)
        if not callable(submit_pair):
            raise TypeError("missing linked gateway")
        submit_pair(sell, buy, **kwargs)

    def cancel(self, order_id: str) -> None:
        if self._cancel_intent is not None:
            if self._cancel_intent != (order_id, self._clock) or self._cancel_intent_attempted:
                self._risk_failed = True
                raise ValueError("cancellation does not match checked intent")
            self._cancel_intent_attempted = True
        if self._checked_tick and self._risk_owner is None:
            raise ValueError("coherent risk binding is inactive")
        if self._risk_owner is not None:
            self._check_thread()
            if self._reconciling:
                raise ValueError("report reconciliation cannot cancel")
        if self._risk_required and any(item[1].order_id == order_id for item in self._held):
            raise ValueError("cannot cancel an unsent held order")
        if self._risk_required:
            if order_id not in self._sent_orders | self._uncertain_orders:
                raise ValueError("cannot cancel an unknown order")
            if order_id in self._uncertain_cancels:
                raise ValueError("previous cancellation outcome is unknown")
            if order_id in self._cancel_requested:
                raise ValueError("cancellation was already requested")
        if self._checked_tick and (
            self._checked_finished
            or self._advanced_clock is None
            or self._advanced_clock != self._clock
        ):
            raise ValueError("checked session is not advanced to cancel clock")
        self.calls += 1
        for item in [item for item in self._held if item[1].order_id == order_id]:
            self._held.remove(item)
            self._session.submit(item[1])
        try:
            if self._risk_owner is None:
                self._session.cancel(order_id)
            else:
                with self._risk_lock:
                    reentries = self._reentry_count
                    self._sending = True
                    try:
                        self._session.cancel(order_id)
                        if self._reentry_count != reentries:
                            raise ValueError("reentrant gateway cancellation")
                    finally:
                        self._sending = False
            if self._cancel_intent is not None:
                self._cancel_intent_sent = True
            if self._risk_required:
                self._cancel_requested.add(order_id)
        except BaseException:
            if self._risk_required:
                self._uncertain_cancels.add(order_id)
                self._risk_failed = True
            raise

    def due(self, at: datetime) -> list[OrderCommand]:
        """Remove and return the held commands due at ``at``."""
        if self._risk_required and self._risk_owner is None:
            raise ValueError("coherent risk binding is inactive")
        if self._risk_owner is not None:
            self._check_thread()
        due = [command for until, command in self._held if until <= at]
        if self._risk_owner is None:
            self._held = [item for item in self._held if item[0] > at]
        return due

    def hand_over(self, command: OrderCommand, *, at: datetime | None = None) -> None:
        if self._risk_owner is not None:
            held = next((item for item in self._held if item[1] is command), None)
            if held is None:
                raise ValueError("order was not held by this session")
            if at is None or at < held[0]:
                raise ValueError("held order is not due")
        self._send(command, at or command.as_of)
        if self._risk_owner is not None:
            self._held = [item for item in self._held if item[1] is not command]

    def release(self, *, at: datetime | None = None) -> None:
        """Hand over every command still held."""
        if self._risk_required and self._risk_owner is None:
            raise ValueError("coherent risk binding is inactive")
        if self._risk_owner is not None:
            self._check_thread()
            if at is None:
                raise ValueError("coherent release requires the actual clock")
            for _, command in tuple(self._held):
                self.hand_over(command, at=at)
            return
        held, self._held = self._held, []
        for _, command in held:
            self._session.submit(command)

    def bind_fill_economics(self, resolver: FillAllocation | None) -> bool:
        if self._risk_owner is not None:
            self._check_thread()
        bind = getattr(self._session, "bind_fill_economics", None)
        return bool(bind and bind(resolver))

    def supports_purchase_budget(self) -> bool:
        if self._risk_owner is not None:
            self._check_thread()
        check = getattr(self._session, "supports_purchase_budget", None)
        return bool(callable(check) and check() is True)

    def supports_purchase_review(self) -> bool:
        if self._risk_owner is not None:
            self._check_thread()
        check = getattr(self._session, "supports_purchase_review", None)
        return bool(callable(check) and check() is True)

    def estimate_execution_price(self, *, side: str, price: float) -> float:
        if self._risk_owner is not None:
            self._check_thread()
        estimator = getattr(self._session, "estimate_execution_price", None)
        return price if estimator is None else float(estimator(side=side, price=price))

    def estimate_opening_fee(
        self, *, symbol: str, trading_day: date, at: datetime, price: float, quantity: float
    ) -> float | None:
        if self._risk_owner is not None:
            self._check_thread()
        estimator = getattr(self._session, "estimate_opening_fee", None)
        if estimator is None:
            return None
        result = estimator(
            symbol=symbol, trading_day=trading_day, at=at, price=price, quantity=quantity
        )
        return float(result) if result is not None else None

    def snapshot_estimates(
        self, *, symbols: frozenset[str], trading_day: date, at: datetime
    ) -> Any:
        if self._risk_owner is not None:
            self._check_thread()
        snapshot = getattr(self._session, "snapshot_estimates", None)
        if callable(snapshot):
            return snapshot(symbols=symbols, trading_day=trading_day, at=at)
        if callable(getattr(self._session, "estimate_execution_price", None)) or callable(
            getattr(self._session, "estimate_opening_fee", None)
        ):
            raise TypeError("the gateway session does not provide estimation snapshots")
        return None

    def begin_report_reconcile(self) -> None:
        if not self._checked_tick:
            return
        if self._report_scope or self._active_report_token is not None or self._risk_failed:
            self._risk_failed = True
            raise ValueError("checked report reconciliation is already active or failed")
        self._report_scope = True

    def end_report_reconcile(self, previous_drains: int, *, failed: bool = False) -> None:
        if not self._checked_tick:
            return
        incomplete = self._active_report_token is not None or self._report_drains == previous_drains
        self._report_scope = False
        self._active_report_token = None
        if failed or incomplete or self._risk_failed:
            prior_failure = self._risk_failed
            self._risk_failed = True
            if not failed:
                if prior_failure:
                    raise ValueError("checked gateway session has failed")
                raise ValueError("checked report stream was not fully drained")

    def reports(self) -> Iterator[ExecutionReport]:
        if not self._checked_tick:
            return self._iter_reports()
        if not self._report_scope or self._active_report_token is not None or self._risk_failed:
            self._risk_failed = True
            raise ValueError("checked report stream is outside reconciliation or overlaps")
        token = object()
        self._active_report_token = token
        return self._scoped_reports(token)

    def _scoped_reports(self, token: object) -> Iterator[ExecutionReport]:
        complete = False
        try:
            if not self._report_scope or self._active_report_token is not token:
                raise ValueError("checked report stream expired")
            for report in self._iter_reports():
                if not self._report_scope or self._active_report_token is not token:
                    raise ValueError("checked report stream expired")
                yield report
            if not self._report_scope or self._active_report_token is not token:
                raise ValueError("checked report stream expired")
            complete = True
            self._report_drains += 1
        finally:
            if self._active_report_token is token:
                self._active_report_token = None
            if not complete:
                self._risk_failed = True

    def _iter_reports(self) -> Iterator[ExecutionReport]:
        if (self._risk_required or self._checked_tick) and self._risk_owner is None:
            raise ValueError("coherent risk binding is inactive")
        if self._risk_owner is not None:
            self._check_thread()
        try:
            for report in self._session.reports():
                self.reports_seen += 1
                if self._checked_tick and self._fee_binding is not None:
                    clock = report.venue_clock
                    fee = self._fee_binding
                    if (
                        not isinstance(clock, datetime)
                        or clock.utcoffset() is None
                        or clock.tzinfo != fee.checked_start.tzinfo
                        or self._clock is None
                        or not fee.checked_start <= clock <= min(self._clock, fee.checked_end)
                        or report.gateway_id != self._checked_gateway_id
                        or report.order_id not in self._sent_orders
                    ):
                        raise ValueError("checked report identity or clock is outside its window")
                if self._risk_owner is not None:
                    self._check_thread()
                    previous = self._reports_by_id.get(report.report_id)
                    if previous is not None and previous != report:
                        self._risk_failed = True
                        raise ValueError("conflicting report identity")
                    if previous is None and report.order_id in self._terminal_orders:
                        if report.kind == "fill":
                            self._risk_failed = True
                            raise ValueError("new fill after terminal cancellation")
                        if report.kind in ("cancel", "reject"):
                            self._risk_failed = True
                            raise ValueError("conflicting terminal report")
                    if previous is None and report.kind in ("cancel", "reject"):
                        self._terminal_orders.add(report.order_id)
                    if previous is None and report.kind == "fill":
                        self._reported_fills.add(report.report_id)
                    self._reports_by_id[report.report_id] = report
                    self._delivered.append(report_prefix_entry(report))
                    self._progress_known = False
                    self._refresh_projection()
                yield report
        except BaseException:
            if self._risk_required or self._checked_tick:
                self._risk_failed = True
            raise

    def advance_checked(self, at: datetime) -> None:
        if not self._checked_tick or self._checked_finished:
            raise ValueError("checked tick session is not active")
        self._check_thread()
        if self._advanced_clock is not None and at <= self._advanced_clock:
            raise ValueError("checked tick clock must advance")
        try:
            self.verify_checked_fees(at)
            self._session.advance(until=at)  # type: ignore[attr-defined]
            self.verify_checked_fees(at)
        except BaseException:
            self._risk_failed = True
            raise
        self._advanced_clock = at
        self._clock = at

    def advance_before_checked(self, before: datetime) -> None:
        """Release strictly earlier gateway events before the next Tick decision."""
        if not self._checked_tick or self._checked_finished:
            raise ValueError("checked tick session is not active")
        self._check_thread()
        try:
            self.verify_checked_fees(before)
            advance_before = getattr(self._session, "advance_before", None)
            if not callable(advance_before):
                raise TypeError("checked session lacks advance_before")
            advance_before(before=before)
            self.verify_checked_fees(before)
        except BaseException:
            self._risk_failed = True
            raise

    def finish_checked(self, at: datetime) -> None:
        if not self._checked_tick or self._checked_finished or self._advanced_clock != at:
            raise ValueError("checked session is not advanced to window end")
        self._check_thread()
        try:
            self.verify_checked_fees(at)
            self._session.finish()  # type: ignore[attr-defined]
            self.verify_checked_fees(at)
        except BaseException:
            self._risk_failed = True
            raise
        self._checked_finished = True
