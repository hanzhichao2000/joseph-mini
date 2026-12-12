from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, cast

from joseph_api.execution import ExecutionReport, LogicalOrder, OrderBookSnapshot, PhysicalOrder

from joseph_mini.oms import OrderOwnerError
from joseph_mini.oms.protocols import (
    AdmissionResult,
    CheckedSessionPort,
    LogicalOrderStatus,
    LogicalOrderSummary,
    OrderOwnerAction,
    PhysicalRefusal,
    PlanningPort,
    PlanningState,
    RemainderRecord,
    StepResult,
)


@dataclass(frozen=True)
class _Logical:
    order: LogicalOrder
    abandoned: float = 0
    reason: str | None = None


@dataclass(frozen=True)
class _Physical:
    order: PhysicalOrder
    filled: float = 0
    value: float = 0
    terminal: str | None = None
    cancel_reason: str | None = None
    reports: tuple[ExecutionReport, ...] = ()

    @property
    def remaining(self) -> float:
        return self.order.quantity - self.filled if self.terminal is None else 0


class MiniReferenceOrderOwner:
    owner_id = "mini-reference"
    features = ("bar",)
    admitted_gateways = ("gw-bar",)

    def __init__(
        self,
        *,
        session: CheckedSessionPort,
        planner: PlanningPort | None = None,
        policy: Mapping[str, Any] | None = None,
    ) -> None:
        self.session = session
        self.planner = planner
        self.policy = dict(policy or {})
        self.positions: dict[str, dict[str, float]] = {
            symbol: dict(position)
            for symbol, position in self.policy.get("initial_positions", {}).items()
        }
        self.marks: dict[str, float] = {}
        self.logical: dict[str, _Logical] = {}
        self.physical: dict[str, _Physical] = {}
        self.reports: dict[str, ExecutionReport] = {}

    @staticmethod
    def _side(order: PhysicalOrder) -> str:
        return "long" if (order.side == "BUY") == (order.offset == "OPEN") else "short"

    def _positions(
        self, include_closes: bool = True, excluded: set[str] | None = None
    ) -> dict[str, dict[str, float]]:
        positions = {symbol: dict(position) for symbol, position in self.positions.items()}
        for item in self.physical.values():
            order = item.order
            if (excluded and order.order_id in excluded) or not item.remaining:
                continue
            if order.offset != "OPEN" and not include_closes:
                continue
            pos = positions.setdefault(order.symbol, {"long": 0.0, "short": 0.0})
            side = self._side(order)
            pos[side] = pos.get(side, 0.0) + item.remaining * (1 if order.offset == "OPEN" else -1)
        return positions

    def _margin(self, positions: Mapping[str, Mapping[str, float]]) -> float:
        total = 0.0
        for symbol, pos in positions.items():
            per_lot = self.policy.get("margin_per_lot")
            if per_lot is None:
                if "margin_rate" in self.policy:
                    per_lot = (
                        self.policy["margin_rate"]
                        * self.policy.get("multiplier", 1.0)
                        * self.marks.get(symbol, 0.0)
                    )
                else:
                    per_lot = 144000.0
            long = pos.get("long", 0.0) * per_lot
            short = pos.get("short", 0.0) * per_lot
            total += (
                long + short
                if self.policy.get("margin_basis", "larger_side") == "sum_both_sides"
                else max(long, short)
            )
        return total

    def snapshot(self) -> OrderBookSnapshot:
        estimated = self._positions()
        rows = []
        for symbol in sorted(set(self.positions) | set(estimated)):
            current = self.positions.get(symbol, {})
            future = estimated.get(symbol, {})
            rows.append(
                {
                    "symbol": symbol,
                    "current_long": current.get("long", 0),
                    "current_short": current.get("short", 0),
                    "estimated_long": future.get("long", 0),
                    "estimated_short": future.get("short", 0),
                }
            )
        return OrderBookSnapshot.model_validate(
            {
                "positions": rows,
                "margins": [
                    {
                        "account_id": self.policy.get("account_id", "acct-1"),
                        "margin_current": self._margin(self.positions),
                        "margin_max": self._margin(self._positions(False)),
                    }
                ],
            }
        )

    def _state(self, lid: str) -> PlanningState:
        logical = self.logical[lid]
        items = [item for item in self.physical.values() if item.order.logical_order_id == lid]
        filled = sum(item.filled for item in items)
        return PlanningState(
            lid,
            logical.order.quantity,
            filled,
            logical.order.quantity - filled - logical.abandoned,
            tuple(item.order for item in items if item.remaining),
            tuple(report for item in items for report in item.reports),
        )

    def _admit(self, orders: tuple[PhysicalOrder, ...]) -> AdmissionResult:
        ids = set(self.physical)
        proposed: dict[str, float] = {}
        reason = None
        for order in orders:
            lid = order.logical_order_id
            if lid is not None and lid not in self.logical:
                reason = f"physical {order.order_id}: unknown logical order {lid}"
                break
            if order.order_id in ids:
                reason = f"duplicate physical order {order.order_id}"
                break
            ids.add(order.order_id)
            if lid is not None:
                proposed[lid] = proposed.get(lid, 0) + order.quantity
                inflight = sum(
                    item.remaining
                    for item in self.physical.values()
                    if item.order.logical_order_id == lid
                )
                if (
                    self._state(lid).filled_quantity + inflight + proposed[lid]
                    > self.logical[lid].order.quantity - self.logical[lid].abandoned + 1e-9
                ):
                    reason = f"logical order {lid} allowance exceeded"
                    break
        if reason:
            return AdmissionResult(
                refused=tuple(PhysicalRefusal(o.order_id, reason) for o in orders)
            )
        admitted: list[PhysicalOrder] = []
        refused: list[PhysicalRefusal] = []
        for order in orders:
            side = self._side(order)
            if order.offset != "OPEN":
                held = self.positions.get(order.symbol, {}).get(side, 0.0)
                reserved = sum(
                    item.remaining
                    for item in self.physical.values()
                    if item.order.symbol == order.symbol
                    and item.order.offset != "OPEN"
                    and self._side(item.order) == side
                )
                if order.quantity > held - reserved:
                    refused.append(
                        PhysicalRefusal(
                            order.order_id,
                            f"available-to-close {held - reserved}, held lots {held}",
                        )
                    )
                    continue
            else:
                before = self._margin(self._positions(False))
                positions = self._positions(False)
                pos = positions.setdefault(order.symbol, {"long": 0.0, "short": 0.0})
                pos[side] = pos.get(side, 0.0) + order.quantity
                required = (
                    self._margin(positions)
                    - before
                    + self.policy.get("opening_fee_per_lot", 0.0) * order.quantity
                )
                available = self.policy.get("available_cash", 2000000.0) - before
                if required > available + 1e-9:
                    refused.append(
                        PhysicalRefusal(
                            order.order_id,
                            f"required margin {required}, available margin {available}",
                        )
                    )
                    continue
            self.session.submit(order.as_command())
            self.physical[order.order_id] = _Physical(order)
            admitted.append(order)
        return AdmissionResult(tuple(admitted), tuple(refused))

    def submit_logical(
        self, order: LogicalOrder, *, marks: Mapping[str, float], at: datetime
    ) -> AdmissionResult:
        if order.order_id in self.logical:
            raise OrderOwnerError(f"duplicate logical order {order.order_id}")
        self.marks.update(marks)
        self.logical[order.order_id] = _Logical(order)
        if self.planner is None:
            return AdmissionResult()
        plan = self.planner.plan(
            order, trigger="decision", at=at, state=self._state(order.order_id), remainder=None
        )
        if plan.next_wakeup is not None:
            raise OrderOwnerError("stepping is unsupported")
        result = self._admit(plan.orders)
        if result.refused:
            self.logical[order.order_id] = replace(
                self.logical[order.order_id], reason=result.refused[0].reason
            )
        return result

    def submit_physical(
        self, order: PhysicalOrder, *, marks: Mapping[str, float], at: datetime
    ) -> AdmissionResult:
        self.marks.update(marks)
        return self._admit((order,))

    def cancel_order(self, order_id: str, *, reason: str, at: datetime) -> None:
        item = self.physical[order_id]
        if item.terminal is None and item.cancel_reason is None:
            self.session.cancel(order_id)
            self.physical[order_id] = replace(item, cancel_reason=reason)

    def step(
        self, *, at: datetime, marks: Mapping[str, float], window_end: bool = False
    ) -> StepResult:
        actions: list[OrderOwnerAction] = []
        remainders: list[RemainderRecord] = []
        fills: list[ExecutionReport] = []
        before = self.checkpoint()
        try:
            for report in self.session.reports():
                if report.order_id not in self.physical:
                    raise OrderOwnerError(f"unknown order {report.order_id}")
                if report.report_id in self.reports:
                    if self.reports[report.report_id] != report:
                        raise OrderOwnerError(f"conflicting report {report.report_id}")
                    continue
                item = self.physical[report.order_id]
                if report.kind == "fill":
                    if (
                        item.terminal is not None
                        or report.quantity is None
                        or report.quantity > item.remaining + 1e-9
                    ):
                        raise OrderOwnerError(f"invalid fill for {report.order_id}")
                    qty = report.quantity
                    item = replace(
                        item, filled=item.filled + qty, value=item.value + qty * (report.price or 0)
                    )
                    pos = self.positions.setdefault(item.order.symbol, {"long": 0.0, "short": 0.0})
                    side = self._side(item.order)
                    pos[side] = pos.get(side, 0.0) + qty * (
                        1 if item.order.offset == "OPEN" else -1
                    )
                    fills.append(report)
                elif report.kind in ("cancel", "reject"):
                    if item.terminal is not None:
                        raise OrderOwnerError(f"conflicting terminal report for {report.order_id}")
                    unfilled = item.remaining
                    item = replace(item, terminal=report.kind)
                    lid = item.order.logical_order_id
                    if lid is not None and unfilled:
                        logical = self.logical[lid]
                        self.logical[lid] = replace(logical, abandoned=logical.abandoned + unfilled)
                        remainders.append(
                            RemainderRecord(
                                lid,
                                item.order.order_id,
                                unfilled,
                                0,
                                unfilled,
                                item.cancel_reason or report.kind,
                            )
                        )
                self.physical[report.order_id] = replace(item, reports=(*item.reports, report))
                self.reports[report.report_id] = report
        except Exception:
            self.restore(before)
            raise
        self.marks.update(marks)

        def request(
            item: _Physical,
            reason: str,
            required: float | None = None,
            available: float | None = None,
        ) -> None:
            self.cancel_order(item.order.order_id, reason=reason, at=at)
            lid = item.order.logical_order_id
            decision = (
                self.logical[lid].order.decision_id
                if lid is not None and lid in self.logical
                else None
            )
            actions.append(
                OrderOwnerAction(
                    at.date(),
                    at,
                    item.order.order_id,
                    decision,
                    "cancel",
                    reason,
                    required,
                    available,
                )
            )

        if window_end:
            for lid, logical in self.logical.items():
                self.logical[lid] = replace(logical, reason="window end")
            for item in list(self.physical.values()):
                if item.remaining and item.cancel_reason is None:
                    request(item, "window end")
        else:
            required = self._margin(self._positions(False))
            available = self.policy.get("available_cash", 2000000.0)
            if required > available:
                items = list(self.physical.values())
                indexed = list(enumerate(items))
                indexed.sort(
                    key=lambda pair: (
                        self.logical[pair[1].order.logical_order_id].order.as_of
                        if pair[1].order.logical_order_id in self.logical
                        else pair[1].order.as_of,
                        pair[0],
                    ),
                    reverse=True,
                )
                excluded = {item.order.order_id for item in items if item.cancel_reason is not None}
                for _, item in indexed:
                    if self._margin(self._positions(False, excluded)) <= available:
                        break
                    if (
                        item.remaining
                        and item.order.offset == "OPEN"
                        and item.cancel_reason is None
                    ):
                        lid = item.order.logical_order_id
                        if lid is not None and lid in self.logical:
                            self.logical[lid] = replace(self.logical[lid], reason="risk re-check")
                        request(item, "risk re-check", required, available)
                        excluded.add(item.order.order_id)
        return StepResult(tuple(actions), tuple(remainders), tuple(fills), self.snapshot())

    def logical_status(self, logical_order_id: str) -> LogicalOrderSummary:
        logical = self.logical[logical_order_id]
        items = [
            item
            for item in self.physical.values()
            if item.order.logical_order_id == logical_order_id
        ]
        filled = sum(item.filled for item in items)
        inflight = sum(item.remaining for item in items)
        status: LogicalOrderStatus
        if filled >= logical.order.quantity:
            status = "FILLED"
        elif filled > 0 and inflight:
            status = "PARTIAL"
        elif inflight and any(
            report.kind in ("placed", "fill") for item in items for report in item.reports
        ):
            status = "ACCEPTED"
        elif inflight:
            status = "PENDING"
        elif items and (
            filled > 0
            or any(
                item.terminal != "reject" or any(report.kind == "placed" for report in item.reports)
                for item in items
            )
        ):
            status = "CANCELLED"
        else:
            status = "REJECTED"
        terminal_reason = logical.reason
        if status in ("REJECTED", "CANCELLED"):
            for report in self.reports.values():
                if (
                    report.kind in ("reject", "cancel")
                    and self.physical[report.order_id].order.logical_order_id == logical_order_id
                ):
                    terminal_reason = (
                        report.reason or self.physical[report.order_id].cancel_reason or report.kind
                    )
                    break
        return LogicalOrderSummary(
            logical_order_id,
            logical.order.decision_id,
            logical.order.quantity,
            filled,
            logical.order.quantity - filled,
            inflight,
            sum(item.value for item in items) / filled if filled else None,
            status,
            terminal_reason,
            len(items),
        )

    def has_open_order(self, symbol: str) -> bool:
        return any(
            item.order.symbol == symbol and item.remaining for item in self.physical.values()
        )

    def checkpoint(self) -> object:
        return (
            {symbol: dict(pos) for symbol, pos in self.positions.items()},
            dict(self.marks),
            dict(self.logical),
            dict(self.physical),
            dict(self.reports),
        )

    def restore(self, checkpoint: object) -> None:
        positions, marks, logical, physical, reports = cast(
            tuple[
                dict[str, dict[str, float]],
                dict[str, float],
                dict[str, _Logical],
                dict[str, _Physical],
                dict[str, ExecutionReport],
            ],
            checkpoint,
        )
        self.positions = {symbol: dict(pos) for symbol, pos in positions.items()}
        self.marks = dict(marks)
        self.logical = dict(logical)
        self.physical = dict(physical)
        self.reports = dict(reports)
