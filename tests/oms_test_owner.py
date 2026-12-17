from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from joseph_api.execution import ExecutionReport, LogicalOrder, OrderBookSnapshot, PhysicalOrder

from joseph_mini.oms import OrderOwnerError
from joseph_mini.oms.protocols import (
    AdmissionResult,
    CheckedSessionPort,
    LogicalOrderSummary,
    OrderOwnerAction,
    PhysicalRefusal,
    PlanningPort,
    PlanningState,
    RemainderRecord,
    StepResult,
)


@dataclass
class _Logical:
    order: LogicalOrder
    wakeup: datetime | None = None
    abandoned: float = 0
    stopped: bool = False
    reason: str | None = None
    pending: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class _Physical:
    order: PhysicalOrder
    filled: float = 0
    value: float = 0
    terminal: str | None = None
    cancel_reason: str | None = None
    reports: list[ExecutionReport] = field(default_factory=list)

    @property
    def remaining(self) -> float:
        return self.order.quantity - self.filled if self.terminal is None else 0


class ContractTestOwner:
    def __init__(
        self,
        *,
        session: CheckedSessionPort,
        planner: PlanningPort | None,
        policy: Mapping[str, Any],
        owner_id: str = "contract-test",
        features: tuple[str, ...] = ("bar",),
        admitted_gateways: tuple[str, ...] = ("NaiveBarGateway",),
    ) -> None:
        self.owner_id, self.features, self.admitted_gateways = owner_id, features, admitted_gateways
        self.session, self.planner, self.policy = session, planner, dict(policy)
        self.positions = deepcopy(self.policy.get("initial_positions", {}))
        self.marks: dict[str, float] = {}
        self.logical: dict[str, _Logical] = {}
        self.physical: dict[str, _Physical] = {}
        self.reports: dict[str, ExecutionReport] = {}
        self.mutations = set(self.policy.get("mutations", ()))

    def _side(self, order: PhysicalOrder) -> str:
        return "long" if (order.side == "BUY") == (order.offset == "OPEN") else "short"

    def _positions(
        self, include_closes: bool = True, excluded: set[str] | None = None
    ) -> dict[str, dict[str, float]]:
        positions = deepcopy(self.positions)
        for item in self.physical.values():
            order = item.order
            if (
                (excluded and order.order_id in excluded)
                or not item.remaining
                or (order.offset != "OPEN" and not include_closes)
            ):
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
            if (
                self.policy.get("margin_basis", "larger_side") == "sum_both_sides"
                or "wrong_margin_max" in self.mutations
            ):
                total += long + short
            else:
                total += max(long, short)
        return total

    def snapshot(self) -> OrderBookSnapshot:
        estimated = self._positions()
        symbols = sorted(set(self.positions) | set(estimated))
        rows = []
        for symbol in symbols:
            current = self.positions.get(symbol, {})
            future = estimated.get(symbol, {})
            rows.append(
                {
                    "symbol": symbol,
                    "current_long": current.get("long", 0),
                    "current_short": current.get("short", 0),
                    "estimated_long": future.get("long", 0)
                    + (1 if "wrong_estimated_long" in self.mutations else 0),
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
                state = self._state(lid)
                proposed[lid] = proposed.get(lid, 0) + order.quantity
                inflight = sum(
                    item.remaining
                    for item in self.physical.values()
                    if item.order.logical_order_id == lid
                )
                if (
                    state.filled_quantity + inflight + proposed[lid]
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
                if (
                    order.quantity > held - reserved
                    and "skip_available_to_close" not in self.mutations
                ):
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

    def _plan(
        self, lid: str, trigger: Any, at: datetime, remainder: float | None = None
    ) -> AdmissionResult:
        if self.planner is None:
            return AdmissionResult()
        logical = self.logical[lid]
        plan = self.planner.plan(
            logical.order, trigger=trigger, at=at, state=self._state(lid), remainder=remainder
        )
        if plan.next_wakeup is not None and plan.next_wakeup <= at:
            raise OrderOwnerError("next wakeup must be after the planning time")
        logical.wakeup = plan.next_wakeup
        if (
            remainder is not None
            and sum(order.quantity for order in plan.orders) > remainder + 1e-9
        ):
            return AdmissionResult(
                refused=tuple(
                    PhysicalRefusal(order.order_id, f"batch exceeds remainder {remainder}")
                    for order in plan.orders
                )
            )
        result = self._admit(plan.orders)
        if result.refused and logical.reason is None:
            logical.reason = result.refused[0].reason
        return result

    def submit_logical(
        self, order: LogicalOrder, *, marks: Mapping[str, float], at: datetime
    ) -> AdmissionResult:
        if order.order_id in self.logical:
            raise OrderOwnerError(f"duplicate logical order {order.order_id}")
        self.marks.update(marks)
        self.logical[order.order_id] = _Logical(order)
        return self._plan(order.order_id, "decision", at)

    def submit_physical(
        self, order: PhysicalOrder, *, marks: Mapping[str, float], at: datetime
    ) -> AdmissionResult:
        self.marks.update(marks)
        return self._admit((order,))

    def cancel_order(self, order_id: str, *, reason: str, at: datetime) -> None:
        item = self.physical[order_id]
        if item.terminal is None and item.cancel_reason is None:
            self.session.cancel(order_id)
            item.cancel_reason = reason

    def step(
        self, *, at: datetime, marks: Mapping[str, float], window_end: bool = False
    ) -> StepResult:
        actions: list[OrderOwnerAction] = []
        remainders: list[RemainderRecord] = []
        fills: list[ExecutionReport] = []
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
                item.filled += qty
                item.value += qty * (report.price or 0)
                pos = self.positions.setdefault(item.order.symbol, {"long": 0.0, "short": 0.0})
                side = self._side(item.order)
                pos[side] = pos.get(side, 0.0) + qty * (
                    1 if item.order.offset == "OPEN" else -1
                ) * (2 if "double_apply_fill" in self.mutations else 1)
                fills.append(report)
            elif report.kind in ("cancel", "reject"):
                if item.terminal is not None:
                    raise OrderOwnerError(f"conflicting terminal report for {report.order_id}")
                unfilled = item.remaining
                item.terminal = report.kind
                lid = item.order.logical_order_id
                if lid is not None and unfilled:
                    logical = self.logical[lid]
                    if (
                        report.kind == "cancel"
                        and item.cancel_reason == "deadline"
                        and not logical.stopped
                        and self.planner is not None
                        and "gap-fill" in self.planner.features
                    ):
                        logical.pending.append((item.order.order_id, unfilled))
                    else:
                        logical.abandoned += unfilled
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
            item.reports.append(report)
            self.reports[report.report_id] = report
        self.marks.update(marks)

        def request(
            item: _Physical,
            reason: str,
            required: float | None = None,
            available: float | None = None,
        ) -> None:
            self.cancel_order(item.order.order_id, reason=reason, at=at)
            lid = item.order.logical_order_id
            decision = self.logical[lid].order.decision_id if lid in self.logical else None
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
            for logical in self.logical.values():
                logical.stopped = True
                logical.wakeup = None
                logical.reason = "window end"
            for item in self.physical.values():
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
                        if lid in self.logical:
                            self.logical[lid].stopped = True
                            self.logical[lid].wakeup = None
                            self.logical[lid].reason = "risk re-check"
                        request(item, "risk re-check", required, available)
                        excluded.add(item.order.order_id)
            if "deadline-cancel" in self.features:
                for item in self.physical.values():
                    if (
                        item.remaining
                        and item.cancel_reason is None
                        and item.order.deadline is not None
                        and at >= item.order.deadline
                    ):
                        request(item, "deadline")
        for lid, logical in self.logical.items():
            pending, logical.pending = logical.pending, []
            for pid, amount in pending:
                result = (
                    self._plan(lid, "delta", at, amount)
                    if not logical.stopped
                    else AdmissionResult()
                )
                chased = sum(order.quantity for order in result.admitted)
                abandoned = amount - chased
                if "wrong_abandoned" in self.mutations:
                    abandoned *= 2
                logical.abandoned += abandoned
                reason = "deadline"
                if result.refused:
                    reason += ": " + "; ".join(item.reason for item in result.refused)
                remainders.append(RemainderRecord(lid, pid, amount, chased, abandoned, reason))
                if "double_delta" in self.mutations and not logical.stopped:
                    self._plan(lid, "delta", at, amount)
        if "stepping" in self.features:
            for lid, logical in self.logical.items():
                if not logical.stopped and logical.wakeup is not None and at >= logical.wakeup:
                    logical.wakeup = None
                    self._plan(lid, "wakeup", at)
        if "drop_returned_fill" in self.mutations:
            fills.clear()
        if "duplicate_returned_fill" in self.mutations:
            fills += fills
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
        pending = inflight > 0 or logical.wakeup is not None or bool(logical.pending)
        if filled >= logical.order.quantity:
            status = "FILLED"
        elif filled > 0 and pending:
            status = "PARTIAL"
        elif pending and any(
            report.kind in ("placed", "fill") for item in items for report in item.reports
        ):
            status = "ACCEPTED"
        elif pending:
            status = "PENDING"
        elif items:
            status = "CANCELLED"
        else:
            status = "REJECTED"
        if "wrong_logical_status" in self.mutations:
            status = "REJECTED"
        return LogicalOrderSummary(
            logical_order_id,
            logical.order.decision_id,
            logical.order.quantity,
            filled,
            logical.order.quantity - filled,
            inflight,
            sum(item.value for item in items) / filled if filled else None,
            status,
            logical.reason,
            len(items),
        )

    def has_open_order(self, symbol: str) -> bool:
        return any(
            item.order.symbol == symbol and item.remaining for item in self.physical.values()
        ) or any(
            item.order.symbol == symbol and (item.wakeup is not None or item.pending)
            for item in self.logical.values()
        )

    def checkpoint(self) -> object:
        return deepcopy((self.positions, self.marks, self.logical, self.physical, self.reports))

    def restore(self, checkpoint: object) -> None:
        self.positions, self.marks, self.logical, self.physical, self.reports = deepcopy(checkpoint)


def make_baseline_owner(
    *, session: CheckedSessionPort, planner: PlanningPort | None, policy: Mapping[str, Any]
) -> ContractTestOwner:
    return ContractTestOwner(session=session, planner=planner, policy=policy)


def make_capable_owner(
    *, session: CheckedSessionPort, planner: PlanningPort | None, policy: Mapping[str, Any]
) -> ContractTestOwner:
    return ContractTestOwner(
        session=session,
        planner=planner,
        policy=policy,
        features=("bar", "stepping", "deadline-cancel"),
    )
