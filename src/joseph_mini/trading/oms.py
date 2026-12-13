"""In-memory order lifecycle and fill reports.

Operations are serialized by one reentrant lock. This is not the core staged report
application: it does not perform accounting, persist state, reconcile targets, order
venue reports, or recover incomplete financial applications. It is not a live gateway.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal, localcontext
from math import isfinite
from threading import RLock
from typing import Literal

from joseph_mini.trading.models import Fill, Order, validate_exact_quantity

OrderStatus = Literal["PENDING", "ACCEPTED", "PARTIAL", "FILLED", "CANCELLED", "REJECTED"]


@dataclass(frozen=True, slots=True)
class OrderSnapshot:
    order_id: str
    symbol: str
    side: str
    offset: str
    quantity: float | None
    status: OrderStatus = "PENDING"
    filled_quantity: float = 0.0
    average_fill_price: float | None = None
    reason: str | None = None
    submitted_at: datetime | None = None
    filled_at: datetime | None = None
    placed_at: datetime | None = None
    cash_budget: float | None = None
    funding_order_ids: tuple[str, ...] | None = None
    exact_quantity: str | None = None
    exact_filled_quantity: str | None = None


class OrderManager:
    """Manage snapshots and exactly-once fill replay within this process only."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._orders: dict[str, OrderSnapshot] = {}
        self._fills: dict[str, Fill] = {}

    def __deepcopy__(self, memo: dict[int, object]) -> "OrderManager":
        with self._lock:
            result = OrderManager()
            memo[id(self)] = result
            result._orders = deepcopy(self._orders, memo)
            result._fills = deepcopy(self._fills, memo)
            return result

    def _fork(self) -> "OrderManager":
        """Copy the indexes; snapshots and privately retained fills are never edited."""
        with self._lock:
            result = OrderManager()
            result._orders = self._orders.copy()
            result._fills = self._fills.copy()
            return result

    def submit(self, order: Order) -> OrderSnapshot:
        with self._lock:
            if order.order_id in self._orders:
                raise ValueError("duplicate order")
            if order.status != "PENDING" or order.filled_quantity != 0:
                raise ValueError("new order must be unfilled and pending")
            order = Order.model_validate(order.model_dump())
            if order.quantity is not None and (not isfinite(order.quantity) or order.quantity <= 0):
                raise ValueError("invalid quantity")
            state = OrderSnapshot(
                order.order_id,
                order.symbol,
                order.side,
                order.offset,
                order.quantity,
                submitted_at=order.timestamp,
                cash_budget=order.cash_budget,
                funding_order_ids=order.funding_order_ids,
                exact_quantity=order.exact_quantity,
                exact_filled_quantity="0"
                if order.exact_quantity is not None or order.quantity is None
                else None,
            )
            self._orders[order.order_id] = state
            return state

    def snapshot(self, order_id: str) -> OrderSnapshot:
        with self._lock:
            return self._orders[order_id]

    def accept(self, order_id: str) -> OrderSnapshot:
        return self._transition(order_id, "ACCEPTED", {"PENDING"})

    def reject(self, order_id: str, reason: str) -> OrderSnapshot:
        if not reason.strip():
            raise ValueError("rejection reason required")
        return self._transition(order_id, "REJECTED", {"PENDING", "ACCEPTED", "PARTIAL"}, reason)

    def cancel(self, order_id: str, reason: str | None = None) -> OrderSnapshot:
        return self._transition(order_id, "CANCELLED", {"PENDING", "ACCEPTED", "PARTIAL"}, reason)

    def has_fill(self, fill_id: str) -> bool:
        with self._lock:
            return fill_id in self._fills

    def mark_placed(self, order_id: str, at: datetime) -> OrderSnapshot:
        """Record when the gateway placed the order, the first time it reports it."""
        with self._lock:
            state = self._orders[order_id]
            if state.placed_at is None:
                state = replace(state, placed_at=at)
                self._orders[order_id] = state
            return state

    def _transition(
        self, order_id: str, status: OrderStatus, allowed: set[str], reason: str | None = None
    ) -> OrderSnapshot:
        with self._lock:
            state = self._orders[order_id]
            if state.status not in allowed:
                raise ValueError(f"invalid transition from {state.status} to {status}")
            state = replace(state, status=status, reason=reason)
            self._orders[order_id] = state
            return state

    def apply_fill(self, fill: Fill) -> OrderSnapshot:
        with self._lock:
            previous = self._fills.get(fill.fill_id)
            if previous is not None:
                if previous != fill:
                    raise ValueError("conflicting fill identity")
                return self._orders[fill.order_id]
            state = self._orders[fill.order_id]
            if state.status not in {"ACCEPTED", "PARTIAL"}:
                raise ValueError("order cannot receive fills")
            if (fill.symbol, fill.side, fill.offset) != (state.symbol, state.side, state.offset):
                raise ValueError("fill does not match order")
            if not isfinite(fill.fill_quantity) or not isfinite(fill.fill_price):
                raise ValueError("non-finite fill")
            if fill.fill_quantity <= 0 or fill.fill_price <= 0:
                raise ValueError("invalid fill")
            validate_exact_quantity(fill.exact_quantity, fill.fill_quantity)
            exact_total = None
            if state.exact_filled_quantity is not None:
                if fill.exact_quantity is None:
                    raise ValueError("exact fill quantity required")
                if state.quantity is None and fill.terminal is not True:
                    raise ValueError("amount fill must be terminal")
                with localcontext() as context:
                    context.prec = len(state.exact_filled_quantity) + len(fill.exact_quantity) + 2
                    exact_total = Decimal(state.exact_filled_quantity) + Decimal(
                        fill.exact_quantity
                    )
                if state.exact_quantity is not None and exact_total > Decimal(state.exact_quantity):
                    raise ValueError("fill exceeds remaining quantity")
                total = float(exact_total)
                complete = state.quantity is None or exact_total == Decimal(
                    state.exact_quantity or "0"
                )
            else:
                if fill.exact_quantity is not None:
                    raise ValueError("unexpected exact fill quantity")
                total = state.filled_quantity + fill.fill_quantity
                if state.quantity is None or total > state.quantity:
                    raise ValueError("fill exceeds remaining quantity")
                complete = total == state.quantity
            average = (
                (state.average_fill_price or 0) * state.filled_quantity
                + fill.fill_price * fill.fill_quantity
            ) / total
            state = replace(
                state,
                status="FILLED" if complete else "PARTIAL",
                filled_quantity=total,
                exact_filled_quantity=format(exact_total, "f") if exact_total is not None else None,
                average_fill_price=average,
                filled_at=fill.timestamp,
            )
            self._orders[fill.order_id] = state
            self._fills[fill.fill_id] = fill.model_copy(deep=True)
            return state
