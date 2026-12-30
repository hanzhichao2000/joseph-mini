"""In-memory order lifecycle and fill reports.

Operations are serialized by one reentrant lock. This is not the core staged report
application: it does not perform accounting, persist state, reconcile targets, order
venue reports, or recover incomplete financial applications. It is not a live gateway.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
from math import isfinite
from threading import RLock
from typing import Literal

from joseph_mini.trading.models import Fill, Order

OrderStatus = Literal["PENDING", "ACCEPTED", "PARTIAL", "FILLED", "CANCELLED", "REJECTED"]


@dataclass(frozen=True, slots=True)
class OrderSnapshot:
    order_id: str
    symbol: str
    side: str
    offset: str
    quantity: float
    status: OrderStatus = "PENDING"
    filled_quantity: float = 0.0
    average_fill_price: float | None = None
    reason: str | None = None
    submitted_at: datetime | None = None
    filled_at: datetime | None = None
    placed_at: datetime | None = None
    terminal_at: datetime | None = None


class OrderManager:
    """Manage snapshots and exactly-once fill replay within this process only."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._orders: dict[str, OrderSnapshot] = {}
        self._fills: dict[str, Fill] = {}
        self._partial: dict[str, Fraction] = {}

    def __deepcopy__(self, memo: dict[int, object]) -> "OrderManager":
        with self._lock:
            result = OrderManager()
            memo[id(self)] = result
            result._orders = deepcopy(self._orders, memo)
            result._fills = deepcopy(self._fills, memo)
            result._partial = self._partial.copy()
            return result

    def _fork(self) -> "OrderManager":
        """Copy the indexes; snapshots and privately retained fills are never edited."""
        with self._lock:
            result = OrderManager()
            result._orders = self._orders.copy()
            result._fills = self._fills.copy()
            result._partial = self._partial.copy()
            return result

    def submit(self, order: Order) -> OrderSnapshot:
        with self._lock:
            if order.order_id in self._orders:
                raise ValueError("duplicate order")
            if order.status != "PENDING" or order.filled_quantity != 0:
                raise ValueError("new order must be unfilled and pending")
            if not isfinite(order.quantity) or order.quantity <= 0:
                raise ValueError("invalid quantity")
            state = OrderSnapshot(
                order.order_id,
                order.symbol,
                order.side,
                order.offset,
                order.quantity,
                submitted_at=order.timestamp,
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
            self._partial.pop(order_id, None)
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
            # Preserve the exact binary components until the order terminates.
            # A rounded running sum can conceal either an excess or a shortfall.
            accumulated = self._partial.get(fill.order_id)
            if accumulated is None:
                total = fill.fill_quantity
            else:
                accumulated += Fraction(fill.fill_quantity)
                try:
                    total = float(accumulated)
                except OverflowError as exc:
                    raise ValueError("fill exceeds remaining quantity") from exc
            if total > state.quantity:
                raise ValueError("fill exceeds remaining quantity")
            average = (
                (state.average_fill_price or 0) * state.filled_quantity
                + fill.fill_price * fill.fill_quantity
            ) / total
            state = replace(
                state,
                status="FILLED" if total == state.quantity else "PARTIAL",
                filled_quantity=total,
                average_fill_price=average,
                filled_at=fill.timestamp,
            )
            if state.status == "PARTIAL":
                self._partial[fill.order_id] = accumulated or Fraction(fill.fill_quantity)
            else:
                self._partial.pop(fill.order_id, None)
            self._orders[fill.order_id] = state
            self._fills[fill.fill_id] = fill.model_copy(deep=True)
            return state
