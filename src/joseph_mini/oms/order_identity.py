"""Explicit account and physical-symbol attribution for execution reports.

The caller registers admitted physical orders with their account. Report attribution
uses only the report's order_id; neither reports nor product names supply symbols.
This in-memory registry does not persist or synchronize across owners.
"""

from dataclasses import dataclass

from joseph_api.execution import ExecutionReport, PhysicalOrder


@dataclass(frozen=True, slots=True)
class OrderIdentity:
    account_id: str
    order_id: str
    symbol: str


class OrderIdentityRegistry:
    """Reject ambiguous order IDs and resolve reports within one account."""

    def __init__(self) -> None:
        self._orders: dict[str, OrderIdentity] = {}

    def copy(self) -> "OrderIdentityRegistry":
        snapshot = OrderIdentityRegistry()
        snapshot._orders = self._orders.copy()
        return snapshot

    def register(self, account_id: str, order: PhysicalOrder) -> OrderIdentity:
        if not isinstance(account_id, str) or not account_id.strip():
            raise ValueError("account_id must be nonempty")
        if not isinstance(order.order_id, str) or not order.order_id.strip():
            raise ValueError("order_id must be nonempty")
        if not isinstance(order.symbol, str) or not order.symbol.strip():
            raise ValueError("physical symbol must be nonempty")
        identity = OrderIdentity(account_id, order.order_id, order.symbol)
        previous = self._orders.get(order.order_id)
        if previous is not None and previous != identity:
            raise ValueError(f"conflicting identity for order {order.order_id}")
        self._orders[order.order_id] = identity
        return identity

    def resolve(self, account_id: str, report: ExecutionReport) -> OrderIdentity:
        identity = self._orders.get(report.order_id)
        if identity is None:
            raise ValueError(f"unknown order {report.order_id}")
        if identity.account_id != account_id:
            raise ValueError(f"order {report.order_id} belongs to another account")
        return identity
