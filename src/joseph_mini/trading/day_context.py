from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from joseph_api.execution import ExecutionReport

from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.economics import AccountMarginBasis
from joseph_mini.trading.ledger import LedgerStore
from joseph_mini.trading.models import Bar, Fill, Order, PhysicalAccount
from joseph_mini.trading.oms import OrderSnapshot
from joseph_mini.trading.position import PositionManager


@dataclass(frozen=True, slots=True)
class AllocationRequest:
    opportunity_index: int
    symbol: str
    requested_quantity: float
    admitted_quantity: float | None
    reason: str | None


@dataclass(frozen=True, slots=True)
class OrderAction:
    trading_date: date
    timestamp: datetime
    order_id: str
    decision_id: str
    action: str
    reason: str
    required_margin: float
    available_margin: float


@dataclass(frozen=True, slots=True)
class OpeningMargin:
    order_id: str
    reserved_margin: float
    required_margin: float
    available_margin: float


def opening_margin(
    order: Order,
    decision_price: float,
    check_price: float,
    multiplier: float,
    rate: float,
    account: PhysicalAccount,
) -> OpeningMargin:
    return OpeningMargin(
        order.order_id,
        decision_price * order.quantity * multiplier * rate,
        check_price * order.quantity * multiplier * rate,
        account.available_cash,
    )


@dataclass
class MiniDayContext:
    trading_date: date
    ledger: LedgerStore
    positions: PositionManager
    accounting: FuturesFillAccounting
    multipliers: dict[str, float]
    fill_rates: Mapping[str, float]
    cost_inputs: Any
    next_open: bool
    session_admission: bool
    has_target: bool
    funded: bool = False
    finalizing: bool = False
    decision_order_ids: set[str] = field(default_factory=set)
    fills: list[Fill] = field(default_factory=list)
    snapshots: list[OrderSnapshot] = field(default_factory=list)
    allocations: list[AllocationRequest] = field(default_factory=list)
    actions: list[OrderAction] = field(default_factory=list)
    latest_bars: dict[str, Bar] = field(default_factory=dict)
    published: set[str] = field(default_factory=set)
    reports: list[ExecutionReport] = field(default_factory=list)
    report_cursor: int = 0
    action_cursor: int = 0
    integer_lots: bool = False
    leverage_limit: float | None = None
    margin_basis: AccountMarginBasis = "cffex_index_larger_side"

    def collateral(self, long_margin: float, short_margin: float) -> float:
        if self.margin_basis == "gross":
            return long_margin + short_margin
        return max(long_margin, short_margin)
