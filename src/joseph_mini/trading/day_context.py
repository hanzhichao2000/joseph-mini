from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from math import ulp
from typing import Any

from joseph_api.execution import ExecutionReport

from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.economics import AccountMarginBasis
from joseph_mini.trading.ledger import LedgerStore
from joseph_mini.trading.models import Bar, Fill, Order, PhysicalAccount
from joseph_mini.trading.oms import OrderSnapshot
from joseph_mini.trading.position import Direction, PositionManager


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

    def check_multiplier(self, symbol: str, trading_day: date, multiplier: float) -> None:
        if trading_day != self.trading_date:
            raise ValueError("fill trading date differs from the replayed day")
        expected = self.multipliers[symbol]
        if isinstance(multiplier, bool) or multiplier != expected:
            raise ValueError(
                f"multiplier conflict for {symbol} on {trading_day}: "
                f"contract={expected}, execution-costs={multiplier}"
            )

    def cost(self, symbol: str, at: datetime) -> Any:
        record = self.cost_inputs.cost(symbol, self.trading_date, at)
        if record is None or record.symbol != symbol or record.trading_date != self.trading_date:
            raise ValueError("missing or mismatched cost input")
        self.check_multiplier(symbol, self.trading_date, record.multiplier)
        return record

    def collateral(self, long_margin: float, short_margin: float) -> float:
        if self.margin_basis == "gross":
            return long_margin + short_margin
        return max(long_margin, short_margin)


class FillAllocation:
    """Resolve fees from the same inventory that accounting will reduce."""

    def __init__(self, day: MiniDayContext, *, batched: bool) -> None:
        self.day = day
        self.batched = batched
        self.pending: deque[tuple[str, str, str, float]] = deque()
        self.available: dict[tuple[str, Direction], tuple[float, float]] = {}

    def __call__(
        self,
        *,
        symbol: str,
        side: str,
        offset: str,
        trading_day: date,
        quantity: float,
        multiplier: float,
    ) -> float:
        self.day.check_multiplier(symbol, trading_day, multiplier)
        opening = offset == "OPEN"
        if opening and not self.batched:
            return 0.0
        direction: Direction = "LONG" if (side == "BUY") == opening else "SHORT"
        key = symbol, direction
        today, prior = self.available.get(key) or self.day.positions.available(*key)
        if opening:
            td = 0.0
            today += quantity
        else:
            td, yd = self.day.positions._close_reductions(
                offset=offset, quantity=quantity, td_available=today, yd_available=prior
            )
            today -= td
            prior -= yd
            # Keep the validated inventory reductions, but do not price a floating
            # residue (e.g. 0.3 - 0.1) as a separate prior-day leg.
            # Bound any mixed-leg adjustment by both the position tolerance
            # and two representable steps (e.g. 0.7 - 0.6 versus 0.1).
            if td > 0 and yd <= min(1e-9, 2 * ulp(quantity)):
                td = quantity
        if self.batched:
            # An external owner can return several fills together from step().
            # Only unbooked fills in this step affect subsequent allocations.
            self.available[key] = today, prior
            self.pending.append((symbol, side, offset, quantity))
        return td

    def confirm(self, fill: Fill) -> None:
        if not self.pending or self.pending.popleft() != (
            fill.symbol,
            fill.side,
            fill.offset,
            fill.fill_quantity,
        ):
            raise ValueError("fill does not match gateway allocation")
        if not self.pending:
            self.available.clear()
