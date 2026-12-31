from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from fractions import Fraction
from math import ulp
from typing import Any

from joseph_api.execution import ExecutionReport

from joseph_mini.oms import BatchRiskMark, OrderOwnerError
from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.economics import AccountMarginBasis
from joseph_mini.trading.ledger import LedgerStore
from joseph_mini.trading.models import Bar, Fill, Order, PhysicalAccount
from joseph_mini.trading.oms import OrderSnapshot
from joseph_mini.trading.position import (
    Direction,
    FillQuantityTotal,
    MarginRate,
    PositionManager,
)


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
    fill_rates: Mapping[str, MarginRate]
    cost_inputs: Any
    next_open: bool
    session_admission: bool
    has_target: bool
    funded: bool = False
    next_close: bool = False
    purchase_review_enabled: bool = False
    close_allocation: Any = None
    execution_bars: set[tuple[str, datetime]] = field(default_factory=set)
    finalizing: bool = False
    decision_order_ids: set[str] = field(default_factory=set)
    fills: list[Fill] = field(default_factory=list)
    fill_visible_at: dict[str, datetime] = field(default_factory=dict)
    snapshots: list[OrderSnapshot] = field(default_factory=list)
    allocations: list[AllocationRequest] = field(default_factory=list)
    actions: list[OrderAction] = field(default_factory=list)
    latest_bars: dict[str, Bar] = field(default_factory=dict)
    intraday_marks: dict[str, tuple[BatchRiskMark, datetime]] = field(default_factory=dict)
    checked_costs: dict[str, Any] | None = None
    published: set[str] = field(default_factory=set)
    reports: list[ExecutionReport] = field(default_factory=list)
    report_cursor: int = 0
    action_cursor: int = 0
    integer_lots: bool = False
    leverage_limit: float | None = None
    margin_basis: AccountMarginBasis = "cffex_index_larger_side"
    lot_size: int | None = None
    partial_close_id: str | None = None
    allocated_close_id: str | None = None
    # Timer-path days let a capable owner keep child deadlines and planner wake-ups;
    # the host then steps the owner once at each pending time.
    owner_timers: bool = False
    # The day's first own timeline stamp: a wake-up carried from an earlier day waits for it,
    # so it replans after that stamp's bars and targets instead of before any visible bar.
    wake_from: datetime | None = None
    # Set after settlement for orders targeting the following physical session.
    admission_day: date | None = None
    admission_symbols: frozenset[str] | None = None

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
        terms_day = self.admission_day or self.trading_date
        if self.checked_costs is not None:
            if self.admission_day is not None:
                raise ValueError("frozen session costs cannot price next-session admission")
            record = self.checked_costs.get(symbol)
        else:
            record = self.cost_inputs.cost(symbol, terms_day, at)
        if record is None or record.symbol != symbol or record.trading_date != terms_day:
            raise ValueError("missing or mismatched cost input")
        self.check_multiplier(symbol, self.trading_date, record.multiplier)
        # Gateway estimators use the record's date to look up the same terms again.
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
        self.pending: deque[tuple[str, str, str, float, int]] = deque()
        self._batch_run: tuple[float, float, FillQuantityTotal, int] | None = None
        self._confirmed_order: str | None = None
        self._confirmed_count = 0
        self.available: dict[tuple[str, Direction], tuple[float, float]] = {}
        self.purchase_reviewer = None
        self.purchase_budget: Callable[..., Any] | None = None

        self.close_order_resolver: Callable[[str, str, str, date], str | None] | None = None
        self.close_pending: tuple[str, str, str, str, Fraction] | None = None

    def review_purchase(
        self, *, order_id: str, at: datetime, price: float, quantity: float, fee: float
    ) -> str | None:
        if self.purchase_reviewer is None:
            return None
        return self.purchase_reviewer(
            order_id=order_id, at=at, price=price, quantity=quantity, fee=fee
        )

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
        required_count = 0
        if self.batched:
            if self._batch_run and self.pending[-1][:3] == (symbol, side, offset):
                start, carried, accumulated, count = self._batch_run
                self._batch_run = start, carried, accumulated.add(quantity), count + 1
            else:
                self._batch_run = today, prior, FillQuantityTotal().add(quantity), 1
        if opening:
            td = 0.0
            if self._batch_run:
                start, _, accumulated, _ = self._batch_run
                today = float(Fraction(start) + accumulated.binary)
            else:
                today += quantity
        else:
            td, yd = self.day.positions._close_reductions(
                offset=offset, quantity=quantity, td_available=today, yd_available=prior
            )
            if self._batch_run:
                # Rebuild both buckets from the initial inventory, as in
                # PositionManager.update. A running subtraction can charge
                # the first prior-day fill against a phantom same-day lot.
                start, carried, accumulated, count = self._batch_run
                used_today, used_prior = self.day.positions._close_reductions(
                    offset=offset,
                    quantity=float(accumulated.binary),
                    td_available=start,
                    yd_available=carried,
                )
                remaining = (
                    accumulated.remaining_today(
                        start, used_today, mixed_run=carried > 0 and offset == "CLOSE"
                    ),
                    carried - used_prior,
                )
                # A later fill can rely on an earlier corrected balance even
                # when its own subtraction is exact. Verify the full chain.
                if count > 1 and (self.pending[-1][4] or remaining != (today - td, prior - yd)):
                    required_count = count
                today, prior = remaining
            # Keep the validated inventory reductions, but do not price a floating
            # residue (e.g. 0.3 - 0.1) as a separate prior-day leg.
            # Bound any mixed-leg adjustment by both the position tolerance
            # and two representable steps (e.g. 0.7 - 0.6 versus 0.1).
            if td > 0 and yd <= min(1e-9, 2 * ulp(quantity)):
                td = quantity
            elif self._batch_run and offset == "CLOSE":
                start, _, accumulated, count = self._batch_run
                if count > 1 and float(accumulated.binary) <= start:
                    # We cannot see order IDs until the owner returns this batch.
                    # Only use the cumulative allocation for a verified run.
                    required_count = count
                    td = quantity
            elif (
                not self.batched
                and offset == "CLOSE"
                and self.day.partial_close_id is not None
                and self.day.positions.continues_today_close(
                    symbol, direction, self.day.partial_close_id, quantity
                )
            ):
                # The callback precedes the report carrying the order ID.
                # Require the owner to confirm that ID before any posting.
                self.day.allocated_close_id = self.day.partial_close_id
                td = quantity
        if (
            not self.batched
            and self.close_order_resolver is not None
            and side == "SELL"
            and offset == "CLOSE"
        ):
            if self.close_pending is not None:
                raise OrderOwnerError("previous close allocation is unconfirmed")
            order_id = self.close_order_resolver(symbol, side, offset, trading_day)
            if order_id is not None:
                self.close_pending = (order_id, symbol, side, offset, Fraction(str(quantity)))
        if self.batched:
            # An external owner can return several fills together from step().
            # Only unbooked fills in this step affect subsequent allocations.
            self.available[key] = today, prior
            self.pending.append((symbol, side, offset, quantity, required_count))
        return td

    def confirm_close(self, fill: Fill) -> None:
        actual = (
            fill.order_id,
            fill.symbol,
            fill.side,
            fill.offset,
            Fraction(str(fill.fill_quantity)),
        )
        if self.close_pending != actual:
            raise OrderOwnerError("close fill does not match a unique gateway allocation")
        self.close_pending = None

    def require_close_confirmed(self) -> None:
        if self.close_pending is not None:
            raise OrderOwnerError("gateway close allocation has no confirmed fill")

    def confirm(self, fill: Fill) -> None:
        if not self.pending or self.pending[0][:4] != (
            fill.symbol,
            fill.side,
            fill.offset,
            fill.fill_quantity,
        ):
            raise ValueError("fill does not match gateway allocation")
        required_count = self.pending.popleft()[4]
        self._confirmed_count = (
            self._confirmed_count + 1 if self._confirmed_order == fill.order_id else 1
        )
        self._confirmed_order = fill.order_id
        if self._confirmed_count < required_count:
            raise ValueError("ambiguous partial close allocation")
        if not self.pending:
            self._batch_run = None
            self._confirmed_order = None
            self._confirmed_count = 0
            self.available.clear()
