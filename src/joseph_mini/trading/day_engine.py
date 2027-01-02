from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from itertools import groupby
from math import isfinite
from types import MappingProxyType
from typing import Any, Protocol, cast

import joseph_exec
from joseph_api.execution import (
    ExecutionReport,
    LogicalOrder,
    OrderCommand,
    OrderOffset,
    OrderSide,
    PhysicalOrder,
)
from joseph_trading_gw import GatewaySession

from joseph_mini.oms import (
    BatchRiskMark,
    WeightAdmission,
    WeightTarget,
    WeightTargetOwner,
    open_order_owner,
)
from joseph_mini.oms.host import preflight_checked_owner
from joseph_mini.oms.protocols import (
    AdmissionResult,
    LogicalOrderSummary,
    OrderOwner,
    PhysicalRefusal,
    PlanningState,
    PlanningTrigger,
    PlanResult,
    RemainderRecord,
)
from joseph_mini.trading._settled import (
    _account_snapshot,
    _opening_terms,
    _SettledDecision,
    _uses_gross_margin,
)
from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.batch_account import MiniBatchAccountView
from joseph_mini.trading.batch_sizing import SizingRecord, _funded_requests, _sized_requests
from joseph_mini.trading.checked_session import _CountingSession
from joseph_mini.trading.day_context import (
    AllocationRequest,
    FillAllocation,
    MiniDayContext,
    OrderAction,
    opening_margin,
)
from joseph_mini.trading.economics import AccountMarginBasis, account_collateral_margin
from joseph_mini.trading.frozen_fees import FrozenFeeBinding
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.intraday_driver import (
    IntradayReplayPort,
    IntradayVisibleFill,
    IntradayVisibleSnapshot,
)
from joseph_mini.trading.intraday_policy import check_risk_terms, freeze_risk_terms
from joseph_mini.trading.ledger import EntryType, LedgerEntry, LedgerStore
from joseph_mini.trading.models import Bar, Fill, Order, Position, require_fixed_quantity
from joseph_mini.trading.oms import OrderSnapshot, OrderStatus
from joseph_mini.trading.position import (
    MarginRate,
    PositionManager,
    leg_margin_rate,
    margin_rate_values,
)
from joseph_mini.trading.session_clock import PhysicalSession, blocks_target
from joseph_mini.trading.settlement import settle_day
from joseph_mini.trading.sizing import PositionSizer
from joseph_mini.trading.target_execution import (
    UnsupportedSpotExecutionError,
    execution_bars,
    is_spot_observation,
    plan_target_execution,
    plan_target_legs,
    validate_spot_opportunity,
)

__all__ = [
    "AllocationRequest",
    "CostInputs",
    "CostRecord",
    "DayResult",
    "ExpiryExitError",
    "IntradayContext",
    "ObservedFill",
    "OrderAction",
    "SettledAccount",
    "SettledPosition",
    "TargetCallback",
    "TradingDayEngine",
    "opening_margin",
    "replay_day",
]


class CostRecord(Protocol):
    @property
    def symbol(self) -> str: ...

    @property
    def trading_date(self) -> date: ...

    @property
    def rate(self) -> float: ...

    @property
    def fixed_per_lot(self) -> float: ...

    @property
    def multiplier(self) -> float: ...


class ExpiryExitError(ValueError):
    """A known expiry would leave the next session with an ineligible position."""


class CostInputs(Protocol):
    def cost(self, symbol: str, trading_day: date, at: datetime) -> CostRecord: ...


class _ExecutionPlanningPort:
    features: tuple[str, ...] = ("single-physical",)
    owner_needs: tuple[str, ...] = ()

    def __init__(self, execution: Any) -> None:
        self._execution = execution
        self.algo_id = getattr(execution, "algo_id", "immediate")
        self.features = getattr(execution, "features", ("single-physical",))
        self.owner_needs = getattr(execution, "owner_needs", ())
        self._views: Mapping[datetime, joseph_exec.AsOfView] = {}
        self.orders: dict[str, PhysicalOrder] = {}

    def set_views(self, views: Mapping[datetime, joseph_exec.AsOfView]) -> None:
        self._views = dict(views)

    def plan(
        self,
        order: LogicalOrder,
        *,
        trigger: PlanningTrigger,
        at: datetime,
        state: PlanningState | None = None,
        remainder: float | None = None,
    ) -> PlanResult:
        command = OrderCommand.model_validate(order.model_dump(exclude={"decision_id", "leg"}))
        planned = joseph_exec.PlannedOrder(command, order.decision_id, order.leg)
        view = self._views.get(order.as_of if trigger == "decision" else at)
        batch_plan = getattr(self._execution, "plan_batch", None)
        if batch_plan is not None and "split" in self.features:
            from dataclasses import asdict

            if trigger == "decision":
                batch = batch_plan(planned, data=view)
            else:
                if state is None:
                    raise ValueError("later planning requires state")
                later_state = joseph_exec.LaterCallState(
                    state.logical_order_id,
                    state.requested_quantity,
                    state.filled_quantity,
                    state.remaining_quantity,
                    state.in_flight_orders,
                    state.admitted_reports,
                    remainder,
                )
                batch = self._execution.plan_later(
                    planned, state=later_state, trigger=trigger, clock=at, data=view
                )
            result = PlanResult(
                tuple(PhysicalOrder.model_validate(asdict(child)) for child in batch.children),
                batch.next_wakeup,
            )
            self.orders.update((child.order_id, child) for child in result.orders)
            return result
        plan = getattr(self._execution, "plan", None)
        if plan is None:
            commands: list[OrderCommand] = []
            self._execution.execute(planned, data=view, submit=commands.append)
            fields = (
                "order_id",
                "symbol",
                "side",
                "offset",
                "type",
                "quantity",
                "price",
                "as_of",
                "after",
            )
            if len(commands) != 1 or any(
                getattr(commands[0], field) != getattr(command, field) for field in fields
            ):
                raise joseph_exec.ExecutionRefused(
                    "legacy execution must emit one unchanged command"
                )
            children = [
                PhysicalOrder.model_validate({**c.model_dump(), "logical_order_id": order.order_id})
                for c in commands
            ]
        else:
            from dataclasses import asdict

            children = [
                PhysicalOrder.model_validate(asdict(child)) for child in plan(planned, data=view)
            ]
        self.orders.update((child.order_id, child) for child in children)
        return PlanResult(tuple(children))


@dataclass(frozen=True, slots=True)
class _Submit:
    """An order to submit now, with the orders that must fill before it is placed."""

    order: Order
    bar: Bar
    after: tuple[str, ...] = ()
    decision_id: str | None = None
    leg: int = 0
    release: datetime | None = None


@dataclass(frozen=True, slots=True)
class _ClockEnd:
    at: datetime


@dataclass(frozen=True, slots=True)
class _Wake:
    """One owner step at a pending child deadline or planner wake-up."""

    at: datetime


@dataclass(frozen=True, slots=True)
class DayResult:
    orders: tuple[OrderSnapshot, ...]
    fills: tuple[Fill, ...]
    positions: tuple[Position, ...]
    entries: tuple[LedgerEntry, ...]
    capital: float
    settlement_pnl: float
    account_margin: float
    allocations: tuple[AllocationRequest, ...] = ()
    actions: tuple[OrderAction, ...] = ()
    logical_orders: tuple[LogicalOrderSummary, ...] = ()
    remainders: tuple[RemainderRecord, ...] = ()
    physical_logical_ids: Mapping[str, str | None] = field(default_factory=dict)
    margin_basis: AccountMarginBasis = "cffex_index_larger_side"
    settlement_timestamp: datetime | None = None
    available_cash: float | None = None
    cash: float | None = None
    market_value: float | None = None
    receivables: float | None = None
    sizing: tuple[SizingRecord, ...] = ()
    corporate_actions: tuple[dict[str, Any], ...] | None = None


@dataclass(frozen=True, slots=True)
class ObservedFill:
    """Detached execution facts available to an intraday decision."""

    timestamp: datetime
    fill_id: str
    order_id: str
    symbol: str
    side: str
    offset: str
    quantity: float
    price: float
    fee: float | None


@dataclass(frozen=True, slots=True)
class SettledPosition:
    symbol: str
    direction: str
    quantity: float
    margin: float


@dataclass(frozen=True, slots=True)
class SettledAccount:
    """Detached futures account after settlement and before this session's targets."""

    trading_date: date
    as_of: datetime
    settled_at: datetime
    positions: tuple[SettledPosition, ...]
    pending_orders: tuple[OrderSnapshot, ...]
    pending_cancellations: tuple[str, ...]
    fills: tuple[ObservedFill, ...]
    margin_basis: AccountMarginBasis
    occupied_margin: float
    frozen_margin: float
    available_funds: float
    net_equity: float


@dataclass(frozen=True, slots=True)
class IntradayContext:
    """A decision at a closed bar, after draining earlier orders and before new orders."""

    trading_date: date
    as_of: datetime
    opportunity_index: int
    symbol: str
    close: float
    planned_quantity: float
    current_long: float
    current_short: float
    fills: tuple[ObservedFill, ...]
    available_cash: float | None = None
    funded_equity: Decimal | None = None


TargetCallback = Callable[[IntradayContext], float]


def _dividend_amount(units: float, cash_per_unit: float) -> float:
    """Accrue the same decimal amount that the payment ledger will read."""
    exact = Fraction(str(units)) * Fraction(str(cash_per_unit))
    try:
        amount = float(exact)
    except OverflowError as exc:
        raise ValueError("unrepresentable dividend amount") from exc
    if Fraction(str(amount)) != exact:
        raise ValueError("unrepresentable dividend amount")
    return amount


def replay_day(
    *,
    trading_date: date,
    events: Sequence[tuple[Order, Bar]],
    initial_capital: float,
    multiplier: float | Mapping[str, float],
    margin_rate: MarginRate | Mapping[str, MarginRate],
    cost_inputs: CostInputs,
    settlement_price: float | Mapping[str, float],
    settlement_timestamp: datetime,
    margin_rates: Mapping[str, MarginRate] | None = None,
    should_submit: Callable[[Order, Bar, tuple[Fill, ...]], bool] | None = None,
    _ledger: LedgerStore | None = None,
    _positions: PositionManager | None = None,
    _gateway: _CountingSession,
    _feed: GatewayFeed,
    _owner: OrderOwner | None = None,
    _session_admission: bool = False,
    _session_windows: tuple[PhysicalSession, ...] | None = None,
    _finalize: bool = False,
    _liquidation_timestamp: datetime | None = None,
    _target: tuple[Sequence[tuple[str, float, set[str], Mapping[str, Bar]]], set[str]]
    | None = None,
    _next_open: bool = False,
    _next_close: bool = False,
    _funded: bool = False,
    _due_distributions: Sequence[tuple[str, float]] = (),
    _overdue_distributions: Sequence[tuple[str, float]] = (),
    _decision_bars_to_feed: bool = True,
    _decision_times: Sequence[datetime] | None = None,
    _on_settled: Callable[[SettledAccount], None] | None = None,
    _submissions: Sequence[tuple[datetime, datetime]] | None = None,
    _arrivals: Mapping[tuple[str, datetime], datetime] | None = None,
    _admission_day: date | None = None,
    _expiring_symbols: frozenset[str] = frozenset(),
    _remaining_margin_rate: Callable[[str], MarginRate] | None = None,
    _post_settlement_rates: Mapping[str, MarginRate] | None = None,
    _bars: Sequence[Mapping[str, Bar]] | None = None,
    _economic_updates: Mapping[datetime, Mapping[str, float]] | None = None,
    _on_opportunity: TargetCallback | None = None,
    _resize_target: Callable[[int, str, float, bool, bool], float] | None = None,
    _post_settlement_resize_target: Callable[[int, str, float, bool, bool, float], float]
    | None = None,
    _execution: joseph_exec.Execution | None = None,
    _decision_views: Mapping[datetime, joseph_exec.AsOfView] | None = None,
    _owner_touched: list[bool] | None = None,
    _logical_ids: list[str] | None = None,
    _planner: _ExecutionPlanningPort | None = None,
    _fill_history: dict[str, OrderSnapshot] | None = None,
    _integer_lots: bool = False,
    _leverage_limit: float | None = None,
    _sizer: PositionSizer | None = None,
    _lot_size: int | None = None,
    _snapshot: list[dict[str, float] | None] | None = None,
    _owner_wakeups: bool = False,
    _account_id: str | None = None,
    _gateway_trusted: bool = False,
    _intraday_driver: Callable[[IntradayReplayPort], None] | None = None,
    _intraday_start: datetime | None = None,
    _intraday_symbols: tuple[str, ...] = (),
    _intraday_final_window: bool = False,
    _intraday_terms: Mapping[str, Any] | None = None,
    _intraday_marks: dict[str, tuple[BatchRiskMark, datetime]] | None = None,
) -> DayResult:
    """Replay index futures with scalar or per-contract fill economics."""
    if not isinstance(_gateway, _CountingSession):
        _gateway = _CountingSession(_gateway)
    if _intraday_driver is not None:
        if (
            _intraday_start is None
            or _intraday_start > settlement_timestamp
            or _intraday_start.utcoffset() is None
            or settlement_timestamp.utcoffset() is None
            or _intraday_start.tzinfo != settlement_timestamp.tzinfo
            or not _intraday_symbols
            or events
            or _target is not None
            or _owner_wakeups
            or _funded
            or not _gateway_trusted
            or _intraday_terms is None
        ):
            raise ValueError("unsupported or incomplete intraday driver configuration")
        if _gateway.calls and not _gateway._checked_tick:
            raise ValueError("cannot select checked tick after gateway activity")
        if _gateway._fee_binding is None:
            raise ValueError("checked frozen fee window is unavailable")
        _gateway._fee_binding.verify(_intraday_start)
        _gateway._fee_binding.verify(settlement_timestamp)
        if _intraday_final_window != (settlement_timestamp == _gateway._fee_binding.checked_end):
            raise ValueError("checked final window does not match the admitted boundary")
        _gateway._checked_tick = True
        _gateway._risk_terms = _intraday_terms
        # Tick economics bind both fills and settlement to the same daily terms.
        if margin_rates is not None:
            margin_rate = margin_rates = dict(margin_rates)
    if not isfinite(initial_capital) or initial_capital < 0:
        raise ValueError("invalid economics")
    if _sizer is not None and (
        _on_opportunity is not None
        or _resize_target is not None
        or _post_settlement_resize_target is not None
    ):
        raise ValueError("sized targets cannot also use an intraday or resize callback")
    if _funded and _sizer is None:
        raise ValueError("funded targets require a position sizer")
    if _sizer is not None and (
        isinstance(_lot_size, bool) or type(_lot_size) is not int or _lot_size <= 0
    ):
        raise ValueError("sized targets require a declared positive integer trading unit")
    if (
        _target is None
        and not events
        and _intraday_driver is None
        and (_positions is None or not _positions.get_all_positions())
    ):
        raise ValueError("at least one event or carried position is required")
    symbols = {order.symbol for order, _ in events}
    symbols.update(_intraday_symbols)
    if _target is not None:
        symbols.update(
            bar.symbol for _, _, _, bars in _target[0] for bar in execution_bars(bars.values())
        )
    if _positions is not None:
        symbols.update(position.symbol for position in _positions.get_all_positions())
    if _owner is not None:
        symbols.update(getattr(_owner, "open_symbols", lambda: frozenset())())
    multipliers: dict[str, float] = {}
    fill_rates: dict[str, MarginRate] = {}
    for symbol in symbols:
        try:
            m = multiplier[symbol] if isinstance(multiplier, Mapping) else multiplier
            r = margin_rate[symbol] if isinstance(margin_rate, Mapping) else margin_rate
        except KeyError as exc:
            raise ValueError("missing per-contract economics") from exc
        try:
            valid = (
                isfinite(m)
                and m > 0
                and all(isfinite(value) and 0 <= value <= 1 for value in margin_rate_values(r))
            )
        except TypeError as exc:
            raise ValueError("invalid economics") from exc
        if not valid:
            raise ValueError("invalid economics")
        multipliers[symbol], fill_rates[symbol] = m, r
    final_multipliers = multipliers.copy()
    if any(
        not isfinite(value) or value <= 0
        for updates in (_economic_updates or {}).values()
        for value in updates.values()
    ):
        raise ValueError("invalid economics")
    basis: AccountMarginBasis = "cffex_index_larger_side"
    if _uses_gross_margin(symbols):
        if not _integer_lots and not (
            _intraday_driver is not None and _gateway._host_constructed_checked
        ):
            raise ValueError("unsupported symbol for CFFEX index margin")
        # No cross-contract offsets assumed for other or mixed futures books.
        basis = "gross"
    if isinstance(settlement_price, Mapping):
        prices = settlement_price
    elif len(symbols) <= 1:
        prices = dict.fromkeys(symbols, settlement_price)
    else:
        raise ValueError("multiple contracts require per-symbol settlement prices")
    for symbol in symbols:
        if (
            symbol not in prices
            or isinstance(prices[symbol], bool)
            or not isfinite(prices[symbol])
            or prices[symbol] <= 0
        ):
            raise ValueError("valid settlement price required for each contract")
        if margin_rates is None or symbol not in margin_rates:
            raise ValueError("authoritative settlement margin rate is required")
        rate = margin_rates[symbol]
        if _funded:
            if (
                not _integer_lots
                or _next_open
                or _submissions is not None
                or _economic_updates
                or any(margin_rate_values(rate))
                or any(margin_rate_values(fill_rates[symbol]))
                or multipliers[symbol] != 1
            ):
                raise ValueError("invalid funded instrument economics")
        elif any(not isfinite(value) or not 0 < value <= 1 for value in margin_rate_values(rate)):
            raise ValueError("invalid settlement margin rate")
    for mapping in _bars or ():
        for bar in mapping.values():
            if is_spot_observation(bar):
                raise UnsupportedSpotExecutionError("spot minutes cannot be execution bars")
            if bar.trading_date != trading_date or bar.timestamp > settlement_timestamp:
                raise ValueError(
                    "contract bars must belong to the trading day and precede settlement"
                )
    previous = None
    for order, bar in events:
        if (
            bar.symbol != order.symbol
            or bar.trading_date != trading_date
            or order.order_type != "MARKET"
            or order.price is not None
            or order.target_leg is not None
            or order.intent_kind is not None
            or order.intent_source is not None
            or order.origin_order_id is not None
            or order.metadata
            or order.timestamp != bar.timestamp
            or not isfinite(order.quantity)
            or not isfinite(bar.close)
            or not isfinite(bar.volume)
            or bar.close <= 0
            or bar.volume < 0
        ):
            raise ValueError("unsupported order or bar")
        try:
            if (
                previous is not None and bar.timestamp < previous
            ) or bar.timestamp > settlement_timestamp:
                raise ValueError("events must be ordered before settlement")
        except TypeError as exc:
            raise ValueError("incompatible timestamps") from exc
        previous = bar.timestamp

    ledger = (
        _ledger
        if _ledger is not None
        else LedgerStore(
            initial_capital,
            init_timestamp=events[0][1].timestamp
            if events
            else _intraday_start or settlement_timestamp,
        )
    )
    positions = _positions if _positions is not None else PositionManager()
    if _gateway._checked_tick:
        ledger.enable_checked_precision()
        positions.enable_checked_precision()
    accounting = FuturesFillAccounting(
        ledger=ledger, position_manager=positions, margin_basis=basis, funded=_funded
    )
    planner = _planner or (_ExecutionPlanningPort(_execution) if _execution is not None else None)
    if planner is not None:
        planner.features = getattr(_execution, "features", ("single-physical",))
        planner.owner_needs = getattr(_execution, "owner_needs", ())
        planner.set_views(_decision_views or {})
    owner = (
        _owner
        if _owner is not None
        else open_order_owner(
            "mini-reference",
            session=_gateway.owner_port if _gateway._checked_tick else _gateway,
            planner=planner,
        )
    )
    context = MiniDayContext(
        trading_date,
        ledger,
        positions,
        accounting,
        multipliers,
        fill_rates,
        cost_inputs,
        _next_open,
        _session_admission,
        _target is not None,
        funded=_funded,
        next_close=_next_close,
        integer_lots=_integer_lots,
        leverage_limit=_leverage_limit,
        margin_basis=basis,
        lot_size=_lot_size,
        owner_timers=_owner_wakeups,
    )
    if _intraday_driver is not None and _intraday_marks is not None:
        assert _intraday_start is not None
        if any(
            visible > _intraday_start or mark.source_time > visible
            for mark, visible in _intraday_marks.values()
        ):
            raise ValueError("carried mark is not yet visible")
        context.intraday_marks.update(_intraday_marks)
    begin_day = getattr(owner, "begin_day", None)
    allocation = FillAllocation(context, batched=begin_day is None)
    bind_economics = getattr(_gateway, "bind_fill_economics", None)
    bound = False
    bind_batch_account = getattr(owner, "bind_batch_account", None)
    last_pushed: datetime | None = None
    fills = context.fills
    snapshots = context.snapshots
    allocations = context.allocations
    actions = context.actions
    latest = context.latest_bars
    admitted_meta: dict[str, tuple[str, OrderSide, OrderOffset]] = {}
    published_reports: set[str] = set()
    is_split = planner is not None and "split" in planner.features
    logical_ids = list(_logical_ids or ())
    remainders: list[RemainderRecord] = []
    physical_logical_ids: dict[str, str | None] = {}
    external_orders: dict[str, OrderSnapshot] = {}
    observed_checked_reports = set(_gateway._reports_by_id)
    settled_equity: float | None = None

    def resized(index: int, symbol: str, quantity: float, active: bool, pending: bool) -> float:
        if _post_settlement_resize_target is not None:
            if settled_equity is None:
                raise ValueError("post-settlement sizing requires settled equity")
            return _post_settlement_resize_target(
                index, symbol, quantity, active, pending, settled_equity
            )
        return (
            _resize_target(index, symbol, quantity, active, pending)
            if _resize_target is not None
            else quantity
        )

    def collect_planned(at: datetime) -> None:
        if planner is None:
            return
        for physical in planner.orders.values():
            if is_split:
                physical_logical_ids[physical.order_id] = physical.logical_order_id
            if begin_day is None:
                admitted_meta[physical.order_id] = (physical.symbol, physical.side, physical.offset)

    def observed_order(order_id: str, status: OrderStatus, reason: str | None = None) -> None:
        physical = planner.orders.get(order_id) if planner is not None else None
        if order_id not in external_orders and _fill_history is not None:
            previous_snapshot = _fill_history.get(order_id)
            if previous_snapshot is not None:
                external_orders[order_id] = previous_snapshot
        if physical is not None and order_id not in external_orders:
            external_orders[order_id] = OrderSnapshot(
                order_id,
                physical.symbol,
                physical.side,
                physical.offset,
                require_fixed_quantity(physical.quantity),
                status,
                reason=reason,
                submitted_at=physical.as_of,
            )

    def advance(at: datetime, *, window_end: bool = False, reconcile_only: bool = False) -> None:
        if _gateway._risk_owner is not None and not reconcile_only:
            advance(at, reconcile_only=True)
        if _owner_touched is not None:
            _owner_touched[0] = True
        _gateway._clock = at
        marks = {symbol: bar.close for symbol, bar in latest.items()}
        marks.update({symbol: item[0].price for symbol, item in context.intraday_marks.items()})
        if reconcile_only:
            previous_drains = _gateway._report_drains
            _gateway.begin_report_reconcile()
            _gateway._reconciling = True
            try:
                result = owner.reconcile_reports(at=at, marks=marks)  # type: ignore[attr-defined]
            except BaseException:
                _gateway.end_report_reconcile(previous_drains, failed=True)
                raise
            else:
                _gateway.end_report_reconcile(previous_drains)
            finally:
                _gateway._reconciling = False
            if result.actions or result.refused:
                raise ValueError("report reconciliation cannot schedule or publish actions")
            if _gateway._risk_failed:
                raise ValueError("checked gateway session has failed")
        else:
            result = owner.step(at=at, marks=marks, window_end=window_end)
            collect_planned(at)
        if _gateway._risk_owner is not None and _gateway._risk_failed:
            raise ValueError("checked gateway session has failed")
        if is_split:
            remainders.extend(result.remainders)
            physical_logical_ids.update(
                (item.physical_order_id, item.logical_order_id) for item in result.remainders
            )
            physical_logical_ids.update(getattr(owner, "physical_logical_ids", None) or {})
        if begin_day is not None:
            return
        for placement in result.placed:
            observed_order(placement.order_id, "ACCEPTED")
            placement_snapshot = external_orders.get(placement.order_id)
            if placement_snapshot is None:
                raise ValueError("cannot attribute placement without an external order")
            if (
                placement_snapshot.placed_at is not None
                and placement_snapshot.placed_at != placement.placed_at
            ):
                raise ValueError("conflicting placement clock")
            external_orders[placement.order_id] = replace(
                placement_snapshot, placed_at=placement.placed_at
            )
        describe = getattr(owner, "describe_order", None)
        metadata_by_order = {}
        unique_fills: dict[str, ExecutionReport] = {}
        for report in result.fills:
            previous = unique_fills.setdefault(report.report_id, report)
            if previous != report:
                raise ValueError("conflicting returned fill identity")
            if (
                _gateway._risk_owner is not None
                and _gateway._reports_by_id.get(report.report_id) != report
            ):
                raise ValueError("owner returned an undelivered or conflicting fill")
        batch_new = [
            report
            for report in unique_fills.values()
            if report.report_id not in published_reports
            and report.report_id not in _gateway._booked_fills
        ]
        if allocation.pending and len(allocation.pending) != len(batch_new):
            raise ValueError("fill count does not match gateway allocation")
        for report in batch_new:
            metadata = admitted_meta.get(report.order_id)
            if metadata is None and describe is not None:
                metadata = describe(report.order_id)
            metadata_by_order[report.order_id] = metadata
        unknown_fills = [
            report for report in batch_new if metadata_by_order[report.order_id] is None
        ]
        if unknown_fills and len(batch_new) != 1:
            raise ValueError("cannot attribute carried fill without owner.describe_order")
        initial_positions: dict[tuple[str, str], float] = {
            (p.symbol, p.direction): p.quantity for p in positions.get_all_positions()
        }
        for report in result.fills:
            if report.report_id in published_reports or report.report_id in _gateway._booked_fills:
                continue
            if report.trading_day != trading_date:
                raise ValueError("fill trading date differs from the replayed day")
            assert report.price is not None and report.quantity is not None
            metadata = metadata_by_order[report.order_id]
            if metadata is None:
                rows = {row.symbol: row for row in owner.snapshot().positions}
                deltas: dict[tuple[str, OrderSide, OrderOffset], float] = {}
                for symbol in {key[0] for key in initial_positions} | rows.keys():
                    row = rows.get(symbol)
                    for direction, value in (
                        ("LONG", row.current_long if row else 0.0),
                        ("SHORT", row.current_short if row else 0.0),
                    ):
                        if not isfinite(value):
                            raise ValueError(
                                "cannot attribute carried fill without owner.describe_order"
                            )
                        delta = value - initial_positions.get((symbol, direction), 0.0)
                        if abs(delta) <= 1e-9:
                            continue
                        if direction == "LONG":
                            key: tuple[str, OrderSide, OrderOffset] = (
                                (symbol, "BUY", "OPEN") if delta > 0 else (symbol, "SELL", "CLOSE")
                            )
                        else:
                            key = (
                                (symbol, "SELL", "OPEN") if delta > 0 else (symbol, "BUY", "CLOSE")
                            )
                        deltas[key] = abs(delta)
                if len(deltas) != 1 or abs(next(iter(deltas.values())) - report.quantity) > 1e-9:
                    raise ValueError("cannot attribute carried fill without owner.describe_order")
                metadata = next(iter(deltas))
            symbol, side, offset = metadata
            if report.fee is None:
                raise ValueError("fill fee is required")
            fill = Fill(
                fill_id=report.report_id,
                order_id=report.order_id,
                timestamp=report.venue_clock,
                trading_date=report.trading_day,
                symbol=symbol,
                side=side,
                offset=offset,
                fill_price=report.price,
                fill_quantity=report.quantity,
                fee=report.fee,
                reference_bar_open=None,
            )
            if allocation.pending:
                allocation.confirm(fill)
            positions.validate_fill_batch([fill], target_leg=None)
            accounting.apply(fill, multiplier=multipliers[symbol], margin_rate=fill_rates[symbol])
            fills.append(fill)
            if _gateway._checked_tick:
                if fill.timestamp > at:
                    raise ValueError("fill is newer than confirmation clock")
                context.fill_visible_at[fill.fill_id] = at
            published_reports.add(report.report_id)
            physical = planner.orders.get(report.order_id) if planner is not None else None
            if report.order_id not in external_orders and _fill_history is not None:
                previous_snapshot = _fill_history.get(report.order_id)
                if previous_snapshot is not None:
                    external_orders[report.order_id] = previous_snapshot
            if report.order_id not in external_orders:
                external_orders[report.order_id] = OrderSnapshot(
                    fill.order_id,
                    fill.symbol,
                    fill.side,
                    fill.offset,
                    require_fixed_quantity(physical.quantity)
                    if physical is not None
                    else fill.fill_quantity,
                    (
                        "FILLED"
                        if physical is None
                        or fill.fill_quantity >= require_fixed_quantity(physical.quantity) - 1e-9
                        else "PARTIAL"
                    ),
                    filled_quantity=fill.fill_quantity,
                    average_fill_price=fill.fill_price,
                    submitted_at=physical.as_of if physical is not None else None,
                    filled_at=fill.timestamp,
                )
            else:
                snapshot = external_orders[report.order_id]
                quantity = snapshot.filled_quantity + report.quantity
                value = (snapshot.average_fill_price or 0) * snapshot.filled_quantity
                external_orders[report.order_id] = replace(
                    snapshot,
                    filled_quantity=quantity,
                    average_fill_price=(value + report.price * report.quantity) / quantity,
                    status="FILLED" if quantity >= snapshot.quantity - 1e-9 else "PARTIAL",
                    filled_at=report.venue_clock,
                )
        if allocation.pending:
            raise ValueError("missing fill for gateway allocation")
        _gateway.acknowledge(result.fills)
        if _gateway._checked_tick and reconcile_only:
            for report_id, report in _gateway._reports_by_id.items():
                if report_id in observed_checked_reports:
                    continue
                observed_checked_reports.add(report_id)
                if report.kind not in ("placed", "cancel", "reject"):
                    continue
                observed_order(report.order_id, "ACCEPTED")
                confirmed_snapshot = external_orders.get(report.order_id)
                if confirmed_snapshot is None:
                    raise ValueError("cannot attribute confirmed order report")
                if report.kind == "placed":
                    if (
                        confirmed_snapshot.placed_at is not None
                        and confirmed_snapshot.placed_at != report.venue_clock
                    ):
                        raise ValueError("conflicting placement clock")
                    external_orders[report.order_id] = replace(
                        confirmed_snapshot, placed_at=report.venue_clock
                    )
                else:
                    status: OrderStatus = "CANCELLED" if report.kind == "cancel" else "REJECTED"
                    if confirmed_snapshot.status in ("FILLED", "CANCELLED", "REJECTED"):
                        raise ValueError("terminal report conflicts with order state")
                    external_orders[report.order_id] = replace(
                        confirmed_snapshot,
                        status=status,
                        reason=report.reason,
                        terminal_at=report.venue_clock,
                    )
        for refusal in result.refused:
            observed_order(refusal.order_id, "REJECTED", refusal.reason)
            refusal_snapshot = external_orders.get(refusal.order_id)
            if refusal_snapshot is not None:
                external_orders[refusal.order_id] = replace(
                    refusal_snapshot, status="REJECTED", reason=refusal.reason
                )
        for remainder in result.remainders:
            observed_order(remainder.physical_order_id, "CANCELLED", remainder.reason)
            remainder_snapshot = external_orders.get(remainder.physical_order_id)
            if remainder_snapshot is not None and not _gateway._checked_tick:
                external_orders[remainder.physical_order_id] = replace(
                    remainder_snapshot, status="CANCELLED", reason=remainder.reason
                )
        for action in result.actions:
            observed_order(
                action.order_id,
                "CANCELLED" if action.action == "cancel" else "ACCEPTED",
                action.reason,
            )
            action_snapshot = external_orders.get(action.order_id)
            if (
                action_snapshot is not None
                and action.action == "cancel"
                and not _gateway._checked_tick
            ):
                external_orders[action.order_id] = replace(
                    action_snapshot, status="CANCELLED", reason=action.reason
                )
            actions.append(
                OrderAction(
                    action.trading_date,
                    action.timestamp,
                    action.order_id,
                    action.decision_id or "",
                    action.action,
                    action.reason,
                    action.required_margin or 0.0,
                    action.available_margin or 0.0,
                )
            )

    def execution_events() -> Generator[
        str | _Submit | _Wake | _ClockEnd, AdmissionResult | None, None
    ]:
        """Push each moment's bars, then yield its submissions in decision-time order."""
        nonlocal last_pushed
        if _target is None:
            for _, grouped in groupby(events, key=lambda event: event[1].timestamp):
                same_time = list(grouped)
                _gateway._clock = same_time[0][1].timestamp
                for observed in {bar.symbol: bar for _, bar in same_time}.values():
                    _feed.push(observed)
                    context.execution_bars.add((observed.symbol, observed.timestamp))
                    latest[observed.symbol] = observed
                    observe = getattr(owner, "observe_bar", None)
                    if observe is not None:
                        observe(observed)
                    last_pushed = observed.timestamp
                yield "drain"
                for order, bar in same_time:
                    yield _Submit(order, bar)
                if _gateway._risk_owner is not None:
                    yield _ClockEnd(same_time[0][1].timestamp)
            return
        opportunities, used_ids = _target

        decisions: dict[
            datetime, list[tuple[int, tuple[str, float, set[str], Mapping[str, Bar]]]]
        ] = {}
        for row in enumerate(opportunities):
            if _decision_times is not None:
                at = _decision_times[row[0]]
            elif _submissions is not None:
                at = _submissions[row[0]][1]
            else:
                at = next(iter(row[1][3].values())).timestamp
            decisions.setdefault(at, []).append(row)
        if isinstance(_on_settled, _SettledDecision):
            assert _decision_times is not None
            decisions.setdefault(_decision_times[0], [])
        arriving: dict[datetime, dict[tuple[str, datetime], Bar]] = {}
        for mapping in _bars or ():
            for bar in mapping.values():
                arrival = (
                    bar.timestamp
                    if _arrivals is None
                    else _arrivals.get((bar.symbol, bar.timestamp), bar.timestamp)
                )
                arriving.setdefault(arrival, {})[(bar.symbol, bar.timestamp)] = bar
        # Every bar of a moment is pushed once, before anything is decided at that moment.
        observed_fills: tuple[ObservedFill, ...] = ()
        updates = _economic_updates or {}
        timeline = decisions.keys() | arriving.keys() | updates.keys()
        if _decision_times is not None:
            timeline = timeline | {settlement_timestamp}
        if _submissions is not None:
            timeline = timeline | {release for release, _ in _submissions}
        dividend_only_stamp = bool(
            (_due_distributions or (_overdue_distributions and not timeline))
            and settlement_timestamp not in timeline
        )
        if dividend_only_stamp:
            timeline = timeline | {settlement_timestamp}
        pending_wakeups = getattr(owner, "pending_wakeups", None) if _owner_wakeups else None
        horizon = max((settlement_timestamp, *(_decision_times or ())))
        queue = sorted(timeline)
        if pending_wakeups is not None and queue:
            context.wake_from = queue[0]
        previous_stamp: datetime | None = None
        overdue = _overdue_distributions
        while True:
            ahead: set[datetime] = set()
            if pending_wakeups is not None:
                # An owner wake-up follows every bar, decision and submission of its moment;
                # times it adds are always later, so they join the timeline still ahead.
                if previous_stamp is not None and any(
                    at <= previous_stamp for at in pending_wakeups()
                ):
                    yield _Wake(previous_stamp)
                ahead = {
                    at
                    for at in pending_wakeups()
                    if (previous_stamp is None or at > previous_stamp) and at <= horizon
                }
                queue = sorted(set(queue) | ahead)
            if not queue:
                break
            batch_stamp = previous_stamp = queue.pop(0)
            _gateway._clock = batch_stamp
            if overdue:
                for code, amount in overdue:
                    ledger.append(EntryType.DIVIDEND, amount, symbol=code, timestamp=batch_stamp)
                overdue = ()
            if batch_stamp == settlement_timestamp:
                for code, amount in _due_distributions:
                    ledger.append(EntryType.DIVIDEND, amount, symbol=code, timestamp=batch_stamp)
                if dividend_only_stamp and batch_stamp not in ahead:
                    continue
            multipliers.update(updates.get(batch_stamp, {}))
            moment = arriving.get(batch_stamp, {})
            for _, (_, _, _, opportunity) in decisions.get(batch_stamp, ()):
                for bar in execution_bars(opportunity.values()):
                    if _arrivals is None and (
                        bar.timestamp == batch_stamp
                        or (_decision_times is not None and bar.timestamp <= batch_stamp)
                    ):
                        if _decision_bars_to_feed and bar.timestamp == batch_stamp:
                            moment[(bar.symbol, bar.timestamp)] = bar
                        else:
                            latest[bar.symbol] = bar
                            observe = getattr(owner, "observe_bar", None)
                            if observe is not None:
                                observe(bar)
            due = _gateway.due(batch_stamp) if _submissions is not None or _owner_wakeups else []
            moment_bars = list(moment.values())
            basket_order = getattr(owner, "cash_basket_order", None)
            purchases = basket_order() if _funded and callable(basket_order) else ()
            if _funded and _next_close:
                pending = getattr(owner, "pending_funded_buy_symbols", None)
                if not callable(pending):
                    raise ValueError("cash next_close requires ordered pending purchases")
                submitted = pending()
                buy_priority = {symbol: i for i, symbol in reversed(tuple(enumerate(submitted)))}
                if len(buy_priority) > 1:
                    if due:
                        raise ValueError("cash next_close cannot order concurrent timed releases")
                    groups = [symbol for symbol, _ in groupby(submitted)]
                    if len(groups) != len(set(groups)):
                        raise ValueError(
                            "cash next_close cannot order interleaved purchase symbols"
                        )
                    moment_bars.sort(key=lambda bar: buy_priority.get(bar.symbol, len(submitted)))
            if purchases:
                # All sales must settle before purchases draw on this rotation's budget.
                ranks = {symbol: i for i, symbol in enumerate(purchases)}
                moment_bars.sort(key=lambda bar: ranks.get(bar.symbol, -1))
            steps: list[Bar | OrderCommand] = list(moment_bars)
            if due:
                # A released order sees only the bars that opened before its submission;
                # a bar opening at or after it arrives once the order is with the gateway.
                steps = [
                    item
                    for _, _, item in sorted(
                        [(bar.open_time, 1, bar) for bar in moment.values()]
                        + [(command.as_of, 0, command) for command in due],
                        key=lambda entry: (entry[0], entry[1]),
                    )
                ]
            # The gateway matches pushed bars before it accepts new commands, so each switch
            # between bars and handed-over commands is drained.
            previous: type | None = None
            for step in steps:
                if previous is not None and previous is not type(step):
                    yield "drain"
                previous = type(step)
                if not isinstance(step, Bar):
                    if _gateway._risk_owner is not None:
                        yield "drain"
                    _gateway.hand_over(step, at=batch_stamp)
                    continue
                _feed.push(step)
                context.execution_bars.add((step.symbol, step.timestamp))
                latest[step.symbol] = step
                observe = getattr(owner, "observe_bar", None)
                if observe is not None:
                    observe(step)
                last_pushed = step.timestamp
            yield "drain"
            if _funded and (
                batch_stamp == settlement_timestamp
                or any(getattr(step, "is_opening_point", False) for step in steps)
            ):
                finish_open = getattr(owner, "finish_open", None)
                if finish_open is not None and finish_open(batch_stamp):
                    yield "drain"
            if _decision_times is not None and batch_stamp == settlement_timestamp:
                yield "settle"
            batch = decisions.get(batch_stamp)
            if batch is None:
                if _gateway._risk_owner is not None:
                    yield _ClockEnd(batch_stamp)
                continue
            if _on_opportunity is not None or _on_settled is not None:
                # A batch of simultaneous targets shares one snapshot. No order from
                # this batch can affect a sibling, including under same_close.
                new_fills = fills[len(observed_fills) :]
                if any(fill.timestamp > batch_stamp for fill in new_fills):
                    raise ValueError("future fill at an intraday decision")
                observed_fills += tuple(
                    ObservedFill(
                        fill.timestamp,
                        fill.fill_id,
                        fill.order_id,
                        fill.symbol,
                        fill.side,
                        fill.offset,
                        fill.fill_quantity,
                        fill.fill_price,
                        fill.fee,
                    )
                    for fill in new_fills
                )
            if _on_settled is not None:
                if isinstance(_on_settled, _SettledDecision):
                    # Terms may become visible between settlement and the decision.
                    _opening_terms(
                        context,
                        owner,
                        fill_rates,
                        _admission_day,
                        _post_settlement_rates,
                        _remaining_margin_rate,
                    )
                    for valuation in _on_settled.marks:
                        latest[valuation.symbol] = valuation
                _on_settled(
                    _account_snapshot(
                        context,
                        owner,
                        batch_stamp,
                        settlement_timestamp,
                        settled_equity,
                        observed_fills,
                        check_funds=isinstance(_on_settled, _SettledDecision),
                    )
                )
            if isinstance(_on_settled, _SettledDecision):
                plan = _on_settled.plan
                assert plan is not None
                symbols.update(
                    _on_settled.admit(context, owner, fill_rates, batch_stamp, settlement_timestamp)
                )
                # The result keeps the settlement basis; admission uses context.margin_basis.
                final_multipliers.update(plan.multiplier)
                opportunities = plan.opportunities
                batch = list(enumerate(opportunities))
                if not batch:
                    if _gateway._risk_owner is not None:
                        yield _ClockEnd(batch_stamp)
                    continue
            if _on_opportunity is not None:
                holdings = {p.symbol: p for p in owner.snapshot().positions}
                adjusted = []
                for index, (symbol, quantity, managed, opportunity) in batch:
                    if symbol not in opportunity or opportunity[symbol].timestamp != batch_stamp:
                        raise ValueError("missing or misaligned intraday target bar")
                    held_now = holdings.get(symbol)
                    decision = IntradayContext(
                        trading_date,
                        batch_stamp,
                        index,
                        symbol,
                        opportunity[symbol].close,
                        quantity,
                        held_now.current_long if held_now else 0.0,
                        held_now.current_short if held_now else 0.0,
                        observed_fills,
                        ledger.balance() if _funded else None,
                        (
                            Decimal(str(ledger.balance()))
                            + sum(
                                Decimal(str(p.current_long))
                                * Decimal(str(opportunity[p.symbol].close))
                                for p in holdings.values()
                            )
                            if _funded
                            else None
                        ),
                    )
                    target = _on_opportunity(decision)
                    if (
                        isinstance(target, bool)
                        or not isinstance(target, (int, float))
                        or not isfinite(target)
                    ):
                        raise ValueError("intraday target quantity must be finite")
                    adjusted.append((index, (symbol, float(target), managed, opportunity)))
                batch = adjusted
            executable = []
            for index, (symbol, quantity, managed, opportunity) in batch:
                if is_spot_observation(opportunity.get(symbol)):
                    if quantity != 0:
                        raise UnsupportedSpotExecutionError.for_target(symbol, quantity)
                    allocations.append(
                        AllocationRequest(index, symbol, quantity, None, "spot observation only")
                    )
                else:
                    executable.append((index, (symbol, quantity, managed, opportunity)))
            if not (batch := executable):
                continue
            admitted: list[tuple[int, str, float, set[str], Mapping[str, Bar]]] = []
            increases: list[WeightTarget] = []
            if _session_admission and blocks_target(batch_stamp, _session_windows):
                allocations.extend(
                    AllocationRequest(index, symbol, quantity, None, "session admission window")
                    for index, (symbol, quantity, _, _) in batch
                )
                continue
            if isinstance(owner, WeightTargetOwner):
                active = bool(positions.get_all_positions())
                pending = any(owner.has_open_order(item) for item in symbols)
                requests: list[WeightTarget] = []
                seen: set[str] = set()
                scopes: set[str] = set()
                marks = {key: item.close for key, item in latest.items()}
                for index, (symbol, quantity, managed, opportunity) in batch:
                    if symbol in seen or managed & scopes:
                        raise ValueError("overlapping targets in allocation batch")
                    seen.add(symbol)
                    scopes.update(managed)
                    if symbol not in opportunity:
                        raise ValueError(f"missing bar for {symbol}")
                    marks[symbol] = opportunity[symbol].close
                    quantity = resized(index, symbol, quantity, active, pending)
                    requests.append(
                        WeightTarget(
                            index, symbol, float(quantity), tuple(sorted(managed)), trading_date
                        )
                    )
                if _sizer is not None:
                    assert _lot_size is not None
                    if _funded:
                        requests = _funded_requests(
                            _sizer,
                            requests,
                            marks=marks,
                            at=batch_stamp,
                            ledger=ledger,
                            holdings=owner.snapshot().positions,
                            multipliers=multipliers,
                            lot_size=_lot_size,
                            owner=owner,
                            costs=context.cost,
                            snapshot=_snapshot if _snapshot is not None else [None],
                            trace=sizing,
                        )
                    else:
                        open_positions = positions.get_all_positions()
                        for position in open_positions:
                            mark = latest.get(position.symbol)
                            multiplier = multipliers.get(position.symbol)
                            if (
                                mark is None
                                or mark.timestamp != batch_stamp
                                or not isfinite(mark.close)
                                or mark.close <= 0
                                or multiplier is None
                                or not isfinite(multiplier)
                                or multiplier <= 0
                            ):
                                raise ValueError(
                                    f"missing or invalid decision-time futures mark or multiplier "
                                    f"for {position.symbol} at {batch_stamp.isoformat()}"
                                )
                        requests = _sized_requests(
                            _sizer,
                            requests,
                            marks=marks,
                            at=batch_stamp,
                            ledger=ledger,
                            holdings=owner.snapshot().positions,
                            multipliers=multipliers,
                            lot_size=_lot_size,
                            owner=owner,
                            costs=context.cost,
                            trace=sizing,
                            unrealized_pnl=sum(
                                (marks[p.symbol] - p.avg_price)
                                * p.quantity
                                * multipliers[p.symbol]
                                * (1 if p.direction == "LONG" else -1)
                                for p in open_positions
                            ),
                        )

                def admit(
                    batch: list[WeightTarget],
                    *,
                    marks: Mapping[str, float] = marks,
                    at: datetime = batch_stamp,
                    opportunities: Sequence[
                        tuple[str, float, set[str], Mapping[str, Bar]]
                    ] = opportunities,
                ) -> list[tuple[int, str, float, set[str], Mapping[str, Bar]]]:
                    results = owner.admit_weight_targets(tuple(batch), marks=marks, at=at)
                    if not isinstance(results, tuple) or len(results) != len(batch):
                        raise ValueError("invalid weight admission count")
                    accepted: list[tuple[int, str, float, set[str], Mapping[str, Bar]]] = []
                    for target_request, result in zip(batch, results, strict=True):
                        if (
                            not isinstance(result, WeightAdmission)
                            or result.opportunity_index != target_request.opportunity_index
                        ):
                            raise ValueError("invalid weight admission identity")
                        accepted_quantity = result.admitted_quantity
                        requested = target_request.quantity
                        if accepted_quantity is not None and (
                            type(accepted_quantity) not in (int, float)
                            or not isfinite(accepted_quantity)
                            or not min(0, requested) <= accepted_quantity <= max(0, requested)
                        ):
                            raise ValueError("invalid admitted weight quantity")
                        if accepted_quantity != requested and not (
                            isinstance(result.reason, str) and result.reason.strip()
                        ):
                            raise ValueError("missing weight admission reason")
                        index = target_request.opportunity_index
                        symbol, _, managed, opportunity = opportunities[index]
                        allocations.append(
                            AllocationRequest(
                                index, symbol, requested, accepted_quantity, result.reason
                            )
                        )
                        if accepted_quantity is not None:
                            accepted.append(
                                (index, symbol, accepted_quantity, managed, opportunity)
                            )
                    return accepted

                if _funded:
                    # One close in two phases: reductions confirm and credit cash
                    # first, then increases are admitted against the cash on hand.
                    held_at_close = {
                        row.symbol: float(row.current_long) for row in owner.snapshot().positions
                    }
                    prepare = getattr(owner, "prepare_linked_cash", None)
                    if prepare is not None:
                        prepare(requests, held_at_close)
                    admitted = admit(
                        [r for r in requests if r.quantity < held_at_close.get(r.symbol, 0.0)]
                    )
                    increases = [
                        r for r in requests if r.quantity >= held_at_close.get(r.symbol, 0.0)
                    ]
                else:
                    admitted = admit(requests)
            else:
                # Standalone day replays may supply an unbound order-only owner.
                snap = owner.snapshot()
                used_margin = sum(
                    item.margin_max
                    for item in snap.margins
                    if item.margin_max is not None and isfinite(item.margin_max)
                )
                available = max(0.0, ledger.balance() - used_margin)
                active = any(p.current_long > 0 or p.current_short > 0 for p in snap.positions)
                for index, (symbol, quantity, managed, opportunity) in batch:
                    if any(owner.has_open_order(item) for item in managed):
                        allocations.append(
                            AllocationRequest(index, symbol, quantity, None, "order pending")
                        )
                        continue
                    if _resize_target is not None or _post_settlement_resize_target is not None:
                        pending = any(owner.has_open_order(item) for item in symbols)
                        quantity = resized(index, symbol, quantity, active, pending)
                    requested = quantity
                    if symbol not in opportunity:
                        raise ValueError(f"missing bar for {symbol}")
                    covered = sum(
                        value
                        for p in snap.positions
                        if p.symbol == symbol
                        for value in (p.current_long if quantity > 0 else p.current_short,)
                        if isfinite(value)
                    )
                    bar = opportunity[symbol]
                    unit_margin = (
                        bar.close
                        * multipliers[symbol]
                        * leg_margin_rate(fill_rates[symbol], "LONG" if quantity > 0 else "SHORT")
                    )
                    config = context.cost(symbol, bar.timestamp)
                    unit_fee = bar.close * config.multiplier * config.rate + config.fixed_per_lot
                    if not isfinite(unit_margin) or not isfinite(unit_fee) or unit_fee < 0:
                        raise ValueError("allocation requires finite economics")
                    if quantity and unit_margin <= 0:
                        raise ValueError("allocation requires positive opening margin")
                    opening = (
                        min(max(0.0, abs(quantity) - covered), available / (unit_margin + unit_fee))
                        if quantity
                        else 0.0
                    )
                    target = min(abs(quantity), covered + opening)
                    quantity = target if quantity > 0 else -target
                    available = max(0.0, available - opening * (unit_margin + unit_fee))
                    admitted.append((index, symbol, quantity, managed, opportunity))
                    allocations.append(
                        AllocationRequest(
                            index,
                            symbol,
                            requested,
                            quantity,
                            None if quantity == requested else "capital, fee or margin allocation",
                        )
                    )

            def submit(
                opportunity_index: int,
                symbol: str,
                quantity: float,
                managed: set[str],
                opportunity: Mapping[str, Bar],
                decision_at: datetime = batch_stamp,
            ) -> Generator[_Submit, AdmissionResult | None, None]:
                hold = None
                if _submissions is not None:
                    hold = _submissions[opportunity_index][0]
                    hold = hold if hold > decision_at else None
                if _next_open or _next_close or _funded:
                    plan = plan_target_legs(
                        symbol=symbol,
                        target_quantity=quantity,
                        positions=getattr(owner, "held_positions", positions.get_all_positions)(),
                        managed_symbols=managed,
                    )
                    if (
                        planner is not None
                        and "split" in planner.features
                        and any(leg.offset != "OPEN" for leg in plan)
                        and any(leg.offset == "OPEN" for leg in plan)
                    ):
                        decision_id = f"{trading_date.isoformat()}#{opportunity_index}"
                        raise ValueError(
                            f"splitting algorithm {planner.algo_id!r} cannot execute "
                            f"dependent legs for decision {decision_id}"
                        )
                    closing_ids: list[str] = []
                    request = next(
                        a for a in allocations if a.opportunity_index == opportunity_index
                    )
                    closes_placed = True
                    for attempt, leg in enumerate(plan):
                        if leg.symbol not in opportunity:
                            raise ValueError(f"missing bar for {leg.symbol}")
                        current = opportunity[leg.symbol]
                        order_id = (
                            f"target-{trading_date.isoformat()}-{opportunity_index}-{attempt}"
                        )
                        if order_id in used_ids:
                            raise ValueError("order id already used")
                        used_ids.add(order_id)
                        candidate = Order(
                            order_id=order_id,
                            timestamp=decision_at,
                            symbol=leg.symbol,
                            side=leg.side,
                            offset=leg.offset,
                            quantity=leg.quantity,
                        )
                        if leg.offset == "OPEN" and not closes_placed:
                            allocations.append(
                                AllocationRequest(
                                    opportunity_index,
                                    leg.symbol,
                                    request.requested_quantity,
                                    None,
                                    "not submitted: a closing leg was not placed",
                                )
                            )
                        else:
                            admission = yield _Submit(
                                candidate,
                                current,
                                tuple(closing_ids),
                                f"{trading_date.isoformat()}#{opportunity_index}",
                                attempt,
                                hold,
                            )
                            accepted = bool(
                                admission and admission.admitted and not admission.refused
                            )
                            if accepted and candidate.offset != "OPEN":
                                assert admission is not None
                                closing_ids.extend(item.order_id for item in admission.admitted)
                            elif not accepted and leg.offset != "OPEN":
                                closes_placed = False
                    return
                attempt = 0
                while True:
                    plan = plan_target_execution(
                        symbol=symbol,
                        target_quantity=quantity,
                        positions=getattr(owner, "held_positions", positions.get_all_positions)(),
                        managed_symbols=managed,
                    )
                    if not plan:
                        break
                    leg = plan[0]
                    if leg.symbol not in opportunity:
                        raise ValueError(f"missing bar for {leg.symbol}")
                    current = opportunity[leg.symbol]
                    order_id = f"target-{trading_date.isoformat()}-{opportunity_index}-{attempt}"
                    if order_id in used_ids:
                        raise ValueError("order id already used")
                    used_ids.add(order_id)
                    candidate = Order(
                        order_id=order_id,
                        timestamp=current.timestamp,
                        symbol=leg.symbol,
                        side=leg.side,
                        offset=leg.offset,
                        quantity=leg.quantity,
                    )
                    previous_count = len(fills)
                    yield _Submit(
                        candidate,
                        current,
                        (),
                        f"{trading_date.isoformat()}#{opportunity_index}",
                        attempt,
                    )
                    if len(fills) == previous_count:
                        break
                    attempt += 1

            def sequence(
                items: list[tuple[int, str, float, set[str], Mapping[str, Bar]]],
            ) -> Iterable[tuple[int, str, float, set[str], Mapping[str, Bar]]]:
                return sorted(items) if _next_open or _next_close or _funded else items

            for item in sequence(admitted):
                yield from submit(*item)
            if increases:
                # Confirmed reductions have credited the ledger by now.
                for item in sequence(admit(increases)):
                    yield from submit(*item)
            if _funded:
                check = getattr(owner, "check_linked_submission", None)
                if check is not None:
                    check()
            if _gateway._risk_owner is not None:
                yield _ClockEnd(batch_stamp)
        if _finalize:
            final_timestamp = _liquidation_timestamp or settlement_timestamp
            last_bars = {
                symbol: bar for symbol, bar in latest.items() if bar.timestamp == final_timestamp
            }
            for position in positions.get_all_positions():
                # The independent opening feed excludes the closing mark.
                # Batch verifies that mark separately at the session close.
                separate_mark = (
                    _next_open
                    and _decision_times is not None
                    and _liquidation_timestamp is not None
                    and _feed._liquidation_bar_visible is not None
                )
                if (
                    not (_next_close or _funded or separate_mark)
                    and position.symbol not in last_bars
                ):
                    raise ValueError(f"missing final bar for {position.symbol}")
                if _feed._liquidation_bar_visible is not None and not (
                    _feed._liquidation_bar_visible(position.symbol, final_timestamp)
                ):
                    raise ValueError(f"invisible final bar for {position.symbol}")

    try:
        if bind_economics is not None:
            bound = bool(bind_economics(allocation))
        supports_review = getattr(_gateway, "supports_purchase_review", None)
        reviewer = getattr(owner, "review_purchase", None)
        enabled = bool(
            _funded
            and bound
            and callable(supports_review)
            and supports_review() is True
            and callable(reviewer)
        )
        if _funded and _next_close and not enabled:
            raise ValueError("cash next_close requires bound purchase review capability")
        if _funded and _next_close and not allocation.batched:
            close_resolver = getattr(owner, "_resolve_close_allocation", None)
            if not bound or not callable(close_resolver):
                raise ValueError("cash next_close requires bound close allocation identity")
            allocation.close_order_resolver = close_resolver
            context.close_allocation = allocation
        if (
            _funded
            and not enabled
            and any(
                getattr(bar, "is_opening_point", False) is True
                for group in _bars or ()
                for bar in group.values()
            )
        ):
            raise ValueError("opening points require bound purchase review capability")
        if _funded and getattr(owner, "requires_purchase_budget", False) and not enabled:
            raise ValueError("cash resizing requires a bound purchase reviewer")
        context.purchase_review_enabled = enabled
        if enabled:
            allocation.purchase_reviewer = reviewer
            allocation.purchase_budget = getattr(owner, "purchase_budget", None)
        if getattr(owner, "coherent_risk", False):
            if bind_batch_account is None:
                raise ValueError("coherent risk requires an account binding")
            if begin_day is not None:
                raise ValueError("coherent risk requires host-owned fill accounting")
        if begin_day is not None:
            begin_day(context)
        if bind_batch_account is not None:
            account_view = MiniBatchAccountView(context, account_id=_account_id)
            _gateway.bind_risk(owner, account_view)
            if _gateway._risk_owner is not None and not _gateway_trusted:
                raise ValueError("coherent risk requires the host-provided gateway session")
            if _gateway._risk_owner is not None and _owner_wakeups:
                raise ValueError("coherent risk does not support owner wakeups")
            if _intraday_driver is not None:
                assert _intraday_start is not None
                _gateway.verify_checked_fees(_intraday_start)
                account_view.verify_research_margins(_intraday_start)
            bind_batch_account(account_view)
        if _intraday_driver is not None:
            if _gateway._risk_owner is None or _intraday_start is None or planner is not None:
                raise ValueError("intraday driver requires a checked direct owner")

            def update_intraday_mark(
                symbol: str,
                price: float,
                source_time: datetime,
                at: datetime,
                exact: str | None = None,
            ) -> None:
                if symbol not in multipliers:
                    raise ValueError("intraday symbol was not admitted")
                previous_mark = context.intraday_marks.get(symbol)
                if previous_mark is not None and source_time < previous_mark[0].source_time:
                    raise ValueError("intraday mark source clock moved backwards")
                context.intraday_marks[symbol] = (BatchRiskMark(price, source_time, exact), at)

            intraday_refusals: dict[str, str] = {}
            cancellation_refusals: dict[str, str] = {}

            def submit_intraday(order: PhysicalOrder, at: datetime) -> AdmissionResult:
                if order.symbol not in multipliers:
                    raise ValueError("intraday symbol was not admitted")
                if order.deadline is not None and "deadline-cancel" not in owner.features:
                    raise ValueError("checked owner does not support deadlines")
                quantity = require_fixed_quantity(order.quantity)
                if not isfinite(quantity) or quantity <= 0 or not float(quantity).is_integer():
                    raise ValueError("checked intraday orders require positive whole lots")
                if order.offset == "OPEN" and not (
                    getattr(context.cost_inputs, "research_mode", None) == "im-b"
                    and getattr(context.cost_inputs, "research_availability_validated", None)
                    is True
                ):
                    # The current Tick terms schema has one scalar rate and no
                    # position hedge identity. It cannot prove the four required
                    # risk classes; do not infer one from a scalar rate.
                    reason = "tick margin class and four rates are not supported"
                    intraday_refusals[order.order_id] = reason
                    external_orders[order.order_id] = OrderSnapshot(
                        order.order_id,
                        order.symbol,
                        order.side,
                        order.offset,
                        quantity,
                        "REJECTED",
                        reason=reason,
                    )
                    return AdmissionResult(refused=(PhysicalRefusal(order.order_id, reason),))
                if order.offset == "OPEN":
                    required = {order.symbol} | {
                        position.symbol for position in positions.get_all_positions()
                    }
                    if any(
                        symbol not in context.intraday_marks
                        or context.intraday_marks[symbol][1] < _intraday_start
                        or context.intraday_marks[symbol][0].source_time < _intraday_start
                        for symbol in required
                    ):
                        raise ValueError("opening risk requires current-day marks")
                _gateway._verified_progress()
                _gateway.verify_checked_fees(at)
                check_risk_terms(
                    _intraday_terms, account_id=_account_id, command=order.as_command(), at=at
                )
                context.cost(order.symbol, at)
                if _owner_touched is not None:
                    _owner_touched[0] = True
                marks = {key: value[0].price for key, value in context.intraday_marks.items()}
                requested = order.model_copy(deep=True)
                _gateway.begin_checked_intent(requested.as_command(), at)
                try:
                    admission = owner.submit_physical(order, marks=marks, at=at)
                finally:
                    attempted, sent = _gateway.end_checked_intent()
                if _gateway._risk_failed:
                    raise ValueError("checked gateway session has failed")
                if (
                    not isinstance(admission, AdmissionResult)
                    or (
                        sent
                        and (
                            not attempted
                            or admission.admitted != (requested,)
                            or bool(admission.refused)
                        )
                    )
                    or (
                        not sent
                        and (
                            attempted
                            or bool(admission.admitted)
                            or len(admission.refused) != 1
                            or not isinstance(admission.refused[0], PhysicalRefusal)
                            or admission.refused[0].order_id != requested.order_id
                            or not isinstance(admission.refused[0].reason, str)
                            or not admission.refused[0].reason.strip()
                        )
                    )
                ):
                    _gateway._risk_failed = True
                    raise ValueError("intraday admission does not match checked submission")
                for item in admission.admitted:
                    admitted_meta[item.order_id] = (item.symbol, item.side, item.offset)
                    external_orders[item.order_id] = OrderSnapshot(
                        item.order_id,
                        item.symbol,
                        item.side,
                        item.offset,
                        require_fixed_quantity(item.quantity),
                        "ACCEPTED",
                        submitted_at=at,
                    )
                if not sent:
                    intraday_refusals[requested.order_id] = admission.refused[0].reason
                    external_orders[requested.order_id] = OrderSnapshot(
                        requested.order_id,
                        requested.symbol,
                        requested.side,
                        requested.offset,
                        require_fixed_quantity(requested.quantity),
                        "REJECTED",
                        reason=admission.refused[0].reason,
                    )
                return admission

            def active_intraday_orders() -> tuple[tuple[Any, ...], ...]:
                from joseph_mini.tick_strategy import TickActiveOrder

                facts = getattr(owner, "active_order_facts", None)
                if facts is None:
                    return ()
                if not callable(facts):
                    raise TypeError("invalid checked owner active order capability")
                rows = facts()
                if type(rows) is not tuple:
                    raise ValueError("invalid checked owner active orders")
                result = []
                for row in rows:
                    if type(row) is not tuple or len(row) != 8:
                        raise ValueError("invalid checked owner active order row")
                    fact = TickActiveOrder(*row)
                    describe = getattr(owner, "describe_order", None)
                    if (
                        not callable(describe)
                        or describe(fact.order_id) != (fact.symbol, fact.side, fact.offset)
                        or fact.order_id not in _gateway._sent_orders
                        or fact.symbol not in multipliers
                    ):
                        raise ValueError("active order is outside checked owner scope")
                    result.append(row)
                if len({row[0] for row in result}) != len(result):
                    raise ValueError("duplicate checked owner active order")
                return tuple(result)

            def cancel_intraday(order_id: str, at: datetime) -> None:
                _gateway._verified_progress()
                active = {row[0]: row for row in active_intraday_orders()}
                row = active.get(order_id)
                if row is None or row[6] == "CANCEL_PENDING":
                    cancellation_refusals[order_id] = "order is no longer cancellable"
                    return
                cancellation_refusals.pop(order_id, None)
                _gateway.begin_checked_cancel(order_id, at)
                try:
                    owner.cancel_order(order_id, reason="strategy cancellation", at=at)
                finally:
                    sent = _gateway.end_checked_cancel()
                if _gateway._risk_failed or not sent:
                    _gateway._risk_failed = True
                    raise ValueError("checked owner did not send requested cancellation")

            def snapshot_intraday(at: datetime) -> IntradayVisibleSnapshot:
                _gateway._verified_progress()
                view = _gateway._risk_view
                if view is None:
                    raise ValueError("account binding is unavailable")
                projection = view.risk_projection(at, symbols=tuple(sorted(context.intraday_marks)))
                margin_usage = view.margin_usage(owner, projection)
                if any(fill.timestamp > at for fill in fills):
                    raise ValueError("fill is newer than cutoff")
                visible_fills = tuple(
                    IntradayVisibleFill(
                        fill.fill_id,
                        fill.order_id,
                        fill.timestamp,
                        context.fill_visible_at[fill.fill_id],
                        fill.trading_date,
                        fill.symbol,
                        fill.side,
                        fill.offset,
                        fill.fill_price,
                        fill.fill_quantity,
                        fill.fee,
                    )
                    for fill in fills
                )
                return IntradayVisibleSnapshot(
                    projection,
                    visible_fills,
                    tuple(intraday_refusals.items()),
                    active_intraday_orders(),
                    tuple(cancellation_refusals.items()),
                    callable(getattr(owner, "active_order_facts", None)),
                    margin_usage,
                )

            def reject_physical(order: PhysicalOrder, reason: str) -> AdmissionResult:
                if order.order_id in external_orders or order.order_id in intraday_refusals:
                    raise ValueError("duplicate physical limit refusal")
                intraday_refusals[order.order_id] = reason
                external_orders[order.order_id] = OrderSnapshot(
                    order.order_id,
                    order.symbol,
                    order.side,
                    order.offset,
                    require_fixed_quantity(order.quantity),
                    "REJECTED",
                    reason=reason,
                )
                return AdmissionResult(refused=(PhysicalRefusal(order.order_id, reason),))

            port = IntradayReplayPort(
                start=_intraday_start,
                end=settlement_timestamp,
                final_window=_intraday_final_window,
                advance=_gateway.advance_checked,
                update_mark=update_intraday_mark,
                reconcile=lambda at: advance(at, reconcile_only=True),
                submit=submit_intraday,
                step=advance,
                finish=_gateway.finish_checked,
                snapshot=snapshot_intraday,
                cancel=cancel_intraday,
                advance_before=_gateway.advance_before_checked,
                update_mark_exact=update_intraday_mark,
                plan_auto=getattr(owner, "plan_automatic_offsets", None),
                classify_auto_refusal=getattr(owner, "classify_automatic_refusal", None),
                trading_day=trading_date,
                reject_physical=reject_physical,
                record_auto_refusal=lambda order_id, reason: intraday_refusals.__setitem__(
                    order_id, reason
                ),
            )
            _intraday_driver(port)
            port.close()

        def no_events() -> Generator[
            str | _Submit | _Wake | _ClockEnd, AdmissionResult | None, None
        ]:
            if False:
                yield "drain"

        event_stream = execution_events() if _intraday_driver is None else no_events()
        admission: AdmissionResult | None = None
        sizing: list[SizingRecord] = []
        settled_pnl: float | None = None
        last_risk_step: datetime | None = None
        risk_end_timestamp = (
            max((settlement_timestamp, *(_decision_times or ())))
            if _decision_times is not None
            else settlement_timestamp
        )
        while True:
            try:
                event = event_stream.send(admission)
            except StopIteration:
                break
            admission = None
            if isinstance(event, _ClockEnd):
                if event.at == risk_end_timestamp and (_finalize or _submissions is not None):
                    advance(event.at, reconcile_only=True)
                else:
                    advance(event.at)
                    last_risk_step = event.at
                continue
            if event == "settle":
                advance(settlement_timestamp, reconcile_only=_gateway._risk_owner is not None)
                # Opening evidence is authoritative even if tomorrow's catalog
                # lists the contract again with a later maturity.
                if _expiring_symbols:
                    for position in positions.get_all_positions():
                        if position.symbol in _expiring_symbols:
                            raise ExpiryExitError(
                                f"incomplete expiry exit for {position.symbol} on {trading_date} "
                                f"before {_admission_day}: {position.quantity:g} remaining after execution"
                            )
                multipliers.update(final_multipliers)
                settled_pnl = settle_day(
                    positions,
                    ledger,
                    prices,
                    multipliers,
                    settlement_timestamp,
                    margin_rates=margin_rates,
                )
                settled_equity = ledger.balance()
                if ledger.balance() < account_collateral_margin(
                    positions.get_all_positions(), margin_basis=basis
                ):
                    raise ValueError("settlement would create an account deficit")
                if not isinstance(_on_settled, _SettledDecision):
                    _opening_terms(
                        context,
                        owner,
                        fill_rates,
                        _admission_day if _decision_times else None,
                        _post_settlement_rates,
                        _remaining_margin_rate,
                    )
                continue
            if isinstance(event, _Wake):
                # Children placed at the wake-up reach the gateway with the first bar that
                # opens at or after it, never one that opened before.
                _gateway.hold_until = event.at
                try:
                    advance(event.at)
                finally:
                    _gateway.hold_until = None
                continue
            if isinstance(event, _Submit):
                order, bar = event.order, event.bar
                if _gateway._risk_owner is not None:
                    advance(order.timestamp, reconcile_only=True)
                if should_submit is not None and not should_submit(
                    order.model_copy(deep=True),
                    bar.model_copy(deep=True),
                    tuple(fill.model_copy(deep=True) for fill in fills),
                ):
                    continue
                context.cost(order.symbol, order.timestamp)
                values = {
                    "order_id": order.order_id,
                    "symbol": order.symbol,
                    "side": order.side,
                    "offset": order.offset,
                    "type": order.order_type,
                    "quantity": order.quantity,
                    "price": order.price,
                    "as_of": order.timestamp,
                    "after": event.after,
                }
                marks = {symbol: item.close for symbol, item in latest.items()}
                marks[order.symbol] = bar.close
                if _owner_touched is not None:
                    _owner_touched[0] = True
                _gateway.hold_until = event.release
                try:
                    if event.decision_id is not None and _execution is not None:
                        admission = owner.submit_logical(
                            LogicalOrder.model_validate(
                                {**values, "decision_id": event.decision_id, "leg": event.leg}
                            ),
                            marks=marks,
                            at=order.timestamp,
                        )
                    else:
                        admission = owner.submit_physical(
                            PhysicalOrder.model_validate(
                                {**values, "logical_order_id": None, "deadline": None}
                            ),
                            marks=marks,
                            at=order.timestamp,
                        )
                finally:
                    _gateway.hold_until = None
                collect_planned(order.timestamp)
                if begin_day is None:
                    for physical in admission.admitted:
                        if physical.order_id not in external_orders:
                            external_orders[physical.order_id] = OrderSnapshot(
                                physical.order_id,
                                physical.symbol,
                                physical.side,
                                physical.offset,
                                require_fixed_quantity(physical.quantity),
                                "ACCEPTED",
                                submitted_at=order.timestamp,
                            )
                    for refusal in admission.refused:
                        observed_order(refusal.order_id, "REJECTED", refusal.reason)
                        snapshot = external_orders.get(refusal.order_id)
                        if snapshot is not None:
                            external_orders[refusal.order_id] = replace(
                                snapshot, status="REJECTED", reason=refusal.reason
                            )
                if is_split:
                    if event.decision_id is not None and _execution is not None:
                        logical_ids.append(order.order_id)
                    physical_logical_ids.update(
                        (physical.order_id, physical.logical_order_id)
                        for physical in admission.admitted
                    )
                if begin_day is None:
                    for physical in admission.admitted:
                        admitted_meta[physical.order_id] = (
                            physical.symbol,
                            physical.side,
                            physical.offset,
                        )
                    advance(order.timestamp, reconcile_only=_gateway._risk_owner is not None)
            else:
                if _gateway._risk_owner is not None:
                    if _gateway._clock is not None:
                        advance(_gateway._clock, reconcile_only=True)
                    continue
                drain = getattr(owner, "drain", None)
                recheck = getattr(owner, "recheck", None)
                if drain is not None and recheck is not None:
                    if drain():
                        assert last_pushed is not None
                        if recheck(last_pushed):
                            drain()
                elif last_pushed is not None:
                    advance(last_pushed)
        multipliers.update(final_multipliers)
        end_timestamp = risk_end_timestamp
        if _intraday_driver is None and (_submissions is not None or _owner_wakeups):
            if _gateway._risk_owner is not None:
                advance(end_timestamp, reconcile_only=True)
            _gateway.release(at=end_timestamp)
            if _gateway._risk_owner is not None:
                advance(end_timestamp, reconcile_only=True)
        if _intraday_driver is None and (
            _gateway._risk_owner is None or last_risk_step != end_timestamp
        ):
            advance(end_timestamp, window_end=_finalize)
        if not _finalize and begin_day is not None:
            recheck = getattr(owner, "recheck", None)
            drain = getattr(owner, "drain", None)
            if recheck is not None and drain is not None and recheck(end_timestamp):
                drain()
        if _intraday_driver is None and _finalize:
            _feed.close()
            advance(end_timestamp, reconcile_only=_gateway._risk_owner is not None)
    finally:
        end_day = getattr(owner, "end_day", None)
        unbind_batch_account = getattr(owner, "unbind_batch_account", None)
        try:
            try:
                try:
                    if bound and bind_economics is not None:
                        bind_economics(None)
                finally:
                    _gateway.unbind_risk()
                    if unbind_batch_account is not None:
                        unbind_batch_account()
            finally:
                if end_day is not None:
                    end_day()
        finally:
            if planner is not None:
                if begin_day is not None:
                    planner.orders.clear()
                else:
                    for order_id, snapshot in external_orders.items():
                        if snapshot.status in ("FILLED", "CANCELLED", "REJECTED"):
                            planner.orders.pop(order_id, None)

    snapshots.extend(external_orders.values())
    equity = available_cash = None
    cash = market_value = None
    if _funded:
        settlement_pnl = 0.0
        positions.rollover()
        cash = float(ledger.balance())
        market_value = float(
            sum(
                Decimal(str(p.quantity)) * Decimal(str(prices[p.symbol]))
                for p in positions.get_all_positions()
            )
        )
        equity = cash + market_value
        reserve = getattr(owner, "reserved_cash", None)
        if not callable(reserve):
            raise ValueError("funded account requires a reservation view")
        available_cash = ledger.balance() - reserve()
    elif settled_pnl is not None:
        settlement_pnl = settled_pnl
    else:
        settlement_pnl = settle_day(
            positions,
            ledger,
            prices,
            multipliers,
            settlement_timestamp,
            margin_rates=margin_rates,
        )
    account_margin = account_collateral_margin(positions.get_all_positions(), margin_basis=basis)
    if ledger.balance() < account_margin:
        raise ValueError("settlement would create an account deficit")
    if _fill_history is not None:
        for order_id, snapshot in external_orders.items():
            if snapshot.status in ("FILLED", "CANCELLED", "REJECTED"):
                _fill_history.pop(order_id, None)
            elif (
                _gateway._checked_tick or snapshot.filled_quantity or snapshot.placed_at is not None
            ):
                _fill_history[order_id] = snapshot
    if _intraday_driver is not None and _intraday_marks is not None:
        _intraday_marks.clear()
        _intraday_marks.update(context.intraday_marks)
    return DayResult(
        tuple(snapshots),
        tuple(fills),
        tuple(p.model_copy(deep=True) for p in positions.get_all_positions()),
        tuple(ledger.entries()),
        ledger.balance() if equity is None else equity,
        settlement_pnl,
        account_margin,
        # Reductions and increases are admitted in two phases; publish in decision order.
        tuple(sorted(allocations, key=lambda item: item.opportunity_index)),
        tuple(actions),
        tuple(owner.logical_status(logical_id) for logical_id in logical_ids),
        tuple(remainders),
        physical_logical_ids,
        basis,
        settlement_timestamp,
        available_cash,
        cash,
        market_value,
        sizing=tuple(sizing),
    )


class TradingDayEngine:
    """Preserve settled futures state between synchronous day replays.

    Whole-lot mode and the checked intraday driver admit futures using per-contract inputs.
    A day containing contracts outside the qualified index group uses gross collateral for
    the account, a conservative simulation without exchange offsets. The optional leverage
    limit applies to gross marked exposure against equity after estimated opening costs at
    admission.

    A day that fails leaves the carried state at the previous successful day, but its orders have
    reached the gateway session: the next replay on this engine raises, and a new engine is needed.
    """

    def __init__(
        self,
        *,
        initial_capital: float,
        multiplier: float | Mapping[str, float],
        margin_rate: MarginRate | Mapping[str, MarginRate],
        cost_inputs: CostInputs,
        fill_timing: str | None = None,
        session_admission: bool = False,
        session_windows: Callable[[date], tuple[PhysicalSession, ...]] | None = None,
        gateway: GatewaySession | None = None,
        feed: GatewayFeed | None = None,
        execution: joseph_exec.Execution | None = None,
        route: bool = True,
        owner: OrderOwner | None = None,
        order_owner: str = "mini-reference",
        integer_lots: bool = False,
        leverage_limit: float | None = None,
        account_id: str | None = None,
        owner_policy: Mapping[str, Any] | None = None,
        checked_session_factory: Callable[[], GatewaySession] | None = None,
        checked_window_start: datetime | None = None,
        checked_window_end: datetime | None = None,
        checked_gateway_id: str | None = None,
    ) -> None:
        """Carry settled state between day replays. Without a session, the bar gateway `NaiveBarGateway`
        is opened on a fresh feed."""
        if not isinstance(integer_lots, bool):
            raise TypeError("integer_lots must be a boolean")
        if leverage_limit is not None and (
            type(leverage_limit) not in (int, float)
            or not isfinite(leverage_limit)
            or leverage_limit <= 0
        ):
            raise ValueError("leverage limit must be finite and positive")
        if (integer_lots or leverage_limit is not None) and (
            owner is not None or order_owner != "mini-reference"
        ):
            raise ValueError("whole-lot and leverage settings require the reference owner")
        self._integer_lots = integer_lots
        if account_id is not None and (not isinstance(account_id, str) or not account_id.strip()):
            raise ValueError("account_id must be nonempty")
        self._account_id = account_id
        policy: Mapping[str, Any] | None = None
        self._intraday_terms: Mapping[str, Any] | None = None
        if owner_policy is not None:
            values = dict(owner_policy)
            raw_terms = values.get("coherent_risk_terms")
            if raw_terms is not None:
                if not isinstance(raw_terms, Mapping):
                    raise ValueError("coherent risk terms must be a mapping")
                self._intraday_terms = freeze_risk_terms(raw_terms, account_id=account_id)
                values["coherent_risk_terms"] = self._intraday_terms
            policy = MappingProxyType(values)
        if checked_session_factory is not None and gateway is not None:
            raise ValueError("choose either a gateway or a checked session factory")
        if checked_session_factory is not None and self._intraday_terms is None:
            raise ValueError("checked session requires coherent risk terms")
        verified_factory = None
        fee_binding = None
        if checked_session_factory is not None:
            if (
                checked_window_start is None
                or checked_window_end is None
                or not isinstance(checked_gateway_id, str)
                or not checked_gateway_id
                or getattr(checked_session_factory, "gateway_id", None) != checked_gateway_id
                or getattr(cost_inputs, "window_start", None) != checked_window_start
                or getattr(cost_inputs, "window_end", None) != checked_window_end
                or owner is not None
            ):
                raise ValueError("checked session identity or window is unavailable")
            fee_binding = FrozenFeeBinding(
                checked_session_factory,
                cost_inputs,
                start=checked_window_start,
                end=checked_window_end,
            )
            verified_factory = preflight_checked_owner(order_owner, checked_gateway_id)
            if (
                getattr(checked_session_factory, "precision", None) == "nanosecond"
                and getattr(verified_factory.factory, "checked_tick_ns_v1", None) is not True
            ):
                raise ValueError("checked tick owner lacks nanosecond support")
        self._leverage_limit = leverage_limit
        self._execution = (
            (execution if execution is not None else joseph_exec.open_execution("immediate"))
            if route
            else None
        )
        self._session_admission = session_admission
        self._session_windows = session_windows
        self._feed = feed if feed is not None else GatewayFeed()
        session = gateway
        if session is None and checked_session_factory is None:
            import joseph_trading_gw

            session = joseph_trading_gw.open_session(
                "NaiveBarGateway",
                feed=self._feed,
                cost_inputs=cost_inputs,
                fill_timing=fill_timing,
            )
        self._session_counter = _CountingSession(cast(GatewaySession, session))
        self._session_counter._host_constructed_checked = checked_session_factory is not None
        self._session_counter._checked_tick = checked_session_factory is not None
        self._session_counter._fee_binding = fee_binding
        self._session_counter._checked_gateway_id = checked_gateway_id
        self._decision_views: dict[datetime, joseph_exec.AsOfView] = {}
        self._liquidation_timestamp: datetime | None = None
        self._strict_session_order = False
        self._owner_wakeups = False
        self._planner = (
            _ExecutionPlanningPort(self._execution) if self._execution is not None else None
        )
        self._external_owner = owner is not None
        owner_inputs: dict[str, Any] = {}
        if verified_factory is not None:
            owner_inputs["_verified_factory"] = verified_factory
        if policy is not None:
            owner_inputs["policy"] = policy
        self._owner = (
            owner
            if owner is not None
            else open_order_owner(
                order_owner,
                session=(
                    self._session_counter.owner_port
                    if self._session_counter._checked_tick
                    else self._session_counter
                ),
                planner=self._planner,
                **owner_inputs,
            )
        )
        if checked_session_factory is not None:
            if (
                getattr(checked_session_factory, "precision", None) == "nanosecond"
                and getattr(self._owner, "checked_tick_ns_v1", None) is not True
            ):
                raise ValueError("checked tick owner instance lacks nanosecond support")
            assert fee_binding is not None
            assert checked_window_start is not None and checked_window_end is not None
            fee_binding.verify(checked_window_start)
            fee_binding.verify(checked_window_end)
            if getattr(checked_session_factory, "gateway_id", None) != checked_gateway_id:
                raise ValueError("checked gateway identity changed before opening")
            session = checked_session_factory()
            missing = tuple(
                name
                for name in ("submit", "cancel", "reports", "advance", "finish")
                if not callable(getattr(session, name, None))
            )
            if missing:
                raise TypeError(f"checked session missing required interfaces: {missing}")
            self._session_counter._session = session
        self._failed = False
        self._initial_capital = initial_capital
        self._multiplier = multiplier
        self._margin_rate = margin_rate
        self._cost_inputs = cost_inputs
        self._ledger: LedgerStore | None = None
        self._positions = PositionManager()
        self._distributions: list[tuple[date, str, float]] = []
        self._funded = False
        self._funded_snapshot: dict[str, float] | None = None
        self._date: date | None = None
        self._settlement_timestamp: datetime | None = None
        self._order_ids: set[str] = set()
        self._logical_ids: list[str] = []
        self._fill_history: dict[str, OrderSnapshot] = {}
        self._intraday_marks: dict[str, tuple[BatchRiskMark, datetime]] = {}
        self._intraday_mark_identity: tuple[str, str | None] | None = None
        self._symbols: set[str] = set()

    def set_decision_views(self, views: Mapping[datetime, joseph_exec.AsOfView]) -> None:
        self._decision_views = dict(views)
        if self._planner is not None:
            self._planner.set_views(self._decision_views)

    @property
    def order_owner(self) -> OrderOwner:
        return self._owner

    @property
    def unfinished_contracts(self) -> frozenset[str]:
        open_symbols = getattr(self._owner, "open_symbols", None)
        if open_symbols is not None:
            return frozenset(open_symbols())
        return frozenset(symbol for symbol in self._symbols if self._owner.has_open_order(symbol))

    def _check_expiry_exits(self, day: date, next_day: date) -> frozenset[str]:
        """Reject an impossible exit before the opening feed can generate reports.

        Only the current opening proof and orders already working are visible here.
        A full close order is necessary, not a guarantee of execution. Keep the
        post-fill admission check for any actual outstanding quantities.
        """
        maturity_at_open = getattr(self._cost_inputs, "maturity_at_open", None)
        if not callable(maturity_at_open):
            return frozenset()
        positions = self._positions.get_all_positions()
        # An order carried into the opening can create a new position today.
        symbols = self.unfinished_contracts.union(p.symbol for p in positions)
        expiring = frozenset(s for s in sorted(symbols) if maturity_at_open(day, s) < next_day)
        for position in positions:
            symbol = position.symbol
            if symbol not in expiring:
                continue
            working = getattr(self._owner, "working_orders", None)
            orders = working() if callable(working) else ()
            cancelling = getattr(self._owner, "pending_cancellations", None)
            pending = cancelling() if callable(cancelling) else ()
            side = "SELL" if position.direction == "LONG" else "BUY"
            closing = sum(
                order.quantity - order.filled_quantity
                for order in orders
                if order.symbol == symbol
                and order.side == side
                and order.offset in ("CLOSE", "CLOSE_YESTERDAY")
                and order.order_id not in pending
            )
            if closing < position.quantity:
                raise ExpiryExitError(
                    f"incomplete expiry exit for {symbol} on {day} before {next_day}"
                )
        return expiring

    def replay_target_day(
        self,
        *,
        trading_date: date,
        symbol: str | None = None,
        target_quantity: float | None = None,
        managed_symbols: set[str] | None = None,
        bars: Sequence[Mapping[str, Bar]] | None = None,
        opportunities: Sequence[tuple[str, float, set[str], Mapping[str, Bar]]] | None = None,
        settlement_price: float | Mapping[str, float],
        settlement_timestamp: datetime,
        margin_rates: Mapping[str, MarginRate] | None = None,
        finalize: bool = False,
        next_open: bool = False,
        contract_bars: Sequence[Mapping[str, Bar]] | None = None,
        economic_updates: Mapping[datetime, Mapping[str, float]] | None = None,
        portfolio_transfer: float = 0.0,
        funding_timestamp: datetime | None = None,
        resize_target: Callable[[int, str, float, bool, bool], float] | None = None,
    ) -> DayResult:
        """Replay precomputed targets with the original direct API and timing."""
        return self.replay_batch_day(
            trading_date=trading_date,
            symbol=symbol,
            target_quantity=target_quantity,
            managed_symbols=managed_symbols,
            bars=bars,
            opportunities=opportunities,
            settlement_price=settlement_price,
            settlement_timestamp=settlement_timestamp,
            margin_rates=margin_rates,
            finalize=finalize,
            next_open=next_open,
            contract_bars=contract_bars,
            economic_updates=economic_updates,
            portfolio_transfer=portfolio_transfer,
            funding_timestamp=funding_timestamp,
            resize_target=resize_target,
        )

    def replay_batch_day(
        self,
        *,
        trading_date: date,
        symbol: str | None = None,
        target_quantity: float | None = None,
        managed_symbols: set[str] | None = None,
        bars: Sequence[Mapping[str, Bar]] | None = None,
        opportunities: Sequence[tuple[str, float, set[str], Mapping[str, Bar]]] | None = None,
        settlement_price: float | Mapping[str, float],
        settlement_timestamp: datetime,
        margin_rates: Mapping[str, MarginRate] | None = None,
        finalize: bool = False,
        next_open: bool = True,
        next_close: bool = False,
        funded: bool = False,
        security_actions: Mapping[str, Mapping[str, Any]] | None = None,
        decision_bars_to_feed: bool = True,
        admission_day: date | None = None,
        remaining_margin_rate: Callable[[str], MarginRate] | None = None,
        post_settlement_decision_times: Sequence[datetime] | None = None,
        on_settled: Callable[[SettledAccount], None] | None = None,
        post_settlement_margin_rates: Mapping[str, MarginRate] | None = None,
        contract_bars: Sequence[Mapping[str, Bar]] | None = None,
        economic_updates: Mapping[datetime, Mapping[str, float]] | None = None,
        portfolio_transfer: float = 0.0,
        funding_timestamp: datetime | None = None,
        on_opportunity: TargetCallback | None = None,
        resize_target: Callable[[int, str, float, bool, bool], float] | None = None,
        post_settlement_resize_target: Callable[[int, str, float, bool, bool, float], float]
        | None = None,
        sizer: PositionSizer | None = None,
        lot_size: int | None = None,
        submissions: Sequence[tuple[datetime, datetime]] | None = None,
        arrivals: Mapping[tuple[str, datetime], datetime] | None = None,
    ) -> DayResult:
        """Replay targets, including explicitly planned days with no opportunities.

        ``submissions`` optionally gives each next-open opportunity a ``(release, submitted)``
        pair, with its decision bars no later than ``submitted`` and ``submitted <= release``.
        Every target submitted at one instant is admitted together at that instant, against
        only the bars that arrived by then; the order is stamped ``submitted`` and handed to
        the gateway once the bars up to ``release`` are pushed, so a bar that opened before
        the submission never fills it. ``arrivals`` optionally maps ``(symbol, timestamp)`` of
        a contract bar to the instant it becomes visible, no earlier than its timestamp.

        Window-end finalization cancels pending orders, values positions and preserves them.
        Next-close keeps its settlement validation; other timings require a visible final bar.
        """
        if type(funded) is not bool or (self._date is not None and self._funded != funded):
            raise ValueError("cannot change account funding policy during replay")
        if next_close and next_open:
            raise ValueError("choose a single execution timing")
        if opportunities is None:
            if symbol is None or target_quantity is None or managed_symbols is None or bars is None:
                raise ValueError("single target and bars required")
            opportunities = [
                (symbol, target_quantity, managed_symbols, opportunity) for opportunity in bars
            ]
            if not opportunities:
                carried = self._positions.get_all_positions()
                plan = plan_target_execution(
                    symbol=symbol,
                    target_quantity=target_quantity,
                    positions=carried,
                    managed_symbols=managed_symbols,
                )
                if plan:
                    raise ValueError("missing bar for unmet target")
                if not carried:
                    raise ValueError("at least one event or carried position is required")
        elif any(value is not None for value in (symbol, target_quantity, managed_symbols, bars)):
            raise ValueError("choose single target or opportunities")
        if remaining_margin_rate is not None and admission_day is None:
            raise ValueError("remaining margin rates require opening admission")
        if admission_day is not None and (
            not next_open or post_settlement_decision_times is None or admission_day <= trading_date
        ):
            raise ValueError("opening admission requires a later trading day")
        dynamic = isinstance(on_settled, _SettledDecision)
        if dynamic and (
            opportunities
            or post_settlement_decision_times is None
            or len(post_settlement_decision_times) != 1
            or finalize
            or admission_day is None
            or remaining_margin_rate is None
            or not self._integer_lots
            or resize_target is not None
            or post_settlement_resize_target is not None
            or sizer is not None
            or submissions is not None
        ):
            raise ValueError("invalid deferred settled decision")
        if on_settled is not None and (
            not next_open
            or post_settlement_decision_times is None
            or len(set(post_settlement_decision_times)) != 1
            or self._external_owner
        ):
            raise ValueError("settled feedback requires one next-open decision time")
        if post_settlement_decision_times is not None and (
            not (next_close or next_open)
            or funded
            or decision_bars_to_feed
            or on_opportunity is not None
            or (len(post_settlement_decision_times) != len(opportunities) and not dynamic)
            or any(
                stamp.date() != trading_date or stamp < settlement_timestamp
                for stamp in post_settlement_decision_times
            )
        ):
            raise ValueError("invalid post-settlement decision times")
        if submissions is not None and (
            not next_open
            or self._external_owner
            or on_opportunity is not None
            or post_settlement_decision_times is not None
            or len(submissions) != len(opportunities)
            or any(
                not max(bar.timestamp for bar in opportunity[3].values()) <= submitted <= release
                for (release, submitted), opportunity in zip(
                    submissions, opportunities, strict=True
                )
            )
        ):
            raise ValueError("invalid opportunity submissions")
        if arrivals is not None and (
            submissions is None
            or any(at < stamp for (_, stamp), at in arrivals.items())
            or any(
                arrivals.get((bar.symbol, bar.timestamp), bar.timestamp) > submitted
                for (_, submitted), opportunity in zip(submissions, opportunities, strict=True)
                for bar in opportunity[3].values()
            )
        ):
            raise ValueError("invalid bar arrivals")
        if post_settlement_resize_target is not None and (
            post_settlement_decision_times is None or resize_target is not None
        ):
            raise ValueError("post-settlement sizing requires the post-settlement stage")
        if post_settlement_margin_rates is not None and (
            post_settlement_decision_times is None
            or any(
                not isfinite(value) or not 0 < value <= 1
                for rate in post_settlement_margin_rates.values()
                for value in margin_rate_values(rate)
            )
        ):
            raise ValueError("invalid post-settlement margin rates")
        events: list[tuple[Order, Bar]] = []
        opportunity_times: list[datetime] = []
        has_spot_observations = False
        for target_symbol, quantity, managed, opportunity in opportunities:
            plan_target_execution(
                symbol=target_symbol,
                target_quantity=quantity,
                positions=[],
                managed_symbols=managed,
            )
            if not opportunity:
                raise ValueError("missing bar for target opportunity")
            timestamps = {bar.timestamp for bar in opportunity.values()}
            if len(timestamps) != 1:
                raise ValueError("opportunity bars must have the same timestamp")
            opportunity_times.append(next(iter(timestamps)))
            if validate_spot_opportunity(opportunity, managed, trading_date, settlement_timestamp):
                has_spot_observations = True
                if on_opportunity is None and quantity != 0:
                    raise UnsupportedSpotExecutionError.for_target(target_symbol, quantity)
                if funded or any(
                    hook is not None
                    for hook in (sizer, resize_target, post_settlement_resize_target)
                ):
                    raise UnsupportedSpotExecutionError("unsupported spot sizing or funding")
                continue
            for key, bar in opportunity.items():
                if key != bar.symbol:
                    raise ValueError("bar symbol mismatch")
                events.append(
                    (
                        Order(
                            order_id="validation",
                            timestamp=bar.timestamp,
                            symbol=key,
                            side="BUY",
                            offset="OPEN",
                            quantity=1,
                        ),
                        bar,
                    )
                )
        if submissions is not None:
            # Targets of one submission may anchor on bars of different periods.
            events.sort(key=lambda event: event[1].timestamp)
        if self._date is not None and trading_date <= self._date:
            raise ValueError("trading dates must increase")
        day_start = min(opportunity_times, default=settlement_timestamp)
        if self._settlement_timestamp is not None:
            try:
                # Spot observations skip event-order validation, so check the earliest clock.
                starts = [day_start]
                if not has_spot_observations and submissions is None:
                    starts = opportunity_times[:1]
                if self._strict_session_order:
                    starts.extend(
                        bar.timestamp for group in contract_bars or () for bar in group.values()
                    )
                    starts.extend((economic_updates or {}).keys())
                if min(starts, default=settlement_timestamp) <= self._settlement_timestamp:
                    raise ValueError("day must follow previous settlement")
            except TypeError as exc:
                raise ValueError("incompatible timestamps") from exc
        if (
            has_spot_observations
            and submissions is None
            and opportunity_times != sorted(opportunity_times)
        ):
            raise ValueError("events must be ordered before settlement")
        if not isfinite(portfolio_transfer):
            raise ValueError("invalid portfolio transfer")
        funding_at = funding_timestamp if funding_timestamp is not None else day_start
        if self._ledger is None or portfolio_transfer:
            pending = self.unfinished_contracts
            if pending:
                pending_start = min(
                    (
                        bar.timestamp
                        for group in contract_bars or ()
                        for bar in group.values()
                        if bar.symbol in pending
                    ),
                    default=day_start,
                )
                day_start = min(day_start, pending_start)
            if funding_at > min(day_start, settlement_timestamp) or (
                self._settlement_timestamp is not None and funding_at <= self._settlement_timestamp
            ):
                raise ValueError("session funding must precede trading and follow prior settlement")
        expiring = (
            self._check_expiry_exits(trading_date, admission_day)
            if admission_day is not None
            else frozenset()
        )
        positions = deepcopy(self._positions)
        positions.reset_daily_pnl()
        if self._ledger is None:
            opening_capital = self._initial_capital + portfolio_transfer
            if opening_capital < 0:
                raise ValueError("portfolio transfer exceeds initial capital")
            ledger = LedgerStore(opening_capital, init_timestamp=funding_at)
        else:
            ledger = self._ledger._fork()
            if portfolio_transfer:
                ledger.append(
                    EntryType.PORTFOLIO_TRANSFER, portfolio_transfer, timestamp=funding_at
                )
        distributions = list(self._distributions)
        actions_applied: list[dict[str, Any]] = []
        if security_actions and not funded:
            raise ValueError("security actions require funded holdings")
        for code, action in (security_actions or {}).items():
            holding = positions.get_position(code)
            if not holding or not holding.quantity:
                continue
            if action["dividend"]:
                payment = date.fromisoformat(action["payment"])
                amount = _dividend_amount(holding.quantity, action["dividend"])
                distributions.append((payment, code, amount))
                actions_applied.append(
                    {
                        "action": "dividend_accrued",
                        "symbol": code,
                        "units": holding.quantity,
                        "cash_per_unit": action["dividend"],
                        "amount": amount,
                        "payment_date": payment,
                    }
                )
            if action["split"] != 1:
                from decimal import ROUND_CEILING, ROUND_FLOOR

                units = Decimal(str(holding.quantity)) * Decimal(str(action["split"]))
                adjusted = float(
                    units.to_integral_value(
                        rounding=ROUND_CEILING if action["round_up"] else ROUND_FLOOR
                    )
                )
                # The record carries the holding before the conversion, the declared
                # ratio and the rounded quantity that replaces it.
                before = holding.quantity
                holding.quantity = holding.yd_quantity = adjusted
                holding.avg_price /= action["split"]
                actions_applied.append(
                    {
                        "action": "conversion",
                        "symbol": code,
                        "units": before,
                        "ratio": action["split"],
                        "new_units": adjusted,
                    }
                )
        due_distributions: list[tuple[str, float]] = []
        overdue_distributions: list[tuple[str, float]] = []
        for due, code, amount in distributions:
            if due <= trading_date:
                (overdue_distributions if due < trading_date else due_distributions).append(
                    (code, amount)
                )
                actions_applied.append(
                    {
                        "action": "dividend_paid",
                        "symbol": code,
                        "amount": amount,
                        "payment_date": due,
                    }
                )
        distributions = [x for x in distributions if x[0] > trading_date]
        day_symbols = {
            key
            for _, _, managed, opportunity in opportunities
            for key in managed | set(opportunity)
        }
        used_ids = set(self._order_ids)
        self._require_usable()
        owner_before = self._owner.checkpoint()
        planner_orders_before = dict(self._planner.orders) if self._planner is not None else None
        held_before = self.unfinished_contracts
        calls_before, reports_before = (
            self._session_counter.calls,
            self._session_counter.reports_seen,
        )
        pushed_before = self._feed.pushed
        owner_touched = [False]
        fill_history = dict(self._fill_history)
        snapshot: list[dict[str, float] | None] = [self._funded_snapshot]
        try:
            result = replay_day(
                trading_date=trading_date,
                events=events,
                initial_capital=self._initial_capital,
                multiplier=self._multiplier,
                margin_rate=self._margin_rate,
                cost_inputs=self._cost_inputs,
                settlement_price=settlement_price,
                settlement_timestamp=settlement_timestamp,
                margin_rates=margin_rates,
                _ledger=ledger,
                _positions=positions,
                _gateway=self._session_counter,
                _feed=self._feed,
                _owner=self._owner,
                _integer_lots=self._integer_lots,
                _leverage_limit=self._leverage_limit,
                _owner_touched=owner_touched,
                _fill_history=fill_history,
                _session_admission=self._session_admission,
                _session_windows=self._session_windows(trading_date)
                if self._session_admission and self._session_windows is not None
                else None,
                _finalize=finalize,
                _liquidation_timestamp=self._liquidation_timestamp,
                _target=(opportunities, used_ids),
                _next_open=next_open,
                _next_close=next_close,
                _funded=funded,
                _due_distributions=due_distributions,
                _overdue_distributions=overdue_distributions,
                _decision_bars_to_feed=decision_bars_to_feed,
                _decision_times=post_settlement_decision_times,
                _on_settled=on_settled,
                _submissions=submissions,
                _arrivals=arrivals,
                _admission_day=admission_day,
                _expiring_symbols=expiring,
                _remaining_margin_rate=remaining_margin_rate,
                _post_settlement_rates=post_settlement_margin_rates,
                _bars=contract_bars,
                _economic_updates=economic_updates,
                _on_opportunity=on_opportunity,
                _resize_target=resize_target,
                _post_settlement_resize_target=post_settlement_resize_target,
                _sizer=sizer,
                _lot_size=lot_size,
                _snapshot=snapshot,
                _execution=self._execution,
                _planner=self._planner,
                _decision_views=self._decision_views,
                _logical_ids=self._logical_ids,
                _owner_wakeups=self._owner_wakeups,
                _account_id=self._account_id,
                _gateway_trusted=not self._external_owner,
            )
        except BaseException as original:
            # A day that asked something of the gateway, applied one of its reports, or pushed a
            # bar while an order was held (the gateway may have filled it before failing) cannot
            # be replayed on this session; bars alone leave nothing to diverge on.
            reached_gateway = (
                self._session_counter.calls > calls_before
                or self._session_counter.reports_seen > reports_before
                or (bool(held_before) and self._feed.pushed > pushed_before)
                or (self._external_owner and owner_touched[0])
            )
            self._failed = (
                self._failed
                or reached_gateway
                or (isinstance(on_settled, _SettledDecision) and on_settled.started)
            )
            try:
                self._owner.restore(owner_before)
            except BaseException as restore_error:
                self._failed = True
                original.add_note("owner restore failed")
                raise original from restore_error
            finally:
                if self._planner is not None and planner_orders_before is not None:
                    self._planner.orders.clear()
                    self._planner.orders.update(planner_orders_before)
            raise
        self._distributions = distributions
        if funded:
            result = replace(
                result,
                capital=result.capital + sum(x[2] for x in distributions),
                receivables=float(sum(Decimal(str(x[2])) for x in distributions)),
                corporate_actions=tuple(actions_applied),
            )
        self._funded = funded
        if funded and sizer is not None:
            self._funded_snapshot = snapshot[0]
        if isinstance(on_settled, _SettledDecision):
            assert on_settled.plan is not None
            dynamic_plan = on_settled.plan
            day_symbols.update(
                key
                for _, _, managed, bars in dynamic_plan.opportunities
                for key in managed | set(bars)
            )
            if isinstance(self._multiplier, dict):
                self._multiplier.update(dynamic_plan.multiplier)
            if isinstance(self._margin_rate, dict):
                self._margin_rate.update(
                    dynamic_plan.fill_margin_rates or dynamic_plan.margin_rates
                )
        self._symbols.update(day_symbols)
        self._ledger, self._positions = ledger, positions
        self._fill_history = fill_history
        self._date, self._settlement_timestamp = trading_date, settlement_timestamp
        self._order_ids = used_ids
        self._logical_ids = [item.logical_order_id for item in result.logical_orders]
        return result

    def replay_day(
        self,
        *,
        trading_date: date,
        events: Sequence[tuple[Order, Bar]],
        settlement_price: float | Mapping[str, float],
        settlement_timestamp: datetime,
        margin_rates: Mapping[str, MarginRate] | None = None,
        should_submit: Callable[[Order, Bar, tuple[Fill, ...]], bool] | None = None,
        intraday_driver: Callable[[IntradayReplayPort], None] | None = None,
        intraday_start: datetime | None = None,
        intraday_symbols: tuple[str, ...] = (),
        intraday_final_window: bool = False,
    ) -> DayResult:
        if self._funded:
            raise ValueError("cannot change account funding policy during replay")
        if (
            intraday_driver is not None
            and self._intraday_marks
            and self._intraday_mark_identity != (self._session_counter.session_id, self._account_id)
        ):
            raise ValueError("carried marks belong to a different account or session")
        self._symbols.update(order.symbol for order, _ in events)
        self._symbols.update(intraday_symbols)
        if any(order.order_id in self._order_ids for order, _ in events):
            raise ValueError("order id already used")
        if self._date is not None and trading_date <= self._date:
            raise ValueError("trading dates must increase")
        if self._settlement_timestamp is not None:
            try:
                if intraday_start is not None and intraday_start <= self._settlement_timestamp:
                    raise ValueError("intraday start must follow previous settlement")
                if not events and settlement_timestamp <= self._settlement_timestamp:
                    raise ValueError("settlement must follow previous settlement")
                if events and events[0][1].timestamp <= self._settlement_timestamp:
                    raise ValueError("events must follow previous settlement")
            except TypeError as exc:
                raise ValueError("incompatible timestamps") from exc
        ledger = self._ledger._fork() if self._ledger is not None else None
        positions = deepcopy(self._positions)
        positions.reset_daily_pnl()
        if ledger is None and (events or intraday_start is not None):
            ledger = LedgerStore(
                self._initial_capital,
                init_timestamp=events[0][1].timestamp if events else intraday_start,
            )
        self._require_usable()
        owner_before = self._owner.checkpoint()
        held_before = self.unfinished_contracts
        calls_before, reports_before = (
            self._session_counter.calls,
            self._session_counter.reports_seen,
        )
        pushed_before = self._feed.pushed
        checked_clock_before = self._session_counter._advanced_clock
        owner_touched = [False]
        fill_history = dict(self._fill_history)
        intraday_marks = dict(self._intraday_marks)
        try:
            result = replay_day(
                trading_date=trading_date,
                events=events,
                initial_capital=self._initial_capital,
                multiplier=self._multiplier,
                margin_rate=self._margin_rate,
                cost_inputs=self._cost_inputs,
                settlement_price=settlement_price,
                settlement_timestamp=settlement_timestamp,
                margin_rates=margin_rates,
                should_submit=should_submit,
                _ledger=ledger,
                _positions=positions,
                _gateway=self._session_counter,
                _feed=self._feed,
                _owner=self._owner,
                _integer_lots=self._integer_lots,
                _leverage_limit=self._leverage_limit,
                _owner_touched=owner_touched,
                _fill_history=fill_history,
                _account_id=self._account_id,
                _gateway_trusted=not self._external_owner,
                _intraday_driver=intraday_driver,
                _intraday_start=intraday_start,
                _intraday_symbols=intraday_symbols,
                _intraday_final_window=intraday_final_window,
                _intraday_terms=self._intraday_terms,
                _intraday_marks=intraday_marks,
            )
        except BaseException as original:
            # A day that asked something of the gateway, applied one of its reports, or pushed a
            # bar while an order was held (the gateway may have filled it before failing) cannot
            # be replayed on this session; bars alone leave nothing to diverge on.
            reached_gateway = (
                self._session_counter.calls > calls_before
                or self._session_counter.reports_seen > reports_before
                or (bool(held_before) and self._feed.pushed > pushed_before)
                or (self._external_owner and owner_touched[0])
                or self._session_counter._advanced_clock != checked_clock_before
            )
            self._failed = self._failed or reached_gateway or intraday_driver is not None
            if intraday_driver is not None:
                self._session_counter._risk_failed = True
            try:
                self._owner.restore(owner_before)
            except BaseException as restore_error:
                self._failed = True
                original.add_note("owner restore failed")
                raise original from restore_error
            raise
        self._ledger = ledger
        self._positions = positions
        self._fill_history = fill_history
        if intraday_driver is not None:
            self._intraday_marks = intraday_marks
            self._intraday_mark_identity = (self._session_counter.session_id, self._account_id)
        self._date = trading_date
        self._settlement_timestamp = settlement_timestamp
        self._order_ids.update(order.order_id for order, _ in events)
        return result

    def _require_usable(self) -> None:
        if self._failed:
            raise ValueError(
                "a failed day reached the gateway session; open a new engine to replay"
            )
