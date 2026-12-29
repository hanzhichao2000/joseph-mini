import re
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from itertools import groupby
from math import isfinite
from typing import Any, Protocol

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

from joseph_mini.oms import WeightAdmission, WeightTarget, WeightTargetOwner, open_order_owner
from joseph_mini.oms.protocols import (
    AdmissionResult,
    LogicalOrderSummary,
    OrderOwner,
    PlanningState,
    PlanningTrigger,
    PlanResult,
    RemainderRecord,
)
from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.batch_account import MiniBatchAccountView
from joseph_mini.trading.day_context import (
    AllocationRequest,
    FillAllocation,
    MiniDayContext,
    OrderAction,
    opening_margin,
)
from joseph_mini.trading.economics import AccountMarginBasis, account_collateral_margin
from joseph_mini.trading.gateway_feed import GatewayFeed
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
from joseph_mini.trading.sizing import PositionSizer, SizingTarget
from joseph_mini.trading.target_execution import plan_target_execution, plan_target_legs

__all__ = [
    "AllocationRequest",
    "CostInputs",
    "CostRecord",
    "DayResult",
    "IntradayContext",
    "ObservedFill",
    "OrderAction",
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


class _CountingSession:
    """The gateway session with a count of what was asked of it and of what it reported."""

    def __init__(self, session: GatewaySession) -> None:
        self._session = session
        self.calls = 0
        self.reports_seen = 0
        self.hold_until: datetime | None = None
        self._held: list[tuple[datetime, OrderCommand]] = []

    def submit(self, command: OrderCommand) -> None:
        self.calls += 1
        if self.hold_until is not None:
            # Admitted now, handed to the gateway only once ``release`` is reached.
            self._held.append((self.hold_until, command))
            return
        self._session.submit(command)

    def submit_linked_open(self, sell: OrderCommand, buy: OrderCommand, **kwargs: Any) -> None:
        if self.hold_until is not None:
            raise ValueError("a linked pair cannot be deferred")
        self.calls += 2
        submit_pair = getattr(self._session, "submit_linked_open", None)
        if not callable(submit_pair):
            raise TypeError("missing linked gateway")
        submit_pair(sell, buy, **kwargs)

    def cancel(self, order_id: str) -> None:
        self.calls += 1
        for item in [item for item in self._held if item[1].order_id == order_id]:
            self._held.remove(item)
            self._session.submit(item[1])
        self._session.cancel(order_id)

    def due(self, at: datetime) -> list[OrderCommand]:
        """Remove and return the held commands due at ``at``."""
        due = [command for until, command in self._held if until <= at]
        self._held = [item for item in self._held if item[0] > at]
        return due

    def hand_over(self, command: OrderCommand) -> None:
        self._session.submit(command)

    def release(self) -> None:
        """Hand over every command still held."""
        held, self._held = self._held, []
        for _, command in held:
            self._session.submit(command)

    def bind_fill_economics(self, resolver: FillAllocation | None) -> bool:
        bind = getattr(self._session, "bind_fill_economics", None)
        return bool(bind and bind(resolver))

    def supports_purchase_review(self) -> bool:
        check = getattr(self._session, "supports_purchase_review", None)
        return bool(callable(check) and check() is True)

    def estimate_execution_price(self, *, side: str, price: float) -> float:
        estimator = getattr(self._session, "estimate_execution_price", None)
        return price if estimator is None else float(estimator(side=side, price=price))

    def estimate_opening_fee(
        self, *, symbol: str, trading_day: date, at: datetime, price: float, quantity: float
    ) -> float | None:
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
        snapshot = getattr(self._session, "snapshot_estimates", None)
        if callable(snapshot):
            return snapshot(symbols=symbols, trading_day=trading_day, at=at)
        if callable(getattr(self._session, "estimate_execution_price", None)) or callable(
            getattr(self._session, "estimate_opening_fee", None)
        ):
            raise TypeError("the gateway session does not provide estimation snapshots")
        return None

    def reports(self) -> Iterator[ExecutionReport]:
        for report in self._session.reports():
            self.reports_seen += 1
            yield report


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
class _Wake:
    """One owner step at a pending child deadline or planner wake-up."""

    at: datetime


@dataclass(frozen=True, slots=True)
class SizingRecord:
    """Exactly what one sizer call received and returned, for publication."""

    targets: tuple[tuple[str, float, float], ...]
    budget: float
    prices: Mapping[str, float]
    lot_sizes: Mapping[str, int]
    multipliers: Mapping[str, float]
    fees: tuple[tuple[str, float, float], ...]
    sized: tuple[float, ...]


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


def _funded_requests(
    sizer: PositionSizer,
    requests: Sequence[WeightTarget],
    *,
    marks: Mapping[str, float],
    at: datetime,
    ledger: LedgerStore,
    holdings: Sequence[Any],
    multipliers: Mapping[str, float],
    lot_size: int,
    owner: Any,
    costs: Callable[[str, datetime], Any],
    snapshot: list[dict[str, float] | None],
    trace: list[SizingRecord] | None = None,
) -> list[WeightTarget]:
    """Size a funded batch once, unless a sole held member already holds its sized units.

    A cash account that holds exactly the one long member of an unchanged snapshot,
    in the quantity the owner last sized, has nothing new to size and keeps its
    units. A holding that fell short, because admission was cash-capped or a buy was
    cancelled, is sized again so landed proceeds can complete it at this decision,
    never automatically when cash arrives.
    """
    sized = getattr(owner, "sized_targets", None)
    if not callable(sized):
        raise TypeError("funded sizing requires an owner that reports its sized targets")
    held = {row.symbol: float(row.current_long) for row in holdings if row.current_long > 0}
    weights = {request.symbol: request.quantity for request in requests if request.quantity > 0}
    member = next(iter(weights)) if len(weights) == 1 else None
    if (
        snapshot[0] == weights
        and member is not None
        and set(held) == {member}
        and held[member] == sized().get(member)
    ):
        snapshot[0] = weights
        return [
            replace(request, quantity=held.get(request.symbol, 0.0) if request.quantity else 0.0)
            for request in requests
        ]
    sized = _sized_requests(
        sizer,
        requests,
        marks=marks,
        at=at,
        ledger=ledger,
        holdings=holdings,
        multipliers=multipliers,
        lot_size=lot_size,
        owner=owner,
        costs=costs,
        trace=trace,
        funded=True,
    )
    snapshot[0] = weights
    return sized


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


def _sized_requests(
    sizer: PositionSizer,
    requests: Sequence[WeightTarget],
    *,
    marks: Mapping[str, float],
    at: datetime,
    ledger: LedgerStore,
    holdings: Sequence[Any],
    multipliers: Mapping[str, float],
    lot_size: int,
    owner: Any,
    costs: Callable[[str, datetime], Any],
    trace: list[SizingRecord] | None = None,
    funded: bool = False,
    unrealized_pnl: float = 0.0,
) -> list[WeightTarget]:
    """Convert one batch of nominal weights once, at the visible marks, under one budget."""
    held = {
        row.symbol: max(0.0, float(row.current_long) - float(row.current_short)) for row in holdings
    }
    budget = Decimal(str(ledger.balance()))
    if funded:
        budget += sum(
            (
                Decimal(str(quantity)) * Decimal(str(marks[symbol]))
                for symbol, quantity in held.items()
            ),
            Decimal(0),
        )
    else:
        budget += Decimal(str(unrealized_pnl))
    estimate_fee = getattr(owner, "estimate_fee", None)
    estimate_price = getattr(owner, "estimate_price", None)
    fees: list[tuple[str, float, float]] = []

    def fee(symbol: str, quantity: float) -> float:
        if not quantity:
            return 0.0
        config = costs(symbol, at)
        price = marks[symbol]
        if estimate_price is not None:
            price = float(estimate_price("BUY" if quantity > 0 else "SELL", price))
        if estimate_fee is not None:
            value = float(estimate_fee(config, at, price, abs(quantity)))
        else:
            value = float(
                abs(quantity) * (price * config.multiplier * config.rate + config.fixed_per_lot)
            )
        fees.append((symbol, quantity, value))
        return value

    targets = [SizingTarget(r.symbol, r.quantity, held.get(r.symbol, 0.0)) for r in requests]
    lot_sizes = dict.fromkeys((r.symbol for r in requests), lot_size)
    sized = sizer.size(
        targets,
        budget=float(budget),
        prices=marks,
        lot_sizes=lot_sizes,
        multipliers=multipliers,
        fee=fee,
    )
    if len(sized) != len(requests) or any(
        isinstance(q, bool) or not isinstance(q, (int, float)) or not isfinite(q) or q < 0
        for q in sized
    ):
        raise ValueError("sizer must return one finite long quantity per target")
    if trace is not None:
        trace.append(
            SizingRecord(
                targets=tuple((t.symbol, t.weight, t.held) for t in targets),
                budget=float(budget),
                prices=dict(marks),
                lot_sizes=lot_sizes,
                multipliers={r.symbol: multipliers[r.symbol] for r in requests},
                fees=tuple(fees),
                sized=tuple(float(q) for q in sized),
            )
        )
    return [replace(r, quantity=float(q)) for r, q in zip(requests, sized, strict=True)]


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
    _submissions: Sequence[tuple[datetime, datetime]] | None = None,
    _arrivals: Mapping[tuple[str, datetime], datetime] | None = None,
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
) -> DayResult:
    """Replay index futures with scalar or per-contract fill economics."""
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
        and (_positions is None or not _positions.get_all_positions())
    ):
        raise ValueError("at least one event or carried position is required")
    symbols = {order.symbol for order, _ in events}
    if _target is not None:
        symbols.update(symbol for _, _, _, bars in _target[0] for symbol in bars)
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
    if any(re.fullmatch(r"CFFEX\.(?:IF|IH|IC|IM)[0-9]{4}", symbol) is None for symbol in symbols):
        if not _integer_lots:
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
        if symbol not in prices or not isfinite(prices[symbol]) or prices[symbol] <= 0:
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
            init_timestamp=events[0][1].timestamp if events else settlement_timestamp,
        )
    )
    positions = _positions if _positions is not None else PositionManager()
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
            session=_gateway,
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

    def advance(at: datetime, *, window_end: bool = False) -> None:
        if _owner_touched is not None:
            _owner_touched[0] = True
        result = owner.step(
            at=at,
            marks={symbol: bar.close for symbol, bar in latest.items()},
            window_end=window_end,
        )
        collect_planned(at)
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
        batch_new = [report for report in result.fills if report.report_id not in published_reports]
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
            if report.report_id in published_reports:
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
            if remainder_snapshot is not None:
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
            if action_snapshot is not None and action.action == "cancel":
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

    def execution_events() -> Generator[str | _Submit | _Wake, AdmissionResult | None, None]:
        """Push each moment's bars, then yield its submissions in decision-time order."""
        nonlocal last_pushed
        if _target is None:
            for _, grouped in groupby(events, key=lambda event: event[1].timestamp):
                same_time = list(grouped)
                for observed in {bar.symbol: bar for _, bar in same_time}.values():
                    _feed.push(observed)
                    context.execution_bars.add((observed.symbol, observed.timestamp))
                    getattr(owner, "observe_bar", lambda bar: latest.update({bar.symbol: bar}))(
                        observed
                    )
                    last_pushed = observed.timestamp
                yield "drain"
                for order, bar in same_time:
                    yield _Submit(order, bar)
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
                for bar in opportunity.values():
                    if bar.timestamp == batch_stamp and _arrivals is None:
                        if _decision_bars_to_feed:
                            moment[(bar.symbol, bar.timestamp)] = bar
                        else:
                            getattr(owner, "observe_bar", lambda b: latest.update({b.symbol: b}))(
                                bar
                            )
            due = _gateway.due(batch_stamp) if _submissions is not None or _owner_wakeups else []
            moment_bars = list(moment.values())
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
                    _gateway.hand_over(step)
                    continue
                _feed.push(step)
                context.execution_bars.add((step.symbol, step.timestamp))
                getattr(owner, "observe_bar", lambda bar: latest.update({bar.symbol: bar}))(step)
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
            if not batch:
                continue
            if _on_opportunity is not None:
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
                    prepare = getattr(owner, "prepare_linked_open", None)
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
        if _finalize:
            final_timestamp = _liquidation_timestamp or settlement_timestamp
            last_bars = {
                symbol: bar for symbol, bar in latest.items() if bar.timestamp == final_timestamp
            }
            for position in positions.get_all_positions():
                if not (_next_close or _funded) and position.symbol not in last_bars:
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
        context.purchase_review_enabled = enabled
        if enabled:
            allocation.purchase_reviewer = reviewer
        if begin_day is not None:
            begin_day(context)
        if bind_batch_account is not None:
            bind_batch_account(MiniBatchAccountView(context))
        event_stream = execution_events()
        admission: AdmissionResult | None = None
        sizing: list[SizingRecord] = []
        settled_pnl: float | None = None
        while True:
            try:
                event = event_stream.send(admission)
            except StopIteration:
                break
            admission = None
            if event == "settle":
                advance(settlement_timestamp)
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
                if _post_settlement_rates is not None:
                    fill_rates.update(_post_settlement_rates)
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
                    advance(order.timestamp)
            else:
                drain = getattr(owner, "drain", None)
                recheck = getattr(owner, "recheck", None)
                if drain is not None and recheck is not None:
                    if drain():
                        assert last_pushed is not None
                        if recheck(last_pushed):
                            drain()
                elif last_pushed is not None:
                    advance(last_pushed)
        if _submissions is not None or _owner_wakeups:
            _gateway.release()
        multipliers.update(final_multipliers)
        end_timestamp = (
            max((settlement_timestamp, *(_decision_times or ())))
            if _decision_times is not None
            else settlement_timestamp
        )
        advance(end_timestamp, window_end=_finalize)
        if not _finalize and begin_day is not None:
            recheck = getattr(owner, "recheck", None)
            drain = getattr(owner, "drain", None)
            if recheck is not None and drain is not None and recheck(end_timestamp):
                drain()
        if _finalize:
            _feed.close()
            advance(end_timestamp)
    finally:
        end_day = getattr(owner, "end_day", None)
        unbind_batch_account = getattr(owner, "unbind_batch_account", None)
        try:
            try:
                try:
                    if bound and bind_economics is not None:
                        bind_economics(None)
                finally:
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
            elif snapshot.filled_quantity or snapshot.placed_at is not None:
                _fill_history[order_id] = snapshot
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

    Whole-lot mode admits futures using per-contract inputs. A day containing contracts
    outside the qualified index group uses gross collateral for the account, a conservative
    simulation without exchange offsets. The optional leverage limit applies to gross
    marked exposure against equity after estimated opening costs at admission.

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
        if session is None:
            import joseph_trading_gw

            session = joseph_trading_gw.open_session(
                "NaiveBarGateway",
                feed=self._feed,
                cost_inputs=cost_inputs,
                fill_timing=fill_timing,
            )
        self._session_counter = _CountingSession(session)
        self._decision_views: dict[datetime, joseph_exec.AsOfView] = {}
        self._liquidation_timestamp: datetime | None = None
        self._strict_session_order = False
        self._owner_wakeups = False
        self._planner = (
            _ExecutionPlanningPort(self._execution) if self._execution is not None else None
        )
        self._external_owner = owner is not None
        self._owner = (
            owner
            if owner is not None
            else open_order_owner(order_owner, session=self._session_counter, planner=self._planner)
        )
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
        post_settlement_decision_times: Sequence[datetime] | None = None,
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
        if post_settlement_decision_times is not None and (
            not next_close
            or funded
            or decision_bars_to_feed
            or on_opportunity is not None
            or len(post_settlement_decision_times) != len(opportunities)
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
        if self._settlement_timestamp is not None:
            try:
                starts = [events[0][1].timestamp] if events else []
                if self._strict_session_order:
                    starts.extend(
                        bar.timestamp for group in contract_bars or () for bar in group.values()
                    )
                    starts.extend((economic_updates or {}).keys())
                if min(starts, default=settlement_timestamp) <= self._settlement_timestamp:
                    raise ValueError("day must follow previous settlement")
            except TypeError as exc:
                raise ValueError("incompatible timestamps") from exc
        if not isfinite(portfolio_transfer):
            raise ValueError("invalid portfolio transfer")
        day_start = min((bar.timestamp for _, bar in events), default=settlement_timestamp)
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
                _submissions=submissions,
                _arrivals=arrivals,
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
            )
        except BaseException:
            # A day that asked something of the gateway, applied one of its reports, or pushed a
            # bar while an order was held (the gateway may have filled it before failing) cannot
            # be replayed on this session; bars alone leave nothing to diverge on.
            reached_gateway = (
                self._session_counter.calls > calls_before
                or self._session_counter.reports_seen > reports_before
                or (bool(held_before) and self._feed.pushed > pushed_before)
                or (self._external_owner and owner_touched[0])
            )
            self._owner.restore(owner_before)
            if self._planner is not None and planner_orders_before is not None:
                self._planner.orders.clear()
                self._planner.orders.update(planner_orders_before)
            self._failed = self._failed or reached_gateway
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
    ) -> DayResult:
        if self._funded:
            raise ValueError("cannot change account funding policy during replay")
        self._symbols.update(order.symbol for order, _ in events)
        if any(order.order_id in self._order_ids for order, _ in events):
            raise ValueError("order id already used")
        if self._date is not None and trading_date <= self._date:
            raise ValueError("trading dates must increase")
        if self._settlement_timestamp is not None:
            try:
                if not events and settlement_timestamp <= self._settlement_timestamp:
                    raise ValueError("settlement must follow previous settlement")
                if events and events[0][1].timestamp <= self._settlement_timestamp:
                    raise ValueError("events must follow previous settlement")
            except TypeError as exc:
                raise ValueError("incompatible timestamps") from exc
        ledger = self._ledger._fork() if self._ledger is not None else None
        positions = deepcopy(self._positions)
        positions.reset_daily_pnl()
        if ledger is None and events:
            ledger = LedgerStore(self._initial_capital, init_timestamp=events[0][1].timestamp)
        self._require_usable()
        owner_before = self._owner.checkpoint()
        held_before = self.unfinished_contracts
        calls_before, reports_before = (
            self._session_counter.calls,
            self._session_counter.reports_seen,
        )
        pushed_before = self._feed.pushed
        owner_touched = [False]
        fill_history = dict(self._fill_history)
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
            )
        except BaseException:
            # A day that asked something of the gateway, applied one of its reports, or pushed a
            # bar while an order was held (the gateway may have filled it before failing) cannot
            # be replayed on this session; bars alone leave nothing to diverge on.
            reached_gateway = (
                self._session_counter.calls > calls_before
                or self._session_counter.reports_seen > reports_before
                or (bool(held_before) and self._feed.pushed > pushed_before)
                or (self._external_owner and owner_touched[0])
            )
            self._owner.restore(owner_before)
            self._failed = self._failed or reached_gateway
            raise
        self._ledger = ledger
        self._positions = positions
        self._fill_history = fill_history
        self._date = trading_date
        self._settlement_timestamp = settlement_timestamp
        self._order_ids.update(order.order_id for order, _ in events)
        return result

    def _require_usable(self) -> None:
        if self._failed:
            raise ValueError(
                "a failed day reached the gateway session; open a new engine to replay"
            )
