import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
from itertools import groupby
from math import isfinite
from typing import Any, Protocol

import joseph_exec
from joseph_api.execution import ExecutionReport, LogicalOrder, OrderCommand, PhysicalOrder
from joseph_trading_gw import GatewaySession

from joseph_mini.oms import open_order_owner
from joseph_mini.oms.protocols import OrderOwner, PlanningState, PlanningTrigger, PlanResult
from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.day_context import (
    AllocationRequest,
    MiniDayContext,
    OrderAction,
    opening_margin,
)
from joseph_mini.trading.economics import account_collateral_margin
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.hard_risk import SimpleMarginChecker
from joseph_mini.trading.ledger import EntryType, LedgerEntry, LedgerStore
from joseph_mini.trading.models import Bar, Fill, Order, Position
from joseph_mini.trading.oms import OrderSnapshot
from joseph_mini.trading.position import PositionManager
from joseph_mini.trading.settlement import settle_day
from joseph_mini.trading.target_execution import plan_target_execution, plan_target_legs

__all__ = [
    "AllocationRequest",
    "CostInputs",
    "CostRecord",
    "DayResult",
    "OrderAction",
    "SimpleMarginChecker",
    "TradingDayEngine",
    "opening_margin",
    "replay_day",
]


class CostRecord(Protocol):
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
        self._views: Mapping[datetime, joseph_exec.AsOfView] = {}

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
        view = self._views.get(at)
        plan = getattr(self._execution, "plan", None)
        if plan is None:
            commands: list[OrderCommand] = []
            self._execution.execute(planned, data=view, submit=commands.append)
            children = [
                PhysicalOrder.model_validate({**c.model_dump(), "logical_order_id": order.order_id})
                for c in commands
            ]
        else:
            from dataclasses import asdict

            children = [
                PhysicalOrder.model_validate(asdict(child)) for child in plan(planned, data=view)
            ]
        return PlanResult(tuple(children))


class _CountingSession:
    """The gateway session with a count of what was asked of it and of what it reported."""

    def __init__(self, session: GatewaySession) -> None:
        self._session = session
        self.calls = 0
        self.reports_seen = 0

    def submit(self, command: OrderCommand) -> None:
        self.calls += 1
        self._session.submit(command)

    def cancel(self, order_id: str) -> None:
        self.calls += 1
        self._session.cancel(order_id)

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


def replay_day(
    *,
    trading_date: date,
    events: Sequence[tuple[Order, Bar]],
    initial_capital: float,
    multiplier: float | Mapping[str, float],
    margin_rate: float | Mapping[str, float],
    cost_inputs: CostInputs,
    settlement_price: float | Mapping[str, float],
    settlement_timestamp: datetime,
    margin_rates: Mapping[str, float] | None = None,
    should_submit: Callable[[Order, Bar, tuple[Fill, ...]], bool] | None = None,
    _ledger: LedgerStore | None = None,
    _positions: PositionManager | None = None,
    _gateway: _CountingSession,
    _feed: GatewayFeed,
    _owner: OrderOwner | None = None,
    _session_admission: bool = False,
    _finalize: bool = False,
    _target: tuple[Sequence[tuple[str, float, set[str], Mapping[str, Bar]]], set[str]]
    | None = None,
    _next_open: bool = False,
    _bars: Sequence[Mapping[str, Bar]] | None = None,
    _economic_updates: Mapping[datetime, Mapping[str, float]] | None = None,
    _resize_target: Callable[[int, str, float, bool, bool], float] | None = None,
    _execution: joseph_exec.Execution | None = None,
    _decision_views: Mapping[datetime, joseph_exec.AsOfView] | None = None,
) -> DayResult:
    """Replay index futures with scalar or per-contract fill economics."""
    if not isfinite(initial_capital) or initial_capital < 0:
        raise ValueError("invalid economics")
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
    fill_rates: dict[str, float] = {}
    for symbol in symbols:
        try:
            m = multiplier[symbol] if isinstance(multiplier, Mapping) else multiplier
            r = margin_rate[symbol] if isinstance(margin_rate, Mapping) else margin_rate
        except KeyError as exc:
            raise ValueError("missing per-contract economics") from exc
        try:
            valid = isfinite(m) and m > 0 and isfinite(r) and 0 <= r <= 1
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
    if any(re.fullmatch(r"CFFEX\.(?:IF|IH|IC|IM)[0-9]{4}", symbol) is None for symbol in symbols):
        raise ValueError("unsupported symbol for CFFEX index margin")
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
        if not isfinite(rate) or not 0 < rate <= 1:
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
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=positions)
    planner = _ExecutionPlanningPort(_execution) if _execution is not None else None
    if planner is not None:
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
    )
    begin_day = getattr(owner, "begin_day", None)
    if begin_day is not None:
        begin_day(context)
    last_pushed: datetime | None = None
    fills = context.fills
    snapshots = context.snapshots
    allocations = context.allocations
    actions = context.actions
    latest = context.latest_bars

    def execution_events() -> Iterator[str | _Submit]:
        """Push each moment's bars, then yield its submissions in decision-time order."""
        nonlocal last_pushed
        if _target is None:
            for _, grouped in groupby(events, key=lambda event: event[1].timestamp):
                same_time = list(grouped)
                for observed in {bar.symbol: bar for _, bar in same_time}.values():
                    _feed.push(observed)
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
            decisions.setdefault(next(iter(row[1][3].values())).timestamp, []).append(row)
        arriving: dict[datetime, dict[str, Bar]] = {}
        for mapping in _bars or ():
            for bar in mapping.values():
                arriving.setdefault(bar.timestamp, {})[bar.symbol] = bar
        # Every bar of a moment is pushed once, before anything is decided at that moment.
        updates = _economic_updates or {}
        for batch_stamp in sorted(decisions.keys() | arriving.keys() | updates.keys()):
            multipliers.update(updates.get(batch_stamp, {}))
            moment = arriving.get(batch_stamp, {})
            for _, (_, _, _, opportunity) in decisions.get(batch_stamp, ()):
                for bar in opportunity.values():
                    if bar.timestamp == batch_stamp:
                        moment[bar.symbol] = bar
            for observed in moment.values():
                _feed.push(observed)
                getattr(owner, "observe_bar", lambda bar: latest.update({bar.symbol: bar}))(
                    observed
                )
                last_pushed = observed.timestamp
            yield "drain"
            batch = decisions.get(batch_stamp)
            if not batch:
                continue
            admit = getattr(owner, "admit_target_batch", None)
            if admit is not None:
                admitted = admit(batch, batch_stamp, resize_target=_resize_target)
            else:
                admitted = []
                for index, (symbol, quantity, managed, opportunity) in batch:
                    if any(owner.has_open_order(item) for item in managed):
                        allocations.append(
                            AllocationRequest(index, symbol, quantity, None, "order pending")
                        )
                        continue
                    admitted.append((index, symbol, quantity, managed, opportunity))
                    allocations.append(AllocationRequest(index, symbol, quantity, quantity, None))
            for opportunity_index, symbol, quantity, managed, opportunity in (
                sorted(admitted) if _next_open else admitted
            ):
                if _next_open:
                    plan = plan_target_legs(
                        symbol=symbol,
                        target_quantity=quantity,
                        positions=getattr(owner, "held_positions", positions.get_all_positions)(),
                        managed_symbols=managed,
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
                            timestamp=current.timestamp,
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
                            yield _Submit(
                                candidate,
                                current,
                                tuple(closing_ids),
                                f"{trading_date.isoformat()}#{opportunity_index}",
                                attempt,
                            )
                            accepted = owner.has_open_order(candidate.symbol) or len(fills) > 0
                            if accepted and candidate.offset != "OPEN":
                                closing_ids.append(candidate.order_id)
                            elif not accepted and leg.offset != "OPEN":
                                closes_placed = False
                    continue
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
        if _finalize:
            last_bars = {
                symbol: bar
                for symbol, bar in latest.items()
                if bar.timestamp == settlement_timestamp
            }
            for index, position in enumerate(positions.get_all_positions()):
                if position.symbol not in last_bars:
                    raise ValueError(f"missing final bar for {position.symbol}")
                order_id = f"backtest-finalize-{trading_date.isoformat()}-{index}"
                if order_id in used_ids:
                    raise ValueError("order id already used")
                used_ids.add(order_id)
                yield _Submit(
                    Order(
                        order_id=order_id,
                        timestamp=settlement_timestamp,
                        symbol=position.symbol,
                        side="SELL" if position.direction == "LONG" else "BUY",
                        offset="CLOSE",
                        quantity=position.quantity,
                        intent_kind="FORCED_CLOSE",
                        intent_source="BACKTEST_FINALIZE",
                    ),
                    last_bars[position.symbol],
                )

    try:
        for event in execution_events():
            if isinstance(event, _Submit):
                order, bar = event.order, event.bar
                if should_submit is not None and not should_submit(
                    order.model_copy(deep=True),
                    bar.model_copy(deep=True),
                    tuple(fill.model_copy(deep=True) for fill in fills),
                ):
                    continue
                values = {
                    "order_id": order.order_id,
                    "symbol": order.symbol,
                    "side": order.side,
                    "offset": order.offset,
                    "type": order.order_type,
                    "quantity": order.quantity,
                    "price": order.price,
                    "timing": "next_open"
                    if _next_open and order.intent_source != "BACKTEST_FINALIZE"
                    else "same_close",
                    "as_of": bar.timestamp,
                    "after": event.after,
                }
                marks = {symbol: item.close for symbol, item in latest.items()}
                marks[order.symbol] = bar.close
                if event.decision_id is not None and _execution is not None:
                    owner.submit_logical(
                        LogicalOrder.model_validate(
                            {**values, "decision_id": event.decision_id, "leg": event.leg}
                        ),
                        marks=marks,
                        at=bar.timestamp,
                    )
                else:
                    owner.submit_physical(
                        PhysicalOrder.model_validate(
                            {**values, "logical_order_id": None, "deadline": None}
                        ),
                        marks=marks,
                        at=bar.timestamp,
                    )
            else:
                drain = getattr(owner, "drain", None)
                recheck = getattr(owner, "recheck", None)
                if drain is not None and recheck is not None:
                    if drain():
                        assert last_pushed is not None
                        if recheck(last_pushed):
                            drain()
                elif last_pushed is not None:
                    owner.step(
                        at=last_pushed, marks={symbol: bar.close for symbol, bar in latest.items()}
                    )
        multipliers.update(final_multipliers)
        owner.step(
            at=settlement_timestamp,
            marks={symbol: bar.close for symbol, bar in latest.items()},
            window_end=True,
        )
        if _finalize:
            _feed.close()
            owner.step(
                at=settlement_timestamp, marks={symbol: bar.close for symbol, bar in latest.items()}
            )
    finally:
        end_day = getattr(owner, "end_day", None)
        if end_day is not None:
            end_day()

    settlement_pnl = settle_day(
        positions,
        ledger,
        prices,
        multipliers,
        settlement_timestamp,
        margin_rates=margin_rates,
    )
    account_margin = account_collateral_margin(
        positions.get_all_positions(), margin_basis="cffex_index_larger_side"
    )
    if ledger.balance() < account_margin:
        raise ValueError("settlement would create an account deficit")
    return DayResult(
        tuple(snapshots),
        tuple(fills),
        tuple(p.model_copy(deep=True) for p in positions.get_all_positions()),
        tuple(ledger.entries()),
        ledger.balance(),
        settlement_pnl,
        account_margin,
        tuple(allocations),
        tuple(actions),
    )


class TradingDayEngine:
    """Preserve settled index-futures state between synchronous day replays.

    A day that fails leaves the carried state at the previous successful day, but its orders have
    reached the gateway session: the next replay on this engine raises, and a new engine is needed.
    """

    def __init__(
        self,
        *,
        initial_capital: float,
        multiplier: float | Mapping[str, float],
        margin_rate: float | Mapping[str, float],
        cost_inputs: CostInputs,
        session_admission: bool = False,
        gateway: GatewaySession | None = None,
        feed: GatewayFeed | None = None,
        execution: joseph_exec.Execution | None = None,
        route: bool = True,
        owner: OrderOwner | None = None,
    ) -> None:
        """Carry settled state between day replays. Without a session, the bar gateway `gw-bar`
        is opened on a fresh feed."""
        self._execution = (
            (execution if execution is not None else joseph_exec.open_execution("immediate"))
            if route
            else None
        )
        self._session_admission = session_admission
        self._feed = feed if feed is not None else GatewayFeed()
        session = gateway
        if session is None:
            import joseph_trading_gw

            session = joseph_trading_gw.open_session(
                "gw-bar", feed=self._feed, cost_inputs=cost_inputs
            )
        self._session_counter = _CountingSession(session)
        self._decision_views: dict[datetime, joseph_exec.AsOfView] = {}
        self._planner = (
            _ExecutionPlanningPort(self._execution) if self._execution is not None else None
        )
        self._owner = (
            owner
            if owner is not None
            else open_order_owner(
                "mini-reference", session=self._session_counter, planner=self._planner
            )
        )
        self._failed = False
        self._initial_capital = initial_capital
        self._multiplier = multiplier
        self._margin_rate = margin_rate
        self._cost_inputs = cost_inputs
        self._ledger: LedgerStore | None = None
        self._positions = PositionManager()
        self._date: date | None = None
        self._settlement_timestamp: datetime | None = None
        self._order_ids: set[str] = set()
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
        margin_rates: Mapping[str, float] | None = None,
        finalize: bool = False,
        next_open: bool = False,
        contract_bars: Sequence[Mapping[str, Bar]] | None = None,
        economic_updates: Mapping[datetime, Mapping[str, float]] | None = None,
        portfolio_transfer: float = 0.0,
        funding_timestamp: datetime | None = None,
        resize_target: Callable[[int, str, float, bool, bool], float] | None = None,
    ) -> DayResult:
        """Replay targets, including explicitly planned days with no opportunities.

        Finalization requires each open contract's bar at settlement time.
        """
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
        if self._date is not None and trading_date <= self._date:
            raise ValueError("trading dates must increase")
        if self._settlement_timestamp is not None:
            try:
                if (
                    events[0][1].timestamp if events else settlement_timestamp
                ) <= self._settlement_timestamp:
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
        self._symbols.update(
            key
            for _, _, managed, opportunity in opportunities
            for key in managed | set(opportunity)
        )
        used_ids = set(self._order_ids)
        self._require_usable()
        owner_before = self._owner.checkpoint()
        held_before = self.unfinished_contracts
        calls_before, reports_before = (
            self._session_counter.calls,
            self._session_counter.reports_seen,
        )
        pushed_before = self._feed.pushed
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
                _session_admission=self._session_admission,
                _finalize=finalize,
                _target=(opportunities, used_ids),
                _next_open=next_open,
                _bars=contract_bars,
                _economic_updates=economic_updates,
                _resize_target=resize_target,
                _execution=self._execution,
                _decision_views=self._decision_views,
            )
        except BaseException:
            # A day that asked something of the gateway, applied one of its reports, or pushed a
            # bar while an order was held (the gateway may have filled it before failing) cannot
            # be replayed on this session; bars alone leave nothing to diverge on.
            reached_gateway = (
                self._session_counter.calls > calls_before
                or self._session_counter.reports_seen > reports_before
                or (bool(held_before) and self._feed.pushed > pushed_before)
            )
            self._owner.restore(owner_before)
            self._failed = self._failed or reached_gateway
            raise
        self._ledger, self._positions = ledger, positions
        self._date, self._settlement_timestamp = trading_date, settlement_timestamp
        self._order_ids = used_ids
        return result

    def replay_day(
        self,
        *,
        trading_date: date,
        events: Sequence[tuple[Order, Bar]],
        settlement_price: float | Mapping[str, float],
        settlement_timestamp: datetime,
        margin_rates: Mapping[str, float] | None = None,
        should_submit: Callable[[Order, Bar, tuple[Fill, ...]], bool] | None = None,
    ) -> DayResult:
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
            )
        except BaseException:
            # A day that asked something of the gateway, applied one of its reports, or pushed a
            # bar while an order was held (the gateway may have filled it before failing) cannot
            # be replayed on this session; bars alone leave nothing to diverge on.
            reached_gateway = (
                self._session_counter.calls > calls_before
                or self._session_counter.reports_seen > reports_before
                or (bool(held_before) and self._feed.pushed > pushed_before)
            )
            self._owner.restore(owner_before)
            self._failed = self._failed or reached_gateway
            raise
        self._ledger = ledger
        self._positions = positions
        self._date = trading_date
        self._settlement_timestamp = settlement_timestamp
        self._order_ids.update(order.order_id for order, _ in events)
        return result

    def _require_usable(self) -> None:
        if self._failed:
            raise ValueError(
                "a failed day reached the gateway session; open a new engine to replay"
            )
