import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, time
from itertools import groupby
from math import fsum, isfinite, nextafter
from typing import Any, Protocol

import joseph_exec
from joseph_api.execution import ExecutionReport, ExecutionReportKind, OrderCommand
from joseph_trading_gw import GatewaySession

from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.economics import account_collateral_margin
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.hard_risk import SimpleMarginChecker
from joseph_mini.trading.ledger import EntryType, LedgerEntry, LedgerStore
from joseph_mini.trading.models import Bar, Fill, Order, PhysicalAccount, Position
from joseph_mini.trading.oms import OrderManager, OrderSnapshot
from joseph_mini.trading.position import PositionManager
from joseph_mini.trading.settlement import settle_day
from joseph_mini.trading.target_execution import plan_target_execution, plan_target_legs


class CostRecord(Protocol):
    @property
    def rate(self) -> float: ...

    @property
    def fixed_per_lot(self) -> float: ...

    @property
    def multiplier(self) -> float: ...


class CostInputs(Protocol):
    def cost(self, symbol: str, trading_day: date, at: datetime) -> CostRecord: ...


@dataclass(frozen=True, slots=True)
class AllocationRequest:
    """One target opportunity as requested by the strategy and as admitted for execution."""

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
    _oms: OrderManager | None = None,
    _reserved_margins: dict[str, OpeningMargin] | None = None,
    _held_orders: dict[str, tuple[Order, Bar, tuple[date, int]]] | None = None,
    _known_orders: dict[str, Order] | None = None,
    _cancel_reasons: dict[str, str] | None = None,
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
    symbols.update(order.symbol for order, _, _ in (_held_orders or {}).values())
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
    oms = _oms if _oms is not None else OrderManager()
    held_orders = _held_orders if _held_orders is not None else {}
    known_orders = _known_orders if _known_orders is not None else {}
    cancel_reasons = _cancel_reasons if _cancel_reasons is not None else {}
    published: set[str] = set()
    waiting_margins = _reserved_margins if _reserved_margins is not None else {}
    last_pushed: datetime | None = None
    admitted_record: OpeningMargin | None = None
    fills: list[Fill] = []
    snapshots: list[OrderSnapshot] = []
    allocations: list[AllocationRequest] = []
    actions: list[OrderAction] = []
    latest: dict[str, Bar] = {}

    def margin_state(
        exclude: str | None = None,
        pending_released: bool = False,
    ) -> tuple[list[Position], float, float, float, float]:
        held = positions.get_all_positions()
        long_hold = short_hold = 0.0
        for candidate, _, _ in held_orders.values():
            # An order the owner asked to cancel keeps its reservation until the gateway confirms
            # or it fills, so a later admission cannot spend it; the re-check that asked treats it
            # as released while it decides about the other orders of the same pass.
            if (
                candidate.offset == "OPEN"
                and candidate.order_id != exclude
                and not (pending_released and candidate.order_id in cancel_reasons)
            ):
                value = waiting_margins[candidate.order_id].reserved_margin
                if candidate.side == "BUY":
                    long_hold += value
                else:
                    short_hold += value
        long_margin = fsum((fsum(p.margin for p in held if p.direction == "LONG"), long_hold))
        short_margin = fsum((fsum(p.margin for p in held if p.direction == "SHORT"), short_hold))
        return held, long_hold, short_hold, long_margin, short_margin

    def estimate_fee(config: Any, at: datetime, price: float, quantity: float) -> float:
        raw = price * quantity * config.multiplier * config.rate + quantity * config.fixed_per_lot
        estimator = getattr(_gateway, "estimate_opening_fee", None)
        value = (
            estimator(
                symbol=config.symbol,
                trading_day=config.trading_date,
                at=at,
                price=price,
                quantity=quantity,
            )
            if estimator is not None
            else raw
        )
        if value is None:
            value = raw
        if not isfinite(value) or value < 0:
            raise ValueError("fee estimate requires finite non-negative economics")
        return float(value)

    def observe(bar: Bar) -> None:
        previous_bar = latest.get(bar.symbol)
        if previous_bar is None or previous_bar.timestamp <= bar.timestamp:
            latest[bar.symbol] = bar

    def forget(order_id: str) -> None:
        held_orders.pop(order_id, None)
        waiting_margins.pop(order_id, None)

    def refresh_margins() -> None:
        for order, decision_bar, _ in held_orders.values():
            if order.offset == "OPEN" and order.order_id not in cancel_reasons:
                price = latest.get(order.symbol, decision_bar).close
                _, _, _, long_margin, short_margin = margin_state(
                    order.order_id, pending_released=True
                )
                account = PhysicalAccount(
                    balance=ledger.balance(),
                    frozen_margin=max(long_margin, short_margin),
                    frozen_cash=0.0,
                )
                waiting_margins[order.order_id] = opening_margin(
                    order,
                    decision_bar.close,
                    price,
                    multipliers[order.symbol],
                    fill_rates[order.symbol],
                    account,
                )

    def recheck(stamp: datetime) -> bool:
        """Ask the gateway to cancel, in reverse decision order, a held opening order that the
        account can no longer fund. The order stays open until the gateway confirms, so a fill
        that happened before the cancellation took effect is still applied."""
        refresh_margins()
        cancelled = False
        marked = sorted(
            (
                key
                for key, (order, _, _) in held_orders.items()
                if order.offset == "OPEN" and key not in cancel_reasons
            ),
            key=lambda key: held_orders[key][2],
            reverse=True,
        )
        for order_id in marked:
            order, decision_bar, decision = held_orders[order_id]
            record = waiting_margins[order_id]
            reason, _ = admit_opening(
                order,
                decision_bar.close,
                latest.get(order.symbol, decision_bar).close,
                exclude=order_id,
                record=record,
                pending_released=True,
            )
            if reason is not None:
                _gateway.cancel(order_id)
                cancel_reasons[order_id] = reason
                refresh_margins()
                cancelled = True
                day, index = decision
                actions.append(
                    OrderAction(
                        day,
                        stamp,
                        order_id,
                        f"{day.isoformat()}#{index}",
                        "cancel",
                        reason,
                        record.required_margin,
                        record.available_margin,
                    )
                )
        return cancelled

    def execution_events() -> Iterator[str | _Submit]:
        """Push each moment's bars, then yield its submissions in decision-time order."""
        nonlocal last_pushed
        if _target is None:
            for _, grouped in groupby(events, key=lambda event: event[1].timestamp):
                same_time = list(grouped)
                for observed in {bar.symbol: bar for _, bar in same_time}.values():
                    _feed.push(observed)
                    observe(observed)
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
                observe(observed)
                last_pushed = observed.timestamp
            yield "drain"
            batch = decisions.get(batch_stamp)
            if not batch:
                continue
            timestamp = batch_stamp.time()
            if _session_admission and (
                time(11, 25) <= timestamp <= time(11, 30)
                or time(14, 55) <= timestamp <= time(15, 0)
            ):
                allocations.extend(
                    AllocationRequest(index, symbol, quantity, None, "session admission window")
                    for index, (symbol, quantity, _, _) in batch
                )
                continue
            waiting_symbols = {order.symbol for order, _, _ in held_orders.values()}
            held, _, _, long_margin, short_margin = margin_state()
            balance = ledger.balance()
            capital = max(0.0, balance - max(long_margin, short_margin))
            margin = max(0.0, balance - max(long_margin, short_margin))
            admitted = []
            seen: set[str] = set()
            admitted_scopes: list[set[str]] = []
            for index, (symbol, quantity, managed, opportunity) in sorted(
                batch, key=lambda row: (row[1][0][6:-4], row[1][0])
            ):
                if _resize_target is not None:
                    active = bool(held)
                    pending = bool(waiting_symbols) or any(
                        oms.snapshot(order_id).status not in {"FILLED", "CANCELLED", "REJECTED"}
                        for order_id in known_orders
                    )
                    quantity = _resize_target(index, symbol, quantity, active, pending)
                requested = quantity
                if symbol in seen or any(managed & other for other in admitted_scopes):
                    raise ValueError("overlapping targets in allocation batch")
                seen.add(symbol)
                admitted_scopes.append(managed)
                if managed & waiting_symbols:
                    allocations.append(
                        AllocationRequest(index, symbol, quantity, None, "order pending")
                    )
                    continue
                if symbol not in opportunity:
                    raise ValueError(f"missing bar for {symbol}")
                direction = "LONG" if quantity > 0 else "SHORT"
                covered = fsum(
                    p.quantity for p in held if p.symbol == symbol and p.direction == direction
                )
                unit_margin = opportunity[symbol].close * multipliers[symbol] * fill_rates[symbol]
                config = cost_inputs.cost(symbol, trading_date, opportunity[symbol].timestamp)
                unit_fee = estimate_fee(
                    config, opportunity[symbol].timestamp, opportunity[symbol].close, 1
                )
                if not all(
                    isfinite(value) for value in (unit_margin, unit_fee, unit_margin + unit_fee)
                ):
                    raise ValueError("allocation requires finite economics")
                same, opposite = (
                    (long_margin, short_margin) if quantity > 0 else (short_margin, long_margin)
                )
                offset = max(0.0, opposite - same)
                if quantity and unit_margin <= 0:
                    raise ValueError("allocation requires positive opening margin")
                if quantity:
                    free = offset / unit_margin
                    opening = (
                        capital / unit_fee
                        if unit_fee > 0 and capital < free * unit_fee
                        else (capital + offset) / (unit_margin + unit_fee)
                    )
                    opening = min(opening, (margin + offset) / unit_margin)
                    if opening > 0:
                        opening_fee = estimate_fee(
                            config,
                            opportunity[symbol].timestamp,
                            opportunity[symbol].close,
                            opening,
                        )
                        opening = min(
                            opening, max(0.0, (capital + offset - opening_fee) / unit_margin)
                        )
                    if balance < max(same, opposite):
                        opening = 0.0
                    target = min(abs(quantity), covered + opening)
                    for _ in range(8):
                        if target <= covered:
                            break
                        new = target - covered
                        debit = max(0.0, new * unit_margin - offset)
                        gross = opportunity[symbol].close * new * multipliers[symbol]
                        gross_margin = gross * fill_rates[symbol]
                        fee = estimate_fee(
                            config, opportunity[symbol].timestamp, opportunity[symbol].close, new
                        )
                        side_after = fsum((same, gross_margin))
                        collateral_after = max(side_after, opposite)
                        if (
                            debit + new * unit_fee <= capital
                            and debit <= margin
                            and balance - fee >= collateral_after
                        ):
                            break
                        target = nextafter(target, 0.0)
                    else:
                        raise ValueError("allocation cannot safely represent finite economics")
                    new = max(0.0, target - covered)
                    fee = estimate_fee(
                        config, opportunity[symbol].timestamp, opportunity[symbol].close, new
                    )
                    debit = max(0.0, new * unit_margin - offset)
                    balance -= fee
                    capital = max(0.0, capital - debit - fee)
                    margin = max(0.0, margin - debit)
                    if quantity > 0:
                        long_margin = fsum((long_margin, new * unit_margin))
                    else:
                        short_margin = fsum((short_margin, new * unit_margin))
                    quantity = target if quantity > 0 else -target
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
            for opportunity_index, symbol, quantity, managed, opportunity in (
                sorted(admitted) if _next_open else admitted
            ):
                if _next_open:
                    plan = plan_target_legs(
                        symbol=symbol,
                        target_quantity=quantity,
                        positions=positions.get_all_positions(),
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
                            try:
                                accepted = oms.snapshot(candidate.order_id).status == "ACCEPTED"
                            except KeyError:
                                accepted = False
                            if accepted:
                                held_orders[candidate.order_id] = (
                                    candidate,
                                    current,
                                    (trading_date, opportunity_index),
                                )
                                if candidate.offset == "OPEN":
                                    assert admitted_record is not None
                                    waiting_margins[candidate.order_id] = admitted_record
                                else:
                                    closing_ids.append(candidate.order_id)
                            elif leg.offset != "OPEN":
                                closes_placed = False
                    continue
                attempt = 0
                while True:
                    plan = plan_target_execution(
                        symbol=symbol,
                        target_quantity=quantity,
                        positions=positions.get_all_positions(),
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

    def admit_opening(
        order: Order,
        decision_price: float,
        price: float,
        exclude: str | None = None,
        record: OpeningMargin | None = None,
        pending_released: bool = False,
    ) -> tuple[str | None, OpeningMargin]:
        held, long_hold, short_hold, long_margin, short_margin = margin_state(
            exclude, pending_released=pending_released
        )
        margin_checker = SimpleMarginChecker(
            margin_basis="cffex_index_larger_side",
            reserved_open_long_margin=long_hold,
            reserved_open_short_margin=short_hold,
        )
        account = PhysicalAccount(
            balance=ledger.balance(),
            frozen_margin=max(long_margin, short_margin),
            frozen_cash=0.0,
        )
        if record is None:
            record = opening_margin(
                order,
                decision_price,
                price,
                multipliers[order.symbol],
                fill_rates[order.symbol],
                account,
            )
        decision = margin_checker.check_margin(
            order.model_copy(update={"price": price}),
            account,
            multipliers[order.symbol],
            fill_rates[order.symbol],
            held,
        )
        config = cost_inputs.cost(order.symbol, trading_date, order.timestamp)
        fee = estimate_fee(config, order.timestamp, price, order.quantity)
        collateral_after = account.frozen_margin + decision.required_margin
        if not isfinite(fee) or not isfinite(collateral_after):
            raise ValueError("opening requires finite economics")
        if (
            not decision.approved
            or record.available_margin < decision.required_margin
            or (account.balance - fee < collateral_after)
        ):
            return decision.reason or "Insufficient funds for opening fee", record
        return None, record

    def land(order: Order, fill: Fill) -> None:
        positions.validate_fill_batch([fill], target_leg=order.target_leg)
        oms.apply_fill(fill)
        accounting.apply(
            fill,
            multiplier=multipliers[fill.symbol],
            margin_rate=fill_rates[fill.symbol],
        )
        fills.append(fill)

    def drain() -> bool:
        """Apply the gateway's reports in order. The order manager refuses a fill beyond the
        remaining quantity and a fill for a cancelled order; the same fill twice changes nothing."""
        landed = False
        ended: list[str] = []
        for report in _gateway.reports():
            if report.kind is ExecutionReportKind.RECEIVED:
                continue
            order = known_orders.get(report.order_id)
            if order is None:
                raise ValueError(f"report for an unknown order: {report.order_id}")
            if report.kind is ExecutionReportKind.PLACED:
                oms.mark_placed(report.order_id, report.venue_clock)
                continue
            if report.kind is ExecutionReportKind.FILL:
                if report.trading_day != trading_date:
                    raise ValueError("fill trading date differs from the replayed day")
                assert report.price is not None and report.quantity is not None
                fee = getattr(report, "fee", None)
                if fee is None:
                    raise ValueError("fill fee is required")
                fill = Fill(
                    fill_id=report.report_id,
                    order_id=report.order_id,
                    timestamp=report.venue_clock,
                    trading_date=report.trading_day,
                    symbol=order.symbol,
                    side=order.side,
                    offset=order.offset,
                    fill_price=report.price,
                    fill_quantity=report.quantity,
                    fee=fee,
                    reference_bar_open=None,
                )
                if oms.has_fill(report.report_id):
                    oms.apply_fill(fill)
                    continue
                land(order, fill)
                landed = True
            elif report.kind is ExecutionReportKind.CANCEL:
                if oms.snapshot(report.order_id).status in ("ACCEPTED", "PARTIAL"):
                    oms.cancel(report.order_id, cancel_reasons.get(report.order_id, report.reason))
            else:
                oms.reject(report.order_id, report.reason or "rejected")
            if oms.snapshot(report.order_id).status in ("FILLED", "CANCELLED", "REJECTED"):
                ended.append(report.order_id)
        for order_id in dict.fromkeys(ended):
            forget(order_id)
            cancel_reasons.pop(order_id, None)
            if order_id not in published:
                published.add(order_id)
                snapshots.append(oms.snapshot(order_id))
        return landed

    def submit(event: _Submit) -> None:
        nonlocal admitted_record
        order, bar = event.order, event.bar
        if should_submit is not None and not should_submit(
            order.model_copy(deep=True),
            bar.model_copy(deep=True),
            tuple(fill.model_copy(deep=True) for fill in fills),
        ):
            return
        if event.decision_id is not None and _execution is not None:
            command = OrderCommand(
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                offset=order.offset,
                type=order.order_type,
                quantity=order.quantity,
                price=order.price,
                timing="next_open" if _next_open else "same_close",
                as_of=bar.timestamp,
                after=event.after,
            )

            def admitted(command: OrderCommand) -> None:
                child = Order(
                    order_id=command.order_id,
                    timestamp=command.as_of,
                    symbol=command.symbol,
                    side=command.side,
                    offset=command.offset,
                    order_type=command.type,
                    quantity=command.quantity,
                    price=command.price,
                )
                place(child, bar, command)

            _execution.execute(
                joseph_exec.PlannedOrder(command, event.decision_id, event.leg),
                data=_decision_views.get(bar.timestamp) if _decision_views is not None else None,
                submit=admitted,
            )
        else:
            place(order, bar)

    def place(order: Order, bar: Bar, command: OrderCommand | None = None) -> None:
        nonlocal admitted_record
        oms.submit(order)
        if order.offset == "OPEN":
            reason, admitted_record = admit_opening(order, bar.close, bar.close)
            if reason is not None:
                published.add(order.order_id)
                snapshots.append(oms.reject(order.order_id, reason))
                return
        oms.accept(order.order_id)
        forced = order.intent_source == "BACKTEST_FINALIZE"
        if command is None:
            command = OrderCommand(
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                offset=order.offset,
                type=order.order_type,
                quantity=order.quantity,
                price=order.price,
                timing="same_close" if forced or not _next_open else "next_open",
                as_of=bar.timestamp,
            )
        known_orders[order.order_id] = order
        _gateway.submit(command)
        if drain() and recheck(bar.timestamp):
            drain()
        snapshot = oms.snapshot(order.order_id)
        if forced and snapshot.status != "FILLED":
            raise ValueError(f"forced close returned no fill for {order.symbol}")
        if (
            _target is not None
            and snapshot.status != "FILLED"
            and 0 < snapshot.filled_quantity < order.quantity
        ):
            raise ValueError("partial target order cannot be safely replanned")

    for event in execution_events():
        if isinstance(event, _Submit):
            submit(event)
        elif drain():
            assert last_pushed is not None
            if recheck(last_pushed):
                drain()
    multipliers.update(final_multipliers)
    if recheck(settlement_timestamp):
        drain()
    if _finalize:
        _feed.close()
        drain()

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
        self._gateway = _CountingSession(session)
        self._held_orders: dict[str, tuple[Order, Bar, tuple[date, int]]] = {}
        self._known_orders: dict[str, Order] = {}
        self._cancel_reasons: dict[str, str] = {}
        self._failed = False
        self._initial_capital = initial_capital
        self._multiplier = multiplier
        self._margin_rate = margin_rate
        self._cost_inputs = cost_inputs
        self._ledger: LedgerStore | None = None
        self._positions = PositionManager()
        self._oms = OrderManager()
        self._reserved_margins: dict[str, OpeningMargin] = {}
        self._date: date | None = None
        self._settlement_timestamp: datetime | None = None
        self._order_ids: set[str] = set()
        self._decision_views: Mapping[datetime, joseph_exec.AsOfView] = {}

    def set_decision_views(self, views: Mapping[datetime, joseph_exec.AsOfView]) -> None:
        self._decision_views = dict(views)

    @property
    def unfinished_contracts(self) -> frozenset[str]:
        return frozenset(
            order.symbol
            for order_id, order in self._known_orders.items()
            if self._oms.snapshot(order_id).status not in {"FILLED", "CANCELLED", "REJECTED"}
        ) | frozenset(order.symbol for order, _, _ in self._held_orders.values())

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
            pending = self.unfinished_contracts if self._held_orders else set()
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
        used_ids = set(self._order_ids)
        oms = self._oms._fork()
        reserved_margins = self._reserved_margins.copy()
        self._require_usable()
        held_before, known_before = self._held_orders.copy(), self._known_orders.copy()
        reasons_before = self._cancel_reasons.copy()
        calls_before, reports_before = self._gateway.calls, self._gateway.reports_seen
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
                _gateway=self._gateway,
                _feed=self._feed,
                _oms=oms,
                _reserved_margins=reserved_margins,
                _held_orders=self._held_orders,
                _known_orders=self._known_orders,
                _cancel_reasons=self._cancel_reasons,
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
                self._gateway.calls > calls_before
                or self._gateway.reports_seen > reports_before
                or (bool(held_before) and self._feed.pushed > pushed_before)
            )
            self._held_orders, self._known_orders = held_before, known_before
            self._cancel_reasons = reasons_before
            self._failed = self._failed or reached_gateway
            raise
        self._ledger, self._positions = ledger, positions
        self._oms, self._reserved_margins = oms, reserved_margins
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
        oms = self._oms._fork()
        reserved_margins = self._reserved_margins.copy()
        self._require_usable()
        held_before, known_before = self._held_orders.copy(), self._known_orders.copy()
        reasons_before = self._cancel_reasons.copy()
        calls_before, reports_before = self._gateway.calls, self._gateway.reports_seen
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
                _gateway=self._gateway,
                _feed=self._feed,
                _oms=oms,
                _reserved_margins=reserved_margins,
                _held_orders=self._held_orders,
                _known_orders=self._known_orders,
                _cancel_reasons=self._cancel_reasons,
            )
        except BaseException:
            # A day that asked something of the gateway, applied one of its reports, or pushed a
            # bar while an order was held (the gateway may have filled it before failing) cannot
            # be replayed on this session; bars alone leave nothing to diverge on.
            reached_gateway = (
                self._gateway.calls > calls_before
                or self._gateway.reports_seen > reports_before
                or (bool(held_before) and self._feed.pushed > pushed_before)
            )
            self._held_orders, self._known_orders = held_before, known_before
            self._cancel_reasons = reasons_before
            self._failed = self._failed or reached_gateway
            raise
        self._ledger = ledger
        self._positions = positions
        self._oms, self._reserved_margins = oms, reserved_margins
        self._date = trading_date
        self._settlement_timestamp = settlement_timestamp
        self._order_ids.update(order.order_id for order, _ in events)
        return result

    def _require_usable(self) -> None:
        if self._failed:
            raise ValueError(
                "a failed day reached the gateway session; open a new engine to replay"
            )
