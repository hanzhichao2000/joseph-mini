import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, time
from itertools import groupby
from math import fsum, isfinite, nextafter

from joseph_mini.trading.accounting import FuturesFillAccounting
from joseph_mini.trading.economics import ProductCommissionConfig, account_collateral_margin
from joseph_mini.trading.fill_policy import FillPolicy, default_fill_policy
from joseph_mini.trading.hard_risk import SimpleMarginChecker
from joseph_mini.trading.ledger import LedgerEntry, LedgerStore
from joseph_mini.trading.models import Bar, Fill, Order, PhysicalAccount, Position
from joseph_mini.trading.oms import OrderManager, OrderSnapshot
from joseph_mini.trading.position import PositionManager
from joseph_mini.trading.settlement import settle_day
from joseph_mini.trading.target_execution import plan_target_execution


@dataclass(frozen=True, slots=True)
class AllocationRequest:
    """One target opportunity as requested by the strategy and as admitted for execution."""

    opportunity_index: int
    symbol: str
    requested_quantity: float
    admitted_quantity: float | None
    reason: str | None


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


def replay_day(
    *,
    trading_date: date,
    events: Sequence[tuple[Order, Bar]],
    initial_capital: float,
    multiplier: float | Mapping[str, float],
    margin_rate: float | Mapping[str, float],
    commission_config: ProductCommissionConfig | Mapping[str, ProductCommissionConfig],
    settlement_price: float | Mapping[str, float],
    settlement_timestamp: datetime,
    margin_rates: Mapping[str, float] | None = None,
    should_submit: Callable[[Order, Bar, tuple[Fill, ...]], bool] | None = None,
    _ledger: LedgerStore | None = None,
    _positions: PositionManager | None = None,
    _session_admission: bool = False,
    _finalize: bool = False,
    _target: tuple[Sequence[tuple[str, float, set[str], Mapping[str, Bar]]], set[str]]
    | None = None,
    _next_open: bool = False,
    _fill_bars: Sequence[Mapping[str, Bar | None]] | None = None,
    _open_bars: Mapping[str, Bar] | None = None,
    _pending: list[Order] | None = None,
    _fill_policy: FillPolicy | None = None,
) -> DayResult:
    """Replay index futures with scalar or per-contract fill economics.

    With ``_next_open`` a target order is submitted at its decision bar and filled at the
    next tradable bar's open; an order without a next bar in the session is carried in
    ``_pending`` to the next day's first bar, and cancelled at finalization.
    """
    if not isfinite(initial_capital) or initial_capital < 0:
        raise ValueError("invalid economics")
    if (
        _target is None
        and not events
        and (_positions is None or not _positions.get_all_positions())
    ):
        raise ValueError("at least one event or carried position is required")
    symbols = {order.symbol for order, _ in events}
    symbols.update(order.symbol for order in (_pending or ()))
    if _positions is not None:
        symbols.update(position.symbol for position in _positions.get_all_positions())
    multipliers: dict[str, float] = {}
    fill_rates: dict[str, float] = {}
    configs: dict[str, ProductCommissionConfig] = {}
    for symbol in symbols:
        try:
            m = multiplier[symbol] if isinstance(multiplier, Mapping) else multiplier
            r = margin_rate[symbol] if isinstance(margin_rate, Mapping) else margin_rate
            config = (
                commission_config[symbol]
                if isinstance(commission_config, Mapping)
                else commission_config
            )
        except KeyError as exc:
            raise ValueError("missing per-contract economics") from exc
        if not isinstance(config, ProductCommissionConfig):
            raise TypeError("invalid commission config")
        fees = (
            config.rate,
            config.fixed_per_lot,
            config.close_today_penalty,
            config.close_rate,
            config.close_today_rate,
            config.close_fixed_per_lot,
            config.close_today_fixed_per_lot,
        )
        try:
            valid = (
                isfinite(m)
                and m > 0
                and isfinite(r)
                and 0 <= r <= 1
                and all(x is None or (isfinite(x) and x >= 0) for x in fees)
            )
        except TypeError as exc:
            raise ValueError("invalid economics") from exc
        if not valid:
            raise ValueError("invalid economics")
        multipliers[symbol], fill_rates[symbol], configs[symbol] = m, r, config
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
    oms = OrderManager()
    policy = _fill_policy if _fill_policy is not None else default_fill_policy()
    pending: list[Order] = _pending if _pending is not None else []
    margin_checker = SimpleMarginChecker(margin_basis="cffex_index_larger_side")
    fills: list[Fill] = []
    snapshots: list[OrderSnapshot] = []
    allocations: list[AllocationRequest] = []

    def execution_events() -> Iterator[tuple[str, Order, Bar, Bar | None]]:
        """Yield ``("submit", order, decision bar, fill bar)`` then ``("fill", ...)``.

        Every decision of one timestamp is planned against the positions known at that
        time. Under ``_next_open`` the orders of a timestamp are submitted first and fill at
        the next bar's open before the next decision; an order without a next bar in the
        session is carried to the next day's first bar.
        """
        if _target is None:
            for order, bar in events:
                yield "submit", order, bar, bar
            return
        opportunities, used_ids = _target
        open_bars = _open_bars or {}
        # A fill waits until its bar arrives: it is released at that bar's open, before the
        # decision at that bar's close, and never before an earlier decision.
        waiting: list[tuple[Order, Bar, Bar]] = []
        for order in list(pending):
            first = open_bars.get(order.symbol)
            if first is not None:
                pending.remove(order)
                waiting.append((order, first, first))
        indexed = enumerate(opportunities)
        for _, grouped in groupby(
            indexed, key=lambda row: next(iter(row[1][3].values())).timestamp
        ):
            batch = list(grouped)
            batch_stamp = next(iter(batch[0][1][3].values())).timestamp
            timestamp = batch_stamp.time()
            ready = sorted(
                (entry for entry in waiting if entry[2].timestamp <= batch_stamp),
                key=lambda entry: entry[2].timestamp,
            )
            for entry in ready:
                waiting.remove(entry)
                yield "fill", *entry
            if _session_admission and (
                time(11, 25) <= timestamp <= time(11, 30)
                or time(14, 55) <= timestamp <= time(15, 0)
            ):
                allocations.extend(
                    AllocationRequest(index, symbol, quantity, None, "session admission window")
                    for index, (symbol, quantity, _, _) in batch
                )
                continue
            pending_symbols = {order.symbol for order in pending}
            waiting_symbols = {order.symbol for order, _, _ in waiting}
            held = positions.get_all_positions()
            long_margin = fsum(p.margin for p in held if p.direction == "LONG")
            short_margin = fsum(p.margin for p in held if p.direction == "SHORT")
            # Margin committed to orders that have not filled yet is not free capital.
            for order, decision_bar, _ in waiting:
                if order.offset != "OPEN":
                    continue
                committed = (
                    decision_bar.close
                    * order.quantity
                    * multipliers[order.symbol]
                    * fill_rates[order.symbol]
                )
                if order.side == "BUY":
                    long_margin = fsum((long_margin, committed))
                else:
                    short_margin = fsum((short_margin, committed))
            balance = ledger.balance()
            capital = max(0.0, balance - max(long_margin, short_margin))
            margin = max(0.0, balance - max(long_margin, short_margin))
            admitted = []
            seen: set[str] = set()
            admitted_scopes: list[set[str]] = []
            for index, (symbol, quantity, managed, opportunity) in sorted(
                batch, key=lambda row: (row[1][0][6:-4], row[1][0])
            ):
                requested = quantity
                if symbol in seen or any(managed & other for other in admitted_scopes):
                    raise ValueError("overlapping targets in allocation batch")
                seen.add(symbol)
                admitted_scopes.append(managed)
                if symbol in pending_symbols or symbol in waiting_symbols:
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
                config = configs[symbol]
                unit_fee = (
                    opportunity[symbol].close * multipliers[symbol] * config.rate
                    + config.fixed_per_lot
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
                        fee = gross * config.rate + new * config.fixed_per_lot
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
                    debit = max(0.0, new * unit_margin - offset)
                    balance -= (
                        opportunity[symbol].close * new * multipliers[symbol]
                    ) * config.rate + new * config.fixed_per_lot
                    capital = max(0.0, capital - debit - new * unit_fee)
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
            deferred: list[tuple[Order, Bar, Bar | None]] = []
            for opportunity_index, symbol, quantity, managed, opportunity in admitted:
                if _next_open:
                    plan = plan_target_execution(
                        symbol=symbol,
                        target_quantity=quantity,
                        positions=positions.get_all_positions(),
                        managed_symbols=managed,
                    )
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
                        fill_bar = (_fill_bars[opportunity_index] if _fill_bars else {}).get(
                            leg.symbol
                        )
                        deferred.append((candidate, current, fill_bar))
                        yield "submit", candidate, current, fill_bar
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
                    yield "submit", candidate, current, current
                    if len(fills) == previous_count:
                        break
                    attempt += 1
            for order, current, fill_bar in deferred:
                if fill_bar is None:
                    pending.append(order)
                else:
                    waiting.append((order, current, fill_bar))
        # Fills whose bar is after the last decision land at that bar's open, in time order.
        for order, current, fill_bar in sorted(waiting, key=lambda entry: entry[2].timestamp):
            yield "fill", order, current, fill_bar
        if _finalize:
            last_bars = {
                bar.symbol: bar for _, bar in events if bar.timestamp == settlement_timestamp
            }
            for index, position in enumerate(positions.get_all_positions()):
                if position.symbol not in last_bars:
                    raise ValueError(f"missing final bar for {position.symbol}")
                order_id = f"backtest-finalize-{trading_date.isoformat()}-{index}"
                if order_id in used_ids:
                    raise ValueError("order id already used")
                used_ids.add(order_id)
                yield (
                    "submit",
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
                    last_bars[position.symbol],
                )
            for order in list(pending):
                try:
                    oms.snapshot(order.order_id)
                except KeyError:
                    oms.submit(order)
                    oms.accept(order.order_id)
                snapshots.append(oms.cancel(order.order_id, "window end"))
            pending.clear()

    submitted_today: set[str] = set()

    def admit_opening(order: Order, price: float) -> bool:
        held = positions.get_all_positions()
        account = PhysicalAccount(
            balance=ledger.balance(),
            frozen_margin=account_collateral_margin(held, margin_basis="cffex_index_larger_side"),
            frozen_cash=0.0,
        )
        decision = margin_checker.check_margin(
            order.model_copy(update={"price": price}),
            account,
            multipliers[order.symbol],
            fill_rates[order.symbol],
            held,
        )
        config = configs[order.symbol]
        gross = price * order.quantity * multipliers[order.symbol]
        fee = gross * config.rate + order.quantity * config.fixed_per_lot
        collateral_after = account.frozen_margin + decision.required_margin
        if not isfinite(fee) or not isfinite(collateral_after):
            raise ValueError("opening requires finite economics")
        if not decision.approved or account.balance - fee < collateral_after:
            snapshots.append(
                oms.reject(order.order_id, decision.reason or "Insufficient funds for opening fee")
            )
            return False
        return True

    def apply(order: Order, simulated: list[Fill]) -> None:
        if not simulated:
            if order.intent_source == "BACKTEST_FINALIZE":
                raise ValueError(f"forced close returned no fill for {order.symbol}")
            snapshots.append(oms.cancel(order.order_id, "unfilled at day end"))
            return
        for fill in simulated:
            positions.validate_fill_batch([fill], target_leg=None)
            oms.apply_fill(fill)
            accounting.apply(
                fill,
                multiplier=multipliers[fill.symbol],
                margin_rate=fill_rates[fill.symbol],
                commission_config=configs[fill.symbol],
            )
            fills.append(fill)
        snapshot = oms.snapshot(order.order_id)
        if _target is not None and snapshot.status == "PARTIAL":
            raise ValueError("partial target order cannot be safely replanned")
        snapshots.append(snapshot)

    for kind, order, bar, fill_bar in execution_events():
        if kind == "fill":
            if order.order_id in submitted_today:
                apply(order, policy.simulate(order, bar, fill_bar))
                continue
            # Carried from an earlier session: today's economics were validated above and the
            # opening is admitted again at the fill price.
            oms.submit(order)
            submitted_today.add(order.order_id)
            if order.offset == "OPEN" and not admit_opening(order, bar.open):
                continue
            oms.accept(order.order_id)
            apply(order, policy.simulate(order, bar, fill_bar))
            continue
        if should_submit is not None and not should_submit(
            order.model_copy(deep=True),
            bar.model_copy(deep=True),
            tuple(fill.model_copy(deep=True) for fill in fills),
        ):
            continue
        oms.submit(order)
        submitted_today.add(order.order_id)
        if order.offset == "OPEN" and not admit_opening(order, bar.close):
            continue
        oms.accept(order.order_id)
        if _next_open and order.intent_source != "BACKTEST_FINALIZE":
            continue
        # A forced close fills at its settlement bar under either timing.
        apply(order, policy.simulate(order, bar, bar if _next_open else None))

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
    )


class TradingDayEngine:
    """Preserve settled index-futures state between synchronous day replays."""

    def __init__(
        self,
        *,
        initial_capital: float,
        multiplier: float | Mapping[str, float],
        margin_rate: float | Mapping[str, float],
        commission_config: ProductCommissionConfig | Mapping[str, ProductCommissionConfig],
        session_admission: bool = False,
        fill_policy: FillPolicy | None = None,
    ) -> None:
        self._session_admission = session_admission
        self._fill_policy = fill_policy
        self._initial_capital = initial_capital
        self._multiplier = multiplier
        self._margin_rate = margin_rate
        self._commission_config = commission_config
        self._ledger: LedgerStore | None = None
        self._positions = PositionManager()
        self._date: date | None = None
        self._settlement_timestamp: datetime | None = None
        self._order_ids: set[str] = set()
        self._pending: list[Order] = []

    def pending_symbols(self) -> tuple[str, ...]:
        """Contracts of orders still waiting for a fill from an earlier session."""
        return tuple(dict.fromkeys(order.symbol for order in self._pending))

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
        fill_bars: Sequence[Mapping[str, Bar | None]] | None = None,
        open_bars: Mapping[str, Bar] | None = None,
        next_open: bool = False,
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
        ledger = deepcopy(self._ledger) if self._ledger is not None else None
        positions = deepcopy(self._positions)
        positions.reset_daily_pnl()
        if ledger is None:
            ledger = LedgerStore(
                self._initial_capital,
                init_timestamp=events[0][1].timestamp if events else settlement_timestamp,
            )
        used_ids = set(self._order_ids)
        result = replay_day(
            trading_date=trading_date,
            events=events,
            initial_capital=self._initial_capital,
            multiplier=self._multiplier,
            margin_rate=self._margin_rate,
            commission_config=self._commission_config,
            settlement_price=settlement_price,
            settlement_timestamp=settlement_timestamp,
            margin_rates=margin_rates,
            _ledger=ledger,
            _positions=positions,
            _session_admission=self._session_admission,
            _finalize=finalize,
            _target=(opportunities, used_ids),
            _next_open=next_open,
            _fill_bars=fill_bars,
            _open_bars=open_bars,
            _pending=self._pending,
            _fill_policy=self._fill_policy,
        )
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
        ledger = deepcopy(self._ledger) if self._ledger is not None else None
        positions = deepcopy(self._positions)
        positions.reset_daily_pnl()
        if ledger is None and events:
            ledger = LedgerStore(self._initial_capital, init_timestamp=events[0][1].timestamp)
        result = replay_day(
            trading_date=trading_date,
            events=events,
            initial_capital=self._initial_capital,
            multiplier=self._multiplier,
            margin_rate=self._margin_rate,
            commission_config=self._commission_config,
            settlement_price=settlement_price,
            settlement_timestamp=settlement_timestamp,
            margin_rates=margin_rates,
            should_submit=should_submit,
            _ledger=ledger,
            _positions=positions,
            _fill_policy=self._fill_policy,
        )
        self._ledger = ledger
        self._positions = positions
        self._date = trading_date
        self._settlement_timestamp = settlement_timestamp
        self._order_ids.update(order.order_id for order, _ in events)
        return result
