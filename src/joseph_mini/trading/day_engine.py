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
from joseph_mini.trading.target_execution import plan_target_execution, plan_target_legs


@dataclass(frozen=True, slots=True)
class AllocationRequest:
    """One target opportunity as requested by the strategy and as admitted for execution."""

    opportunity_index: int
    symbol: str
    requested_quantity: float
    admitted_quantity: float | None
    reason: str | None
    decision_day: date | None = None


@dataclass(frozen=True, slots=True)
class DeferredIntent:
    order: Order
    reference_price: float
    multiplier: float
    margin_rate: float
    decision_day: date
    opportunity_index: int
    requested_quantity: float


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
    _pending: list[DeferredIntent] | None = None,
    _fill_policy: FillPolicy | None = None,
) -> DayResult:
    """Replay index futures with scalar or per-contract fill economics.

    Last-bar decisions under ``_next_open`` are deferred until a later session.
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
    if _target is not None:
        symbols.update(symbol for _, _, _, bars in _target[0] for symbol in bars)
    symbols.update(intent.order.symbol for intent in (_pending or ()))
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
    pending: list[DeferredIntent] = _pending if _pending is not None else []
    waiting: list[tuple[Order, Bar, Bar]] = []
    waiting_keys: dict[str, tuple[date, int]] = {}
    fills: list[Fill] = []
    snapshots: list[OrderSnapshot] = []
    allocations: list[AllocationRequest] = []

    def execution_events() -> Iterator[tuple[str, Order, Bar, Bar | None]]:
        """Yield ``("submit", order, decision bar, fill bar)`` then ``("fill", ...)``.

        Every decision of one timestamp is planned against the positions known at that
        time. Under ``_next_open`` intraday orders fill at the next bar's open; a decision
        with a leg that has no later bar, a last-bar decision included, becomes intents
        until a later session brings its bar, an opening leg after its closing legs.
        """
        if _target is None:
            for order, bar in events:
                yield "submit", order, bar, bar
            return
        opportunities, used_ids = _target
        open_bars = _open_bars or {}
        # The bars at which each decision's closing legs have filled in this session.
        closed_at: dict[tuple[date, int], list[datetime]] = {}

        def decision_of(intent: DeferredIntent) -> tuple[date, int]:
            return intent.decision_day, intent.opportunity_index

        def may_leave(intent: DeferredIntent, first: Bar) -> bool:
            """A closing leg leaves when its bar arrives. An opening leg leaves only after every
            closing leg of its decision and at a bar no earlier than theirs, so a roll never
            opens its new contract while the old one is still held."""
            if intent.order.offset != "OPEN":
                return True
            return not any(
                leg.order.offset != "OPEN" and decision_of(leg) == decision_of(intent)
                for leg in pending
            ) and all(stamp <= first.timestamp for stamp in closed_at.get(decision_of(intent), ()))

        def may_fill(entry: tuple[Order, Bar, Bar]) -> bool:
            """A submitted opening leg fills only once the closing legs of its decision have
            filled, and never at a bar earlier than theirs."""
            order, _, fill_bar = entry
            if order.offset != "OPEN":
                return True
            key = waiting_keys[order.order_id]
            return not any(
                e[0].offset != "OPEN" and waiting_keys[e[0].order_id] == key for e in waiting
            ) and all(stamp <= fill_bar.timestamp for stamp in closed_at.get(key, ()))

        carried = [
            (intent, open_bars[intent.order.symbol])
            for intent in list(pending)
            if intent.order.symbol in open_bars
        ]

        def drop_open_legs(key: tuple[date, int], reason: str) -> None:
            """A decision whose closing leg did not leave must not open its new contract."""
            for intent in [
                leg for leg in pending if leg.order.offset == "OPEN" and decision_of(leg) == key
            ]:
                pending.remove(intent)
                carried[:] = [entry for entry in carried if entry[0] is not intent]
                allocations.append(
                    AllocationRequest(
                        intent.opportunity_index,
                        intent.order.symbol,
                        intent.requested_quantity,
                        None,
                        f"not submitted: {reason}",
                        intent.decision_day,
                    )
                )
            for entry in [
                e
                for e in waiting
                if e[0].offset == "OPEN" and waiting_keys.get(e[0].order_id) == key
            ]:
                waiting.remove(entry)
                snapshots.append(oms.cancel(entry[0].order_id, reason))

        def cancel_passed_openings(limit: datetime) -> None:
            """A submitted opening leg whose bar has passed while a closing leg of its decision
            had not filled is cancelled now, so nothing later sees it waiting."""
            for entry in [e for e in waiting if e[0].offset == "OPEN" and e[2].timestamp < limit]:
                waiting.remove(entry)
                snapshots.append(
                    oms.cancel(entry[0].order_id, "a closing leg had not filled at its bar")
                )

        # A fill waits until its bar arrives: it is released at that bar's open, before the
        # decision at that bar's close, and never before an earlier decision. Which legs may
        # leave is judged from the bars that have arrived, never from a later one.
        def release_until(stamp: datetime | None) -> Iterator[tuple[str, Order, Bar, Bar | None]]:
            while True:
                ready_open = [
                    entry
                    for entry in carried
                    if (stamp is None or entry[1].timestamp <= stamp) and may_leave(*entry)
                ]
                ready_fill = [
                    entry
                    for entry in waiting
                    if (stamp is None or entry[2].timestamp <= stamp) and may_fill(entry)
                ]
                if not ready_open and not ready_fill:
                    break
                first_open = min(ready_open, key=lambda entry: entry[1].timestamp, default=None)
                first_fill = min(ready_fill, key=lambda entry: entry[2].timestamp, default=None)
                cancel_passed_openings(
                    min(
                        at
                        for at in (
                            first_open[1].timestamp if first_open else None,
                            first_fill[2].timestamp if first_fill else None,
                        )
                        if at is not None
                    )
                )
                if first_open is not None and (
                    first_fill is None or first_open[1].timestamp <= first_fill[2].timestamp
                ):
                    intent, first = first_open
                    carried.remove(first_open)
                    pending.remove(intent)
                    order = intent.order.model_copy(update={"timestamp": first.timestamp})
                    yield "open", order, first, first
                    if order.offset == "OPEN":
                        continue
                    if oms.snapshot(order.order_id).status == "FILLED":
                        closed_at.setdefault(decision_of(intent), []).append(first.timestamp)
                    else:
                        drop_open_legs(decision_of(intent), "a closing leg was not filled")
                else:
                    assert first_fill is not None
                    waiting.remove(first_fill)
                    yield "fill", *first_fill
                    if first_fill[0].offset != "OPEN":
                        key = waiting_keys[first_fill[0].order_id]
                        if oms.snapshot(first_fill[0].order_id).status == "FILLED":
                            closed_at.setdefault(key, []).append(first_fill[2].timestamp)
                        else:
                            drop_open_legs(key, "a closing leg was not filled")
            # The same at the end of the release point: an opening leg gated at a bar the
            # release point has passed does not fill later, because that fill would be stamped
            # before a decision that did not see it.
            for entry in [
                e
                for e in waiting
                if e[0].offset == "OPEN" and (stamp is None or e[2].timestamp <= stamp)
            ]:
                waiting.remove(entry)
                snapshots.append(
                    oms.cancel(entry[0].order_id, "a closing leg had not filled at its bar")
                )

        indexed = enumerate(opportunities)
        for _, grouped in groupby(
            indexed, key=lambda row: next(iter(row[1][3].values())).timestamp
        ):
            batch = list(grouped)
            batch_stamp = next(iter(batch[0][1][3].values())).timestamp
            yield from release_until(batch_stamp)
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
            pending_symbols = {intent.order.symbol for intent in pending}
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
            for intent in pending:
                if intent.order.offset == "OPEN":
                    committed = (
                        intent.reference_price
                        * intent.order.quantity
                        * intent.multiplier
                        * intent.margin_rate
                    )
                    if intent.order.side == "BUY":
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
                # An opportunity that manages a contract with a leg still waiting, the old
                # contract of a deferred roll included, is skipped: planning again would
                # order the same position twice.
                if managed & (pending_symbols | waiting_symbols):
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
                    later = _fill_bars[opportunity_index] if _fill_bars else {}
                    request = next(
                        a for a in allocations if a.opportunity_index == opportunity_index
                    )
                    # Legs leave together: when one of them has no later bar in this session,
                    # the whole target waits for the next session's open.
                    together = all(later.get(leg.symbol) is not None for leg in plan)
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
                        fill_bar = later.get(leg.symbol)
                        if fill_bar is None or not together:
                            pending.append(
                                DeferredIntent(
                                    candidate,
                                    current.close,
                                    multipliers[leg.symbol],
                                    fill_rates[leg.symbol],
                                    trading_date,
                                    opportunity_index,
                                    request.requested_quantity,
                                )
                            )
                        elif leg.offset == "OPEN" and not closes_placed:
                            allocations.append(
                                AllocationRequest(
                                    opportunity_index,
                                    leg.symbol,
                                    request.requested_quantity,
                                    None,
                                    "not submitted: a closing leg was not placed",
                                    trading_date,
                                )
                            )
                        else:
                            yield "submit", candidate, current, fill_bar
                            try:
                                accepted = oms.snapshot(candidate.order_id).status == "ACCEPTED"
                            except KeyError:
                                accepted = False
                            if accepted:
                                waiting.append((candidate, current, fill_bar))
                                waiting_keys[candidate.order_id] = (trading_date, opportunity_index)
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
                    yield "submit", candidate, current, current
                    if len(fills) == previous_count:
                        break
                    attempt += 1
        yield from release_until(None)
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
            for intent in pending:
                allocations.append(
                    AllocationRequest(
                        intent.opportunity_index,
                        intent.order.symbol,
                        intent.requested_quantity,
                        None,
                        "not submitted: no next session in the window",
                        intent.decision_day,
                    )
                )
            pending.clear()

    def admit_opening(order: Order, price: float) -> bool:
        held = positions.get_all_positions()
        long_hold = short_hold = 0.0
        for candidate, decision_bar, _ in waiting:
            if candidate.offset == "OPEN":
                value = (
                    candidate.quantity
                    * decision_bar.close
                    * multipliers[candidate.symbol]
                    * fill_rates[candidate.symbol]
                )
                if candidate.side == "BUY":
                    long_hold += value
                else:
                    short_hold += value
        for intent in pending:
            if intent.order.offset == "OPEN":
                value = (
                    intent.order.quantity
                    * intent.reference_price
                    * intent.multiplier
                    * intent.margin_rate
                )
                if intent.order.side == "BUY":
                    long_hold += value
                else:
                    short_hold += value
        long_margin = fsum(p.margin for p in held if p.direction == "LONG")
        short_margin = fsum(p.margin for p in held if p.direction == "SHORT")
        margin_checker = SimpleMarginChecker(
            margin_basis="cffex_index_larger_side",
            reserved_open_long_margin=long_hold,
            reserved_open_short_margin=short_hold,
        )
        account = PhysicalAccount(
            balance=ledger.balance(),
            frozen_margin=max(long_margin + long_hold, short_margin + short_hold),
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
        if kind == "open":
            oms.submit(order)
            if order.offset == "OPEN" and not admit_opening(order, bar.open):
                continue
            oms.accept(order.order_id)
            apply(order, policy.simulate(order, bar, bar))
            continue
        if kind == "fill":
            apply(order, policy.simulate(order, bar, fill_bar))
            continue
        if should_submit is not None and not should_submit(
            order.model_copy(deep=True),
            bar.model_copy(deep=True),
            tuple(fill.model_copy(deep=True) for fill in fills),
        ):
            continue
        oms.submit(order)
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
        self._pending: list[DeferredIntent] = []

    def pending_symbols(self) -> tuple[str, ...]:
        """Contracts of orders still waiting for a fill from an earlier session."""
        return tuple(dict.fromkeys(intent.order.symbol for intent in self._pending))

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
        pending = list(self._pending)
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
            _pending=pending,
            _fill_policy=self._fill_policy,
        )
        self._pending = pending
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
