"""Private handoff for a decision whose execution legs are known only at settlement."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite
from typing import TYPE_CHECKING

from joseph_mini.oms.protocols import OrderOwner
from joseph_mini.trading.day_context import MiniDayContext
from joseph_mini.trading.economics import account_collateral_margin
from joseph_mini.trading.models import Bar
from joseph_mini.trading.position import MarginRate, margin_rate_values
from joseph_mini.trading.target_execution import plan_target_execution

if TYPE_CHECKING:
    from joseph_mini.batch_replay import ReplayDay
    from joseph_mini.trading.day_engine import ObservedFill, SettledAccount


@dataclass
class _SettledDecision:
    resolve: Callable[[SettledAccount], ReplayDay]
    marks: tuple[Bar, ...] = ()
    started: bool = field(default=False, init=False)
    plan: ReplayDay | None = field(default=None, init=False)

    def __call__(self, account: SettledAccount) -> None:
        if self.started:
            raise ValueError("settled decision already resolved")
        self.started = True
        self.plan = self.resolve(account)

    def admit(
        self,
        context: MiniDayContext,
        owner: OrderOwner,
        fill_rates: dict[str, MarginRate],
        at: datetime,
        settlement: datetime,
    ) -> set[str]:
        """Validate the entire resolved batch before handing it to the order owner."""
        plan = self.plan
        assert plan is not None and context.admission_symbols is not None
        names = _validate_plan(plan, context.trading_date, at, settlement)
        targets = {symbol for symbol, _, _, _ in plan.opportunities}
        context.admission_symbols = context.admission_symbols.union(targets)
        context.multipliers.update(plan.multiplier)
        context.multipliers.update(plan.economic_updates.get(at, {}))
        fill_rates.update(plan.post_settlement_margin_rates)
        for _, _, _, bars in plan.opportunities:
            context.latest_bars.update(bars)
        for name in sorted(targets):
            context.cost(name, at)
        if context.margin_basis != "gross" and _uses_gross_margin(names):
            # The settled snapshot is final. Only the combined opening book changes basis.
            context.margin_basis = context.accounting._margin_basis = "gross"
            available = getattr(owner, "settled_available_funds", None)
            if not callable(available):
                raise ValueError("missing settled reference account")
            remaining = available(at)
            if not isfinite(remaining) or remaining < 0:
                raise ValueError("post-publication admission deficit under combined margin basis")
        return names


def _uses_gross_margin(symbols: Iterable[str]) -> bool:
    return any(re.fullmatch(r"CFFEX\.(?:IF|IH|IC|IM)[0-9]{4}", name) is None for name in symbols)


def _opening_terms(
    context: MiniDayContext,
    owner: OrderOwner,
    fill_rates: dict[str, MarginRate],
    admission_day: date | None,
    rates: Mapping[str, MarginRate] | None,
    remaining_rate: Callable[[str], MarginRate] | None,
) -> None:
    """Bind next-session terms only for actual targets and outstanding obligations."""
    if admission_day is not None:
        context.admission_day = admission_day
    if rates is not None:
        fill_rates.update(rates)
    if remaining_rate is not None:
        remaining = {p.symbol for p in context.positions.get_all_positions()}
        open_symbols = getattr(owner, "open_symbols", None)
        if not callable(open_symbols):
            raise ValueError("opening admission requires outstanding order symbols")
        remaining.update(open_symbols())
        context.admission_symbols = frozenset(remaining).union(rates or {})
        for symbol in sorted(remaining.difference(rates or {})):
            rate = remaining_rate(symbol)
            if any(not isfinite(v) or not 0 < v <= 1 for v in margin_rate_values(rate)):
                raise ValueError(f"invalid remaining margin rate for {symbol}")
            fill_rates[symbol] = rate


def _validate_plan(plan: ReplayDay, day: date, at: datetime, settlement: datetime) -> set[str]:
    if plan.settlement_timestamp != settlement or len(plan.decision_times) != len(
        plan.opportunities
    ):
        raise ValueError("invalid deferred decision timing")
    if any(stamp != at for stamp in plan.decision_times):
        raise ValueError("deferred opportunities must share the decision time")
    names: set[str] = set()
    scopes: set[str] = set()
    targets: set[str] = set()
    previous: datetime | None = None
    for symbol, quantity, managed, bars in plan.opportunities:
        plan_target_execution(
            symbol=symbol, target_quantity=quantity, positions=[], managed_symbols=managed
        )
        if isinstance(quantity, bool) or not isfinite(quantity) or quantity != int(quantity):
            raise ValueError("deferred target must use whole lots")
        if symbol in targets or scopes.intersection(managed) or not managed <= bars.keys():
            raise ValueError("overlapping or incomplete deferred targets")
        targets.add(symbol)
        scopes.update(managed)
        if not bars or len({bar.timestamp for bar in bars.values()}) != 1:
            raise ValueError("invalid deferred opportunity bars")
        stamp = bars[symbol].timestamp
        if previous is not None and stamp < previous:
            raise ValueError("deferred opportunity bars are out of order")
        previous = stamp
        for key, bar in bars.items():
            if (
                key != bar.symbol
                or bar.execution_point == "open"
                or bar.trading_date != day
                or bar.timestamp > at
                or bar.timestamp > settlement
                or not isfinite(bar.close)
                or bar.close <= 0
                or not isfinite(bar.volume)
                or bar.volume < 0
            ):
                raise ValueError("invalid deferred opportunity bar")
        names.update(managed | set(bars))
    for name in names:
        try:
            multiplier = plan.multiplier[name]
            price = plan.settlement_price[name]
            rates = [plan.margin_rates[name]]
            if name in targets:
                rates.append(plan.post_settlement_margin_rates[name])
            if any(isinstance(v, bool) or not isfinite(v) or v <= 0 for v in (multiplier, price)):
                raise ValueError("invalid deferred economics")
            if any(
                not isfinite(v) or not 0 < v <= 1
                for rate in rates
                for v in margin_rate_values(rate)
            ):
                raise ValueError("invalid deferred margin rate")
        except (KeyError, TypeError) as exc:
            raise ValueError("missing or invalid deferred economics") from exc
    for stamp, updates in plan.economic_updates.items():
        if stamp > at or any(
            isinstance(v, bool) or not isfinite(v) or v <= 0 for v in updates.values()
        ):
            raise ValueError("invalid deferred economic update")
    return names


def _account_snapshot(
    context: MiniDayContext,
    owner: OrderOwner,
    at: datetime,
    settlement: datetime,
    equity: float | None,
    fills: tuple[ObservedFill, ...],
    *,
    check_funds: bool,
) -> SettledAccount:
    from joseph_mini.trading.day_engine import SettledAccount, SettledPosition

    working = getattr(owner, "working_orders", None)
    cancellations = getattr(owner, "pending_cancellations", None)
    margins = getattr(owner, "margin_state", None)
    available = getattr(owner, "settled_available_funds", None)
    if (
        equity is None
        or not callable(working)
        or not callable(cancellations)
        or not callable(margins)
        or not callable(available)
    ):
        raise ValueError("settled feedback requires a settled reference account")
    if check_funds:
        # Reprice working orders under the now-visible opening terms. A pending
        # cancel keeps its last reserve until its terminal report arrives.
        refresh = getattr(owner, "refresh_margins", None)
        if not callable(refresh):
            raise ValueError("opening admission requires a reference margin refresh")
        refresh(at)
    held = context.positions.get_all_positions()
    occupied = account_collateral_margin(held, margin_basis=context.margin_basis)
    _, _, _, long_reserved, short_reserved = margins(marked=False)
    total = max(occupied, context.collateral(long_reserved, short_reserved))
    funds = available(at)
    if check_funds and (not isfinite(funds) or equity < total or funds < 0):
        raise ValueError("settlement would create an account deficit")
    return SettledAccount(
        context.trading_date,
        at,
        settlement,
        tuple(SettledPosition(p.symbol, p.direction, p.quantity, p.margin) for p in held),
        working(),
        cancellations(),
        fills,
        context.margin_basis,
        occupied,
        total - occupied,
        funds,
        equity,
    )
