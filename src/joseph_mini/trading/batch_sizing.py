"""Translate nominal targets into sized requests for the settled-day host."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from math import isfinite
from typing import Any

from joseph_mini.oms import WeightTarget
from joseph_mini.trading.ledger import LedgerStore
from joseph_mini.trading.sizing import PositionSizer, SizingTarget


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


# Retain the historic import path used by serialized sizing records.
SizingRecord.__module__ = "joseph_mini.trading.day_engine"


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
