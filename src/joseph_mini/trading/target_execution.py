"""Plan one execution phase from the latest filled positions."""

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from joseph_mini.trading.models import Bar, Position, _SpotMinuteBar


class UnsupportedSpotExecutionError(ValueError):
    """A spot observation cannot be sent to the execution stack."""

    @classmethod
    def for_target(cls, symbol: str, quantity: float) -> "UnsupportedSpotExecutionError":
        return cls(f"spot order execution is unsupported for {symbol} (target quantity {quantity})")


def is_spot_observation(bar: Bar | None) -> bool:
    return isinstance(bar, _SpotMinuteBar)


def execution_bars(bars: Iterable[Bar]) -> Iterator[Bar]:
    return (bar for bar in bars if not is_spot_observation(bar))


def validate_spot_opportunity(
    bars: Mapping[str, Bar],
    managed: AbstractSet[str],
    trading_date: date,
    settlement: datetime,
) -> bool:
    """Check that spot observations only anchor decisions on their own UTC day."""
    spot = {key for key, bar in bars.items() if is_spot_observation(bar)}
    if not spot:
        return False
    if (
        spot != bars.keys()
        or not managed <= spot
        or any(
            key != bar.symbol or bar.trading_date != trading_date or bar.timestamp > settlement
            for key, bar in bars.items()
        )
    ):
        raise ValueError("invalid spot minute decision scope or clock")
    return True


@dataclass(frozen=True, slots=True)
class TargetExecutionLeg:
    symbol: str
    side: Literal["BUY", "SELL"]
    offset: Literal["OPEN", "CLOSE"]
    quantity: float


def plan_target_execution(
    *,
    symbol: str,
    target_quantity: float,
    positions: Sequence[Position],
    managed_symbols: AbstractSet[str],
) -> tuple[TargetExecutionLeg, ...]:
    """Return close legs first, or an open leg only when no closes remain.

    Only manage caller-designated symbols, including the target symbol.
    Quantities below 1e-9 do not produce orders.
    Call again with positions updated from actual fills after each terminal order.
    The caller owns order IDs, submission, outstanding-order cancellation and retries.
    Do not call while a prior plan still has live orders.
    """
    held = _book(symbol, target_quantity, positions, managed_symbols)
    return _plan(symbol, target_quantity, held)


def plan_target_legs(
    *,
    symbol: str,
    target_quantity: float,
    positions: Sequence[Position],
    managed_symbols: AbstractSet[str],
) -> tuple[TargetExecutionLeg, ...]:
    """Return every leg of one target in fill order, closes first.

    Each phase is planned on the positions the legs before it leave. A target whose legs
    are all submitted together needs the whole sequence up front; a leg that is rejected or
    unfilled still needs a new plan from actual fills.
    """
    legs: list[TargetExecutionLeg] = []
    held = _book(symbol, target_quantity, positions, managed_symbols)
    while plan := _plan(symbol, target_quantity, held):
        legs.extend(plan)
        for leg in plan:
            if leg.offset == "CLOSE":
                key = (leg.symbol, "LONG" if leg.side == "SELL" else "SHORT")
                held[key] = held.get(key, 0.0) - leg.quantity
            else:
                key = (leg.symbol, "LONG" if leg.side == "BUY" else "SHORT")
                held[key] = held.get(key, 0.0) + leg.quantity
    return tuple(legs)


def _book(
    symbol: str,
    target_quantity: float,
    positions: Sequence[Position],
    managed_symbols: AbstractSet[str],
) -> dict[tuple[str, str], float]:
    """Held quantity by contract and direction inside the managed scope."""
    if not symbol or not math.isfinite(target_quantity):
        raise ValueError("symbol and finite target quantity required")

    if symbol not in managed_symbols:
        raise ValueError("target symbol must be managed")

    held: dict[tuple[str, str], float] = {}
    for position in positions:
        if position.symbol not in managed_symbols:
            continue
        if not math.isfinite(position.quantity) or position.quantity < 0:
            raise ValueError("position quantity must be finite and nonnegative")
        key = (position.symbol, position.direction)
        held[key] = held.get(key, 0.0) + position.quantity
    return held


def _plan(
    symbol: str, target_quantity: float, held: Mapping[tuple[str, str], float]
) -> tuple[TargetExecutionLeg, ...]:
    wanted = "LONG" if target_quantity > 0 else "SHORT" if target_quantity < 0 else None
    retained = held.get((symbol, wanted), 0.0) if wanted else 0.0
    closes: list[TargetExecutionLeg] = []
    for (position_symbol, direction), quantity in held.items():
        if (
            quantity < 1e-9
            or wanted is not None
            and position_symbol == symbol
            and direction == wanted
        ):
            continue
        closes.append(
            TargetExecutionLeg(
                position_symbol, "SELL" if direction == "LONG" else "BUY", "CLOSE", quantity
            )
        )
    excess = retained - abs(target_quantity)
    if excess >= 1e-9:
        closes.append(
            TargetExecutionLeg(symbol, "SELL" if wanted == "LONG" else "BUY", "CLOSE", excess)
        )
    if closes:
        return tuple(closes)
    shortfall = abs(target_quantity) - retained
    if shortfall >= 1e-9:
        return (
            TargetExecutionLeg(symbol, "BUY" if wanted == "LONG" else "SELL", "OPEN", shortfall),
        )
    return ()
