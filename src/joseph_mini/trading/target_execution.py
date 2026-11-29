"""Plan one execution phase from the latest filled positions."""

import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal

from joseph_mini.trading.models import Position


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
    if not symbol or not math.isfinite(target_quantity):
        raise ValueError("symbol and finite target quantity required")

    if symbol not in managed_symbols:
        raise ValueError("target symbol must be managed")

    wanted = "LONG" if target_quantity > 0 else "SHORT" if target_quantity < 0 else None
    retained = 0.0
    closes: list[TargetExecutionLeg] = []
    for position in positions:
        if position.symbol not in managed_symbols:
            continue
        if not math.isfinite(position.quantity) or position.quantity < 0:
            raise ValueError("position quantity must be finite and nonnegative")
        if position.symbol == symbol and position.direction == wanted:
            retained += position.quantity
        elif position.quantity >= 1e-9:
            closes.append(
                TargetExecutionLeg(
                    position.symbol,
                    "SELL" if position.direction == "LONG" else "BUY",
                    "CLOSE",
                    position.quantity,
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
