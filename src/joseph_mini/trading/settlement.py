from collections.abc import Mapping
from datetime import datetime
from fractions import Fraction
from math import isfinite

from joseph_mini.trading.ledger import EntryType, LedgerStore
from joseph_mini.trading.models import Position
from joseph_mini.trading.position import (
    MarginRate,
    PositionManager,
    leg_margin_rate,
    margin_rate_values,
)


def settle_day(
    manager: PositionManager,
    ledger: LedgerStore,
    prices: Mapping[str, float],
    multipliers: Mapping[str, float],
    timestamp: datetime,
    *,
    margin_rates: Mapping[str, MarginRate] | None = None,
) -> float:
    """Settle PnL; explicitly supplied rates also revalue each gross position margin.

    Without rates, existing position margins are retained. Account-level aggregation
    and any collateral sufficiency checks are the caller's responsibility.
    """
    rows: list[tuple[Position, float, float | Fraction, float | None]] = []
    total = 0.0
    cash = ledger.balance()
    checked_precision = getattr(ledger, "checked_precision", False) is True
    if not isfinite(cash):
        raise ValueError("settlement requires finite economics")
    for position in manager.get_all_positions():
        try:
            price = prices[position.symbol]
            multiplier = multipliers[position.symbol]
        except KeyError as exc:
            raise ValueError(f"missing settlement input for {position.symbol}") from exc
        if not all(
            isfinite(value) for value in (price, multiplier, position.avg_price, position.quantity)
        ):
            raise ValueError("settlement requires finite economics")
        if isinstance(price, bool) or price <= 0 or multiplier <= 0:
            raise ValueError("settlement price and multiplier must be positive")
        direction = 1 if position.direction == "LONG" else -1
        amount: float | Fraction
        if checked_precision:
            amount = (
                (Fraction(str(price)) - manager.checked_price(position))
                * Fraction(str(position.quantity))
                * Fraction(str(multiplier))
                * direction
            )
        else:
            amount = (price - position.avg_price) * position.quantity * multiplier * direction
        total += float(amount)
        cash += float(amount)
        if not all(isfinite(value) for value in (amount, total, cash)):
            raise ValueError("settlement requires finite economics")
        margin = None
        if margin_rates is not None:
            try:
                pair = margin_rates[position.symbol]
            except KeyError as exc:
                raise ValueError(f"missing margin rate for {position.symbol}") from exc
            if any(not isfinite(value) or not 0 < value <= 1 for value in margin_rate_values(pair)):
                raise ValueError("settlement margin rate must be finite and in (0, 1]")
            rate = leg_margin_rate(pair, position.direction)
            margin = price * position.quantity * multiplier * rate
            if not isfinite(margin):
                raise ValueError("settlement requires finite economics")
        rows.append((position, price, amount, margin))
    for position, price, amount, margin in rows:
        if margin is not None:
            position.margin = margin
        position.avg_price = price
        if checked_precision:
            manager.set_checked_price(position, price)
        position.unrealized_pnl = 0.0
        if amount != 0:
            ledger.append(EntryType.SETTLEMENT, amount, symbol=position.symbol, timestamp=timestamp)
    manager.rollover()
    return total
