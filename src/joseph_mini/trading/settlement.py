from collections.abc import Mapping
from datetime import datetime
from math import isfinite

from joseph_mini.trading.ledger import EntryType, LedgerStore
from joseph_mini.trading.models import Position
from joseph_mini.trading.position import PositionManager


def settle_day(
    manager: PositionManager,
    ledger: LedgerStore,
    prices: Mapping[str, float],
    multipliers: Mapping[str, float],
    timestamp: datetime,
    *,
    margin_rates: Mapping[str, float] | None = None,
) -> float:
    """Settle PnL; explicitly supplied rates also revalue each gross position margin.

    Without rates, existing position margins are retained. Account-level aggregation
    and any collateral sufficiency checks are the caller's responsibility.
    """
    rows: list[tuple[Position, float, float, float | None]] = []
    total = 0.0
    cash = ledger.balance()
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
        if price <= 0 or multiplier <= 0:
            raise ValueError("settlement price and multiplier must be positive")
        direction = 1 if position.direction == "LONG" else -1
        amount = (price - position.avg_price) * position.quantity * multiplier * direction
        total += amount
        cash += amount
        if not all(isfinite(value) for value in (amount, total, cash)):
            raise ValueError("settlement requires finite economics")
        margin = None
        if margin_rates is not None:
            try:
                rate = margin_rates[position.symbol]
            except KeyError as exc:
                raise ValueError(f"missing margin rate for {position.symbol}") from exc
            if not isfinite(rate) or not 0 < rate <= 1:
                raise ValueError("settlement margin rate must be finite and in (0, 1]")
            margin = price * position.quantity * multiplier * rate
            if not isfinite(margin):
                raise ValueError("settlement requires finite economics")
        rows.append((position, price, amount, margin))
    for position, price, amount, margin in rows:
        if margin is not None:
            position.margin = margin
        position.avg_price = price
        position.unrealized_pnl = 0.0
        if amount != 0:
            ledger.append(EntryType.SETTLEMENT, amount, symbol=position.symbol, timestamp=timestamp)
    manager.rollover()
    return total
