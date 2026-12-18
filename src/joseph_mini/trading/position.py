from collections.abc import Sequence
from math import fsum
from typing import Literal

from joseph_mini.trading.models import Fill, Position, TargetLeg

Direction = Literal["LONG", "SHORT"]


class PositionManager:
    def __init__(self) -> None:
        self._positions: dict[str, dict[Direction, Position]] = {}
        self._open_roundoff: dict[tuple[str, Direction], tuple[str, float]] = {}
        self.daily_realized_pnl = 0.0
        self.daily_commission = 0.0

    def update(
        self, fill: Fill, multiplier: float, commission: float = 0.0, margin_rate: float = 0.12
    ) -> Position:
        if fill.offset == "OPEN":
            if fill.trading_date is None:
                raise ValueError("Opening fill requires authoritative trading_date")
            direction: Direction = "LONG" if fill.side == "BUY" else "SHORT"
            legs = self._positions.get(fill.symbol, {})
            position = legs.get(direction)
            if position is None:
                position = Position(
                    symbol=fill.symbol,
                    direction=direction,
                    quantity=fill.fill_quantity,
                    td_quantity=fill.fill_quantity,
                    yd_quantity=0.0,
                    avg_price=fill.fill_price,
                    open_trading_date=fill.trading_date,
                    margin=fill.fill_price * fill.fill_quantity * multiplier * margin_rate,
                )
                self._positions.setdefault(fill.symbol, {})[direction] = position
            else:
                total_cost = (
                    position.avg_price * position.quantity + fill.fill_price * fill.fill_quantity
                )
                # Carry addition roundoff only between reports of the same
                # opening order. Never replace the whole leg with an order total.
                key = fill.symbol, direction
                previous, error = self._open_roundoff.get(key, ("", 0.0))
                parts = (
                    position.td_quantity,
                    fill.fill_quantity,
                    error if previous == fill.order_id else 0.0,
                )
                position.td_quantity = fsum(parts)
                self._open_roundoff[key] = fill.order_id, fsum((*parts, -position.td_quantity))
                position.quantity = position.yd_quantity + position.td_quantity
                position.avg_price = total_cost / position.quantity
                position.margin = position.avg_price * position.quantity * multiplier * margin_rate
        else:
            close_direction: Direction = "SHORT" if fill.side == "BUY" else "LONG"
            legs = self._positions.get(fill.symbol, {})
            position = legs.get(close_direction)
            if position is None:
                raise ValueError(
                    f"Cannot close position on {fill.symbol}: no {close_direction} leg"
                )
            td_reduce, yd_reduce = self._close_reductions(
                offset=fill.offset,
                quantity=fill.fill_quantity,
                td_available=position.td_quantity,
                yd_available=position.yd_quantity,
            )
            price_diff = fill.fill_price - position.avg_price
            if position.direction == "SHORT":
                price_diff = -price_diff
            self.daily_realized_pnl += price_diff * multiplier * fill.fill_quantity
            if td_reduce:
                self._open_roundoff.pop((fill.symbol, close_direction), None)
            position.td_quantity -= td_reduce
            position.yd_quantity -= yd_reduce
            position.quantity = position.td_quantity + position.yd_quantity
            position.margin = position.avg_price * position.quantity * multiplier * margin_rate
            if position.quantity == 0.0:
                del legs[close_direction]
                if not legs:
                    del self._positions[fill.symbol]
        position.update_pnl(fill.fill_price, multiplier)
        self.daily_commission += commission
        return position

    def validate_fill_batch(self, fills: Sequence[Fill], *, target_leg: TargetLeg | None) -> None:
        available: dict[tuple[str, Direction], tuple[float, float]] = {}
        for fill in fills:
            if fill.offset == "OPEN":
                if fill.trading_date is None:
                    raise ValueError("Opening fill requires authoritative trading_date")
                continue

            close_leg: Direction = "SHORT" if fill.side == "BUY" else "LONG"
            if target_leg is not None and close_leg != target_leg:
                raise ValueError(
                    f"Close target leg {target_leg} does not match fill leg {close_leg}"
                )
            key = (fill.symbol, close_leg)
            if key not in available:
                position = self._positions.get(fill.symbol, {}).get(close_leg)
                if position is None:
                    raise ValueError(f"Cannot close position on {fill.symbol}: no {close_leg} leg")
                available[key] = (position.td_quantity, position.yd_quantity)
            td_available, yd_available = available[key]
            td_reduce, yd_reduce = self._close_reductions(
                offset=fill.offset,
                quantity=fill.fill_quantity,
                td_available=td_available,
                yd_available=yd_available,
            )
            available[key] = (td_available - td_reduce, yd_available - yd_reduce)

    @staticmethod
    def _close_reductions(
        *, offset: str, quantity: float, td_available: float, yd_available: float
    ) -> tuple[float, float]:
        if offset == "CLOSE_TODAY":
            td_reduce, yd_reduce = min(quantity, td_available), 0.0
        elif offset == "CLOSE_YESTERDAY":
            td_reduce, yd_reduce = 0.0, min(quantity, yd_available)
        else:
            td_reduce = min(quantity, td_available)
            yd_reduce = min(quantity - td_reduce, yd_available)
        if quantity - (td_reduce + yd_reduce) > 1e-9:
            raise ValueError(
                f"Insufficient position to close: requested {quantity}, "
                f"available today {td_available}, yesterday {yd_available}"
            )
        return td_reduce, yd_reduce

    def available(self, symbol: str, direction: Direction) -> tuple[float, float]:
        position = self._positions.get(symbol, {}).get(direction)
        return (position.td_quantity, position.yd_quantity) if position else (0.0, 0.0)

    def rollover(self) -> None:
        self._open_roundoff.clear()
        for legs in self._positions.values():
            for position in legs.values():
                position.yd_quantity += position.td_quantity
                position.td_quantity = 0.0

    def get_position(self, symbol: str) -> Position | None:
        legs = self._positions.get(symbol)
        if not legs or len(legs) != 1:
            return None
        return next(iter(legs.values()))

    def get_all_positions(self) -> list[Position]:
        return [
            position
            for legs in self._positions.values()
            for position in legs.values()
            if position.quantity > 0
        ]

    def get_daily_realized_pnl(self) -> float:
        return self.daily_realized_pnl

    def get_daily_commission(self) -> float:
        return self.daily_commission

    def reset_daily_pnl(self) -> None:
        self.daily_realized_pnl = 0.0
        self.daily_commission = 0.0
