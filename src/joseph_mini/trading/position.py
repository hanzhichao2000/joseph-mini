from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import fsum
from typing import Literal

from joseph_mini.trading.models import Fill, Position, TargetLeg

Direction = Literal["LONG", "SHORT"]


@dataclass(frozen=True, slots=True)
class MarginRates:
    """One contract's margin ratios per position direction."""

    long: float
    short: float

    def __iter__(self) -> Iterator[float]:
        return iter((self.long, self.short))


MarginRate = float | MarginRates


def leg_margin_rate(rate: MarginRate, direction: Direction) -> float:
    """Select the ratio for a position leg; a plain float applies to both directions."""
    if isinstance(rate, MarginRates):
        return rate.long if direction == "LONG" else rate.short
    return rate


def margin_rate_values(rate: MarginRate) -> tuple[float, ...]:
    return tuple(rate) if isinstance(rate, MarginRates) else (rate,)


@dataclass(frozen=True, slots=True)
class FillQuantityTotal:
    """Binary fill sum for inventory checks and report decimals for fee splits."""

    binary: Fraction = Fraction(0)
    decimal: Decimal = Decimal(0)

    def add(self, quantity: float) -> "FillQuantityTotal":
        return FillQuantityTotal(
            self.binary + Fraction(quantity), self.decimal + Decimal(str(quantity))
        )

    def remaining_today(self, start: float, used: float, *, mixed_run: bool) -> float:
        # Sum report decimals before subtracting. Projecting three reports
        # of 0.1 to float first yields 0.30000000000000004 and loses a cent.
        if mixed_run and 0 < used < start:
            return max(float(Decimal(str(start)) - self.decimal), 0.0)
        return start - used


@dataclass(frozen=True, slots=True)
class _CloseRun:
    order_id: str
    offset: str
    today: float
    prior: float
    quantity: FillQuantityTotal


class PositionManager:
    def __init__(self) -> None:
        self._positions: dict[str, dict[Direction, Position]] = {}
        self._open_roundoff: dict[tuple[str, Direction], tuple[str, float]] = {}
        self._close_runs: dict[tuple[str, Direction], _CloseRun] = {}
        self._checked_prices: dict[tuple[str, Direction], Fraction] | None = None
        self.daily_realized_pnl = 0.0
        self.daily_commission = 0.0

    def enable_checked_precision(self) -> None:
        if self._checked_prices is None:
            self._checked_prices = {
                (position.symbol, position.direction): Fraction(str(position.avg_price))
                for position in self.get_all_positions()
            }

    def checked_price(self, position: Position) -> Fraction:
        if self._checked_prices is None:
            raise ValueError("checked position precision is unavailable")
        return self._checked_prices[(position.symbol, position.direction)]

    def set_checked_price(self, position: Position, price: float) -> None:
        if self._checked_prices is not None:
            self._checked_prices[(position.symbol, position.direction)] = Fraction(str(price))

    def update(
        self, fill: Fill, multiplier: float, commission: float = 0.0, margin_rate: MarginRate = 0.12
    ) -> Position:
        if fill.offset == "OPEN":
            if fill.trading_date is None:
                raise ValueError("Opening fill requires authoritative trading_date")
            direction: Direction = "LONG" if fill.side == "BUY" else "SHORT"
            legs = self._positions.get(fill.symbol, {})
            position = legs.get(direction)
            checked_price = None
            if self._checked_prices is not None:
                new_quantity = Fraction(str(fill.fill_quantity))
                new_cost = Fraction(str(fill.fill_price)) * new_quantity
                if position is not None:
                    old_quantity = Fraction(str(position.quantity))
                    new_cost += self.checked_price(position) * old_quantity
                    new_quantity += old_quantity
                checked_price = new_cost / new_quantity
            if position is None:
                position = Position(
                    symbol=fill.symbol,
                    direction=direction,
                    quantity=fill.fill_quantity,
                    td_quantity=fill.fill_quantity,
                    yd_quantity=0.0,
                    avg_price=fill.fill_price,
                    open_trading_date=fill.trading_date,
                    margin=fill.fill_price
                    * fill.fill_quantity
                    * multiplier
                    * leg_margin_rate(margin_rate, direction),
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
                position.margin = (
                    position.avg_price
                    * position.quantity
                    * multiplier
                    * leg_margin_rate(margin_rate, direction)
                )
            self._close_runs.pop((fill.symbol, direction), None)
            if checked_price is not None:
                assert self._checked_prices is not None
                self._checked_prices[(fill.symbol, direction)] = checked_price
                position.avg_price = float(checked_price)
        else:
            close_direction: Direction = "SHORT" if fill.side == "BUY" else "LONG"
            legs = self._positions.get(fill.symbol, {})
            position = legs.get(close_direction)
            if position is None:
                raise ValueError(
                    f"Cannot close position on {fill.symbol}: no {close_direction} leg"
                )
            # Subtract the cumulative executed quantity once from the starting
            # lots. Repeated subtraction can leave a phantom lot on a full close.
            key = fill.symbol, close_direction
            previous_run = self._close_runs.get(key)
            today, prior = position.td_quantity, position.yd_quantity
            quantity = FillQuantityTotal()
            if previous_run and (previous_run.order_id, previous_run.offset) == (
                fill.order_id,
                fill.offset,
            ):
                today, prior = previous_run.today, previous_run.prior
                quantity = previous_run.quantity
            quantity = quantity.add(fill.fill_quantity)
            td_reduce, yd_reduce = self._close_reductions(
                offset=fill.offset,
                quantity=float(quantity.binary),
                td_available=today,
                yd_available=prior,
            )
            self._close_runs[key] = _CloseRun(fill.order_id, fill.offset, today, prior, quantity)
            price_diff = fill.fill_price - position.avg_price
            if position.direction == "SHORT":
                price_diff = -price_diff
            self.daily_realized_pnl += price_diff * multiplier * fill.fill_quantity
            if td_reduce:
                self._open_roundoff.pop((fill.symbol, close_direction), None)
            position.td_quantity = quantity.remaining_today(
                today, td_reduce, mixed_run=prior > 0 and fill.offset == "CLOSE"
            )
            position.yd_quantity = prior - yd_reduce
            position.quantity = position.td_quantity + position.yd_quantity
            position.margin = (
                position.avg_price
                * position.quantity
                * multiplier
                * leg_margin_rate(margin_rate, close_direction)
            )
            if position.quantity == 0.0:
                if self._checked_prices is not None:
                    del self._checked_prices[(fill.symbol, close_direction)]
                del self._close_runs[key]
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
        elif quantity > td_available and quantity == td_available + yd_available:
            # A full mixed close takes both lots. Subtracting today from the
            # rounded total can otherwise leave a fraction of yesterday's lot.
            td_reduce, yd_reduce = td_available, yd_available
        else:
            td_reduce = min(quantity, td_available)
            yd_reduce = min(quantity - td_reduce, yd_available)
        if quantity - (td_reduce + yd_reduce) > 1e-9:
            raise ValueError(
                f"Insufficient position to close: requested {quantity}, "
                f"available today {td_available}, yesterday {yd_available}"
            )
        return td_reduce, yd_reduce

    def continues_today_close(
        self, symbol: str, direction: Direction, order_id: str, quantity: float
    ) -> bool:
        """Preview the same cumulative close used by update, without mutation."""
        run = self._close_runs.get((symbol, direction))
        return bool(
            run
            and run.order_id == order_id
            and run.offset == "CLOSE"
            and float(run.quantity.binary + Fraction(quantity)) <= run.today
        )

    def available(self, symbol: str, direction: Direction) -> tuple[float, float]:
        position = self._positions.get(symbol, {}).get(direction)
        return (position.td_quantity, position.yd_quantity) if position else (0.0, 0.0)

    def rollover(self) -> None:
        self._open_roundoff.clear()
        self._close_runs.clear()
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
