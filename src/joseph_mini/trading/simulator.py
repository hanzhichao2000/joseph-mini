"""Deprecated bar fill simulators.

The engine has used a trading gateway since 0.5.0. Importing this compatibility module emits
DeprecationWarning; removal is deferred to a future major release.
"""

from __future__ import annotations

import warnings
from typing import Protocol, runtime_checkable

from joseph_api.enums import Exchange

from joseph_mini.trading.models import Bar, BarData, Fill, Order, require_fixed_quantity

warnings.warn(
    "joseph_mini.trading.simulator is deprecated and will be removed in a future major release; "
    "use a trading gateway for execution instead.",
    DeprecationWarning,
    stacklevel=2,
)


@runtime_checkable
class FillSimulator(Protocol):
    def simulate(
        self, order: Order, current_bar: Bar | BarData, next_bar: Bar | BarData | None = None
    ) -> list[Fill]: ...


class BaseFillSimulator:
    def __init__(self, slippage: float = 0.0, volume_limit_ratio: float | None = None):
        self.slippage = slippage
        self.volume_limit_ratio = volume_limit_ratio

    def _calculate_fill_quantity(self, order_quantity: float, bar: Bar | BarData) -> float:
        if self.volume_limit_ratio is None:
            return order_quantity
        bar_volume = float(bar.volume) if bar.volume else 0.0
        return min(order_quantity, bar_volume * self.volume_limit_ratio)

    def _get_exchange(self, order: Order, bar: Bar | BarData) -> Exchange:
        if hasattr(order, "exchange") and order.exchange:
            return order.exchange
        if hasattr(bar, "exchange") and bar.exchange:
            return bar.exchange
        return Exchange.CFFEX

    def _apply_slippage(self, price: float, side: str) -> float:
        if self.slippage > 0:
            if side == "BUY":
                return price * (1 + self.slippage)
            return price * (1 - self.slippage)
        return price

    def _check_limit_price(self, fill_price: float, side: str, bar: Bar | BarData) -> bool:
        limit_up = getattr(bar, "limit_up", None)
        limit_down = getattr(bar, "limit_down", None)
        if side == "BUY" and limit_up is not None and fill_price >= limit_up:
            return True
        return bool(side == "SELL" and limit_down is not None and fill_price <= limit_down)

    def _fill(self, order: Order, bar: Bar | BarData, price: float, reference: float) -> list[Fill]:
        quantity = self._calculate_fill_quantity(require_fixed_quantity(order.quantity), bar)
        if quantity <= 0:
            return []
        fill_price = self._apply_slippage(price, order.side)
        if self._check_limit_price(fill_price, order.side, bar):
            return []
        return [
            Fill(
                fill_id=f"{order.order_id}_FILL",
                order_id=order.order_id,
                timestamp=bar.timestamp,
                trading_date=bar.trading_date,
                symbol=order.symbol,
                side=order.side,
                offset=order.offset,
                fill_price=fill_price,
                fill_quantity=quantity,
                reference_bar_open=reference,
            )
        ]


class ClosePriceFillSimulator(BaseFillSimulator):
    def simulate(
        self, order: Order, current_bar: Bar | BarData, next_bar: Bar | BarData | None = None
    ) -> list[Fill]:
        price = float(current_bar.close)
        return self._fill(order, current_bar, price, price)


class NextBarOpenFillSimulator(BaseFillSimulator):
    def simulate(
        self, order: Order, current_bar: Bar | BarData, next_bar: Bar | BarData | None = None
    ) -> list[Fill]:
        if next_bar is None:
            return []
        price = float(next_bar.open)
        return self._fill(order, next_bar, price, price)


class VWAPFillSimulator(BaseFillSimulator):
    def __init__(self, slippage: float = 0.0, volume_limit_ratio: float | None = 1.0):
        super().__init__(slippage=slippage, volume_limit_ratio=volume_limit_ratio)

    def simulate(
        self, order: Order, current_bar: Bar | BarData, next_bar: Bar | BarData | None = None
    ) -> list[Fill]:
        if next_bar is None:
            return []
        return self._fill(order, next_bar, self._calculate_vwap(next_bar), float(next_bar.open))

    def _calculate_vwap(self, bar: Bar | BarData) -> float:
        return (float(bar.high) + float(bar.low) + float(bar.close)) / 3
