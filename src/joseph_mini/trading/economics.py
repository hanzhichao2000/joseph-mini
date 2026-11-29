from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Literal

from joseph_api.cost import CostConfig

from joseph_mini.trading.models import Fill, Position

__all__ = ["CostConfig"]

AccountMarginBasis = Literal["gross", "cffex_index_larger_side"]


class ProductCommissionConfig:
    def __init__(
        self,
        rate: float | None = None,
        fixed_per_lot: float | None = None,
        close_today_penalty: float = 1.0,
        close_rate: float | None = None,
        close_today_rate: float | None = None,
        close_fixed_per_lot: float | None = None,
        close_today_fixed_per_lot: float | None = None,
        registry_derived: bool = False,
    ) -> None:
        if rate is None and fixed_per_lot is None:
            raise ValueError("At least one of rate or fixed_per_lot must be specified")
        self.rate = rate or 0.0
        self.fixed_per_lot = fixed_per_lot or 0.0
        self.close_today_penalty = close_today_penalty
        self.close_rate = close_rate
        self.close_today_rate = close_today_rate
        self.close_fixed_per_lot = close_fixed_per_lot
        self.close_today_fixed_per_lot = close_today_fixed_per_lot
        self.registry_derived = registry_derived


def calculate_commission(fill: Fill, multiplier: float, config: ProductCommissionConfig) -> float:
    transaction_value = fill.fill_price * fill.fill_quantity * multiplier
    rate = config.rate
    if fill.offset in {"CLOSE", "CLOSE_YESTERDAY"} and config.close_rate is not None:
        rate = config.close_rate
    elif fill.offset == "CLOSE_TODAY":
        rate = (
            config.close_today_rate
            if config.close_today_rate is not None
            else config.rate * config.close_today_penalty
        )
    rate_commission = transaction_value * rate
    if fill.offset == "CLOSE_TODAY":
        if config.close_today_fixed_per_lot is not None:
            fixed = config.close_today_fixed_per_lot
        elif config.registry_derived:
            fixed = 0.0
        elif config.close_fixed_per_lot is not None:
            fixed = config.close_fixed_per_lot
        else:
            fixed_commission = (
                fill.fill_quantity * config.fixed_per_lot * config.close_today_penalty
            )
            return rate_commission + fixed_commission
    elif fill.offset in {"CLOSE", "CLOSE_YESTERDAY"} and config.close_fixed_per_lot is not None:
        fixed = config.close_fixed_per_lot
    else:
        fixed = config.fixed_per_lot
    return rate_commission + fill.fill_quantity * fixed


def _cffex_index_product(symbol: str) -> None:
    if re.fullmatch(r"CFFEX\.(?:IF|IH|IC|IM)[0-9]{4}", symbol) is None:
        raise ValueError("symbol is outside the qualified CFFEX index-futures group")


def _cffex_index_margin_sides(positions: Sequence[Position]) -> tuple[float, float]:
    longs: list[float] = []
    shorts: list[float] = []
    for position in positions:
        _cffex_index_product(position.symbol)
        if not math.isfinite(position.margin) or position.margin < 0.0:
            raise ValueError("position margin must be finite and nonnegative")
        if not math.isfinite(position.quantity) or position.quantity < 0.0:
            raise ValueError("position quantity must be finite and nonnegative")
        if position.quantity == 0.0 and position.margin != 0.0:
            raise ValueError("flat position cannot retain margin")
        if position.direction == "LONG":
            longs.append(position.margin)
        elif position.direction == "SHORT":
            shorts.append(position.margin)
        else:
            raise ValueError("position direction must be LONG or SHORT")
    return math.fsum(longs), math.fsum(shorts)


def cffex_index_group_margin(positions: Sequence[Position]) -> float:
    long_margin, short_margin = _cffex_index_margin_sides(positions)
    return max(long_margin, short_margin)


def account_collateral_margin(
    positions: Sequence[Position], *, margin_basis: AccountMarginBasis = "gross"
) -> float:
    if margin_basis == "gross":
        return sum(position.margin for position in positions)
    if margin_basis == "cffex_index_larger_side":
        return cffex_index_group_margin(positions)
    raise ValueError("unsupported account margin basis")


def cffex_index_opening_margin(
    positions: Sequence[Position],
    *,
    symbol: str,
    direction: str,
    gross_open_margin: float,
    reserved_open_long_margin: float = 0.0,
    reserved_open_short_margin: float = 0.0,
) -> float:
    _cffex_index_product(symbol)
    if not math.isfinite(gross_open_margin) or gross_open_margin < 0.0:
        raise ValueError("opening margin must be finite and nonnegative")
    if any(
        not math.isfinite(value) or value < 0.0
        for value in (reserved_open_long_margin, reserved_open_short_margin)
    ):
        raise ValueError("opening margin reservations must be finite and nonnegative")
    long_margin, short_margin = _cffex_index_margin_sides(positions)
    long_margin = math.fsum((long_margin, reserved_open_long_margin))
    short_margin = math.fsum((short_margin, reserved_open_short_margin))
    before = max(long_margin, short_margin)
    if direction == "LONG":
        long_margin = math.fsum((long_margin, gross_open_margin))
    elif direction == "SHORT":
        short_margin = math.fsum((short_margin, gross_open_margin))
    else:
        raise ValueError("opening direction must be LONG or SHORT")
    after = max(long_margin, short_margin)
    if not math.isfinite(after):
        raise ValueError("aggregate opening margin must be finite and nonnegative")
    return after - before
