from __future__ import annotations

import math
from dataclasses import dataclass

from joseph_mini.trading.economics import (
    AccountMarginBasis,
    _cffex_index_margin_sides,
    account_collateral_margin,
    cffex_index_opening_margin,
)
from joseph_mini.trading.models import Order, PhysicalAccount, Position


@dataclass
class MarginCheckResult:
    approved: bool
    required_margin: float
    available_cash: float
    reason: str = ""

    @property
    def shortfall(self) -> float:
        return 0.0 if self.approved else max(0.0, self.required_margin - self.available_cash)


class SimpleMarginChecker:
    def __init__(
        self,
        *,
        margin_basis: AccountMarginBasis = "gross",
        reserved_open_long_margin: float = 0.0,
        reserved_open_short_margin: float = 0.0,
    ) -> None:
        account_collateral_margin((), margin_basis=margin_basis)
        if any(
            not math.isfinite(value) or value < 0.0
            for value in (reserved_open_long_margin, reserved_open_short_margin)
        ):
            raise ValueError("opening margin reservations must be finite and nonnegative")
        if margin_basis == "gross" and (reserved_open_long_margin or reserved_open_short_margin):
            raise ValueError("side reservations require group margin")
        self._margin_basis = margin_basis
        self._reserved_open_long_margin = reserved_open_long_margin
        self._reserved_open_short_margin = reserved_open_short_margin

    def calculate_required_margin(
        self, order: Order, multiplier: float, margin_rate: float
    ) -> float:
        if order.quantity is None:
            raise ValueError("fixed quantity required")
        if order.offset in ("CLOSE", "CLOSE_TODAY", "CLOSE_YESTERDAY"):
            return 0.0
        if order.price is None:
            raise ValueError(
                "Cannot calculate margin for MARKET order without price. "
                f"Provide estimated price for order {order.order_id}."
            )
        return order.price * order.quantity * multiplier * margin_rate

    def check_margin(
        self,
        order: Order,
        account: PhysicalAccount,
        multiplier: float,
        margin_rate: float,
        positions: list[Position] | None = None,
    ) -> MarginCheckResult:
        required_margin = self.calculate_required_margin(order, multiplier, margin_rate)
        available_cash = account.available_cash
        if self._margin_basis == "cffex_index_larger_side" and order.offset not in (
            "CLOSE",
            "CLOSE_TODAY",
            "CLOSE_YESTERDAY",
        ):
            if positions is None:
                raise ValueError("group margin admission requires explicit positions")
            if (
                not math.isfinite(multiplier)
                or multiplier <= 0.0
                or not math.isfinite(margin_rate)
                or not 0.0 < margin_rate <= 1.0
                or not math.isfinite(required_margin)
                or required_margin <= 0.0
            ):
                raise ValueError("group margin admission requires positive finite economics")
            long_margin, short_margin = _cffex_index_margin_sides(positions)
            collateral = max(
                math.fsum((long_margin, self._reserved_open_long_margin)),
                math.fsum((short_margin, self._reserved_open_short_margin)),
            )
            if not math.isclose(account.frozen_margin, collateral, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(
                    "group account collateral does not match explicit positions and reserves"
                )
            required_margin = cffex_index_opening_margin(
                positions,
                symbol=order.symbol,
                direction="LONG" if order.side == "BUY" else "SHORT",
                gross_open_margin=required_margin,
                reserved_open_long_margin=self._reserved_open_long_margin,
                reserved_open_short_margin=self._reserved_open_short_margin,
            )
            if available_cash < 0.0:
                return MarginCheckResult(
                    False, required_margin, available_cash, "group account deficit"
                )
        if required_margin == 0.0 or available_cash >= required_margin:
            return MarginCheckResult(True, required_margin, available_cash)
        shortfall = required_margin - available_cash
        return MarginCheckResult(
            False,
            required_margin,
            available_cash,
            f"Insufficient margin: required {required_margin:.2f}, "
            f"available {available_cash:.2f}, shortfall {shortfall:.2f}",
        )

    def calculate_risk_ratio(
        self, account: PhysicalAccount, positions: list[Position] | None = None
    ) -> float:
        equity = account.balance + sum(pos.unrealized_pnl for pos in positions or [])
        if equity <= 0:
            return float("inf") if account.frozen_margin > 0 else 0.0
        return account.frozen_margin / equity
