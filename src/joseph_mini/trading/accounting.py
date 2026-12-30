from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from joseph_mini.trading.economics import AccountMarginBasis, account_collateral_margin
from joseph_mini.trading.ledger import EntryType, LedgerStore
from joseph_mini.trading.models import Fill, Position
from joseph_mini.trading.position import MarginRate, PositionManager, margin_rate_values


@dataclass(frozen=True, slots=True)
class FuturesAccountingResult:
    commission: float
    realized_pnl: float
    capital: float
    positions: tuple[Position, ...]
    updated_position: Position
    frozen_margin: float


class FuturesFillAccounting:
    def __init__(
        self,
        *,
        ledger: LedgerStore,
        position_manager: PositionManager,
        funded: bool = False,
        margin_basis: AccountMarginBasis = "gross",
    ) -> None:
        account_collateral_margin(position_manager.get_all_positions(), margin_basis=margin_basis)
        if ledger.checked_precision:
            position_manager.enable_checked_precision()
        self._funded = funded
        self._ledger = ledger
        self._position_manager = position_manager
        self._margin_basis = margin_basis
        self._applied: dict[str, tuple[Fill, FuturesAccountingResult]] = {}

    def apply(
        self,
        fill: Fill,
        *,
        multiplier: float,
        margin_rate: MarginRate,
    ) -> FuturesAccountingResult:
        previous = self._applied.get(fill.fill_id)
        if previous is not None:
            if previous[0] != fill:
                raise ValueError("conflicting fill identity")
            return previous[1]
        if fill.fee is None:
            raise ValueError("fill fee is required")
        commission = fill.fee
        if self._funded:
            buying = fill.side == "BUY"
            if (
                multiplier != 1
                or any(margin_rate_values(margin_rate))
                or not fill.fill_quantity.is_integer()
                or buying != (fill.offset == "OPEN")
            ):
                raise ValueError("invalid funded fill")
            proceeds = (
                (-1 if buying else 1)
                * Decimal(str(fill.fill_quantity))
                * Decimal(str(fill.fill_price))
            )
            if not proceeds.is_finite() or Decimal(
                str(self._ledger.balance())
            ) + proceeds < Decimal(str(commission)):
                raise ValueError("insufficient funds for fill")
        realized_before = self._position_manager.daily_realized_pnl
        exact_realized: Fraction | None = None
        if self._ledger.checked_precision and not self._funded and fill.offset != "OPEN":
            direction = "SHORT" if fill.side == "BUY" else "LONG"
            previous_position = next(
                (
                    p
                    for p in self._position_manager.get_all_positions()
                    if p.symbol == fill.symbol and p.direction == direction
                ),
                None,
            )
            if previous_position is not None:
                diff = Fraction(str(fill.fill_price)) - self._position_manager.checked_price(
                    previous_position
                )
                if direction == "SHORT":
                    diff = -diff
                exact_realized = (
                    diff * Fraction(str(multiplier)) * Fraction(str(fill.fill_quantity))
                )
        position = self._position_manager.update(fill, multiplier, commission, margin_rate)
        realized = self._position_manager.daily_realized_pnl - realized_before
        if exact_realized is not None:
            realized = float(exact_realized)
        positions = tuple(self._position_manager.get_all_positions())
        if self._funded:
            self._ledger.append(
                EntryType.TRADE_VALUE,
                proceeds,
                source_id=fill.fill_id,
                symbol=fill.symbol,
                timestamp=fill.timestamp,
            )
        self._ledger.append(
            EntryType.COMMISSION,
            -Decimal(str(commission)) if self._funded else -commission,
            source_id=fill.fill_id,
            symbol=fill.symbol,
            timestamp=fill.timestamp,
        )
        if (exact_realized if exact_realized is not None else realized) != 0 and not self._funded:
            self._ledger.append(
                EntryType.FILL_PNL,
                exact_realized if exact_realized is not None else realized,
                source_id=fill.fill_id,
                symbol=fill.symbol,
                timestamp=fill.timestamp,
            )
        result = FuturesAccountingResult(
            commission=commission,
            realized_pnl=realized,
            capital=self._ledger.balance(),
            positions=positions,
            updated_position=position,
            frozen_margin=account_collateral_margin(positions, margin_basis=self._margin_basis),
        )
        self._applied[fill.fill_id] = (fill, result)
        return result
