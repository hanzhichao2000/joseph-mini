from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from math import floor, fsum, isfinite, nextafter
from typing import Any, Literal, Protocol, runtime_checkable

from joseph_mini.oms.protocols import (
    CheckedSessionPort,
    PlanningPort,
    WeightAdmission,
    WeightTarget,
)
from joseph_mini.trading.day_context import OpeningMargin, opening_margin
from joseph_mini.trading.economics import (
    AccountMarginBasis,
    _cffex_index_margin_sides,
    account_collateral_margin,
    cffex_index_opening_margin,
)
from joseph_mini.trading.models import Order, PhysicalAccount, Position
from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner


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


class CostRecord(Protocol):
    symbol: str
    trading_date: Any
    multiplier: float
    rate: float
    fixed_per_lot: float


@runtime_checkable
class HardRiskEconomics(Protocol):
    integer_lots: bool
    leverage_limit: float | None
    margin_basis: AccountMarginBasis

    def multiplier(self, symbol: str) -> float: ...

    def margin_rate(self, symbol: str, direction: Literal["LONG", "SHORT"]) -> float: ...

    def estimate_price(self, side: str, mark: float) -> float: ...

    def cost(self, symbol: str, at: datetime) -> CostRecord: ...

    def estimate_fee(
        self, config: CostRecord, at: datetime, price: float, quantity: float
    ) -> float: ...

    def purchase_cost(self, symbol: str, mark: float, quantity: float, at: datetime) -> float: ...


@dataclass(frozen=True, slots=True)
class ExecutionReview:
    action: Literal["keep", "cancel"]
    reason: str | None = None
    cash_hold: float | None = None
    required_margin: float | None = None
    available_margin: float | None = None


@runtime_checkable
class HardRiskPolicy(Protocol):
    def admit_targets(
        self,
        targets: tuple[WeightTarget, ...],
        *,
        funded: bool,
        cash: float,
        positions: tuple[Position, ...],
        waiting_symbols: frozenset[str],
        marks: Mapping[str, float],
        lot_size: int | None,
        economics: HardRiskEconomics,
        at: datetime,
        balance: float | None = None,
        headroom: float | None = None,
        long_margin: float | None = None,
        short_margin: float | None = None,
    ) -> tuple[WeightAdmission, ...]: ...

    def admit_opening(
        self,
        order: Order,
        decision_price: float,
        price: float,
        *,
        estimated_price: float,
        estimated_decision_price: float,
        account: PhysicalAccount,
        headroom: float,
        positions: tuple[Position, ...],
        long_hold: float,
        short_hold: float,
        multiplier: float,
        margin_rate: float,
        margin_basis: AccountMarginBasis,
        leverage_limit: float | None,
        fee: float,
        record: OpeningMargin | None = None,
    ) -> tuple[str | None, OpeningMargin]: ...

    def review_execution(
        self,
        order: Order,
        *,
        funded: bool,
        cash: float,
        remaining: float,
        latest_price: float,
        economics: HardRiskEconomics,
        at: datetime,
        opening_reason: str | None = None,
        record: OpeningMargin | None = None,
    ) -> ExecutionReview: ...


class DefaultHardRiskPolicy:
    def admit_targets(
        self,
        targets: tuple[WeightTarget, ...],
        *,
        funded: bool,
        cash: float,
        positions: tuple[Position, ...],
        waiting_symbols: frozenset[str],
        marks: Mapping[str, float],
        lot_size: int | None,
        economics: HardRiskEconomics,
        at: datetime,
        balance: float | None = None,
        headroom: float | None = None,
        long_margin: float | None = None,
        short_margin: float | None = None,
        conditional_buy: str | frozenset[str] | None = None,
    ) -> tuple[WeightAdmission, ...]:
        if funded:
            if isinstance(lot_size, bool) or type(lot_size) is not int or lot_size <= 0:
                raise ValueError(
                    "funded admission requires a declared positive integer trading unit"
                )
            admitted = []
            for target in targets:
                index, symbol = target.opportunity_index, target.symbol
                if waiting_symbols.intersection(target.managed_symbols):
                    admitted.append(WeightAdmission(index, None, "order pending"))
                    continue
                if target.quantity < 0:
                    admitted.append(WeightAdmission(index, None, "short selling is not funded"))
                    continue
                held = fsum(p.quantity for p in positions if p.symbol == symbol)
                requested: float = floor(target.quantity / lot_size) * lot_size
                wanted = max(0, floor((requested - held) / lot_size))
                if symbol == conditional_buy or (
                    isinstance(conditional_buy, frozenset) and symbol in conditional_buy
                ):
                    # Conditional quantity is a ceiling. The opening review must
                    # authorize actual cost against settled, unreserved cash.
                    admitted.append(
                        WeightAdmission(index, float(requested), "conditional on full sale")
                    )
                    continue
                units, affordable = 0, wanted
                debit = 0.0
                while units < affordable:
                    candidate = (units + affordable + 1) // 2
                    cost = economics.purchase_cost(symbol, marks[symbol], candidate * lot_size, at)
                    if cost <= cash:
                        units, debit = candidate, cost
                    else:
                        affordable = candidate - 1
                cash -= debit
                quantity = min(requested, held + units * lot_size)
                if quantity == target.quantity:
                    reason = None
                else:
                    reason = "insufficient cash" if units < wanted else "whole lots"
                admitted.append(WeightAdmission(index, float(quantity), reason))
            return tuple(admitted)

        if balance is None or headroom is None or long_margin is None or short_margin is None:
            raise ValueError("margin admission requires account and reservation snapshots")
        capital = max(0.0, balance - max(long_margin, short_margin))
        if economics.margin_basis == "gross":
            capital = max(0.0, balance - long_margin - short_margin)
        margin = capital
        admitted = []
        for request in targets:
            index, symbol, quantity = request.opportunity_index, request.symbol, request.quantity
            requested = quantity
            if waiting_symbols.intersection(request.managed_symbols):
                admitted.append(WeightAdmission(index, None, "order pending"))
                continue
            direction: Literal["LONG", "SHORT"] = "LONG" if quantity > 0 else "SHORT"
            covered = fsum(
                p.quantity for p in positions if p.symbol == symbol and p.direction == direction
            )
            mark = marks[symbol]
            price = economics.estimate_price("BUY" if quantity > 0 else "SELL", mark)
            multiplier = economics.multiplier(symbol)
            margin_rate = economics.margin_rate(symbol, direction)
            unit_notional = max(price, mark) * multiplier
            unit_margin = unit_notional * margin_rate
            slip = abs(price - mark) * multiplier
            limit = economics.leverage_limit or 0.0
            config = economics.cost(symbol, at)
            unit_fee = economics.estimate_fee(config, at, price, 1) + slip
            if not all(
                isfinite(value) for value in (unit_margin, unit_fee, unit_margin + unit_fee)
            ):
                raise ValueError("allocation requires finite economics")
            same, opposite = (
                (long_margin, short_margin) if quantity > 0 else (short_margin, long_margin)
            )
            offset = 0.0 if economics.margin_basis == "gross" else max(0.0, opposite - same)
            if quantity and unit_margin <= 0:
                raise ValueError("allocation requires positive opening margin")
            reason = "capital, fee or margin allocation"
            if quantity and economics.integer_lots:
                low, high = 0, max(0, floor(abs(quantity) - covered))
                while low < high:
                    lots = (low + high + 1) // 2
                    expense = economics.estimate_fee(config, at, price, lots) + lots * slip
                    debit = max(0.0, lots * unit_margin - offset)
                    if lots * unit_notional + limit * expense > headroom:
                        reason = "gross leverage limit"
                        high = lots - 1
                    elif debit + expense > capital:
                        reason = "capital, fee or margin allocation"
                        high = lots - 1
                    else:
                        low = lots
                accepted = min(floor(abs(quantity)), covered + low)
                if accepted == floor(abs(quantity)) and accepted != abs(quantity):
                    reason = "whole lots"
                if low:
                    expense = economics.estimate_fee(config, at, price, low) + low * slip
                    capital -= max(0.0, low * unit_margin - offset) + expense
                    headroom -= low * unit_notional + limit * expense
                    if quantity > 0:
                        long_margin += low * unit_margin
                    else:
                        short_margin += low * unit_margin
                quantity = float(accepted if quantity > 0 else -accepted)
            elif quantity:
                free = offset / unit_margin
                opening = (
                    capital / unit_fee
                    if unit_fee > 0 and capital < free * unit_fee
                    else (capital + offset) / (unit_margin + unit_fee)
                )
                opening = min(opening, (margin + offset) / unit_margin)
                if opening > 0:
                    opening = min(opening, headroom / (unit_notional + limit * unit_fee))
                    opening_fee = (
                        economics.estimate_fee(config, at, price, opening) + slip * opening
                    )
                    opening = min(opening, max(0.0, (capital + offset - opening_fee) / unit_margin))
                if balance < max(same, opposite):
                    opening = 0.0
                target_quantity = min(abs(quantity), covered + opening)
                for _ in range(8):
                    if target_quantity <= covered:
                        break
                    new = target_quantity - covered
                    debit = max(0.0, new * unit_margin - offset)
                    gross = max(price, mark) * new * multiplier
                    gross_margin = gross * margin_rate
                    fee = economics.estimate_fee(config, at, price, new) + slip * new
                    side_after = fsum((same, gross_margin))
                    collateral_after = max(side_after, opposite)
                    if (
                        debit + new * unit_fee <= capital
                        and debit <= margin
                        and balance - fee >= collateral_after
                        and gross + limit * fee <= headroom
                    ):
                        break
                    target_quantity = nextafter(target_quantity, 0.0)
                else:
                    raise ValueError("allocation cannot safely represent finite economics")
                new = max(0.0, target_quantity - covered)
                fee = economics.estimate_fee(config, at, price, new) + slip * new
                headroom = max(0.0, headroom - new * unit_notional - limit * fee)
                debit = max(0.0, new * unit_margin - offset)
                balance -= fee
                capital = max(0.0, capital - debit - fee)
                margin = max(0.0, margin - debit)
                if quantity > 0:
                    long_margin = fsum((long_margin, new * unit_margin))
                else:
                    short_margin = fsum((short_margin, new * unit_margin))
                quantity = target_quantity if quantity > 0 else -target_quantity
            admitted.append(
                WeightAdmission(index, quantity, None if quantity == requested else reason)
            )
        return tuple(admitted)

    def admit_opening(
        self,
        order: Order,
        decision_price: float,
        price: float,
        *,
        estimated_price: float,
        estimated_decision_price: float,
        account: PhysicalAccount,
        headroom: float,
        positions: tuple[Position, ...],
        long_hold: float,
        short_hold: float,
        multiplier: float,
        margin_rate: float,
        margin_basis: AccountMarginBasis,
        leverage_limit: float | None,
        fee: float,
        record: OpeningMargin | None = None,
    ) -> tuple[str | None, OpeningMargin]:
        mark = price
        price = estimated_price
        risk_price = max(mark, price)
        decision_price = max(decision_price, estimated_decision_price)
        checker = SimpleMarginChecker(
            margin_basis=margin_basis,
            reserved_open_long_margin=long_hold if margin_basis != "gross" else 0,
            reserved_open_short_margin=short_hold if margin_basis != "gross" else 0,
        )
        if record is None:
            record = opening_margin(
                order,
                decision_price,
                risk_price,
                multiplier,
                margin_rate,
                account,
            )
        decision = checker.check_margin(
            order.model_copy(update={"price": risk_price}),
            account,
            multiplier,
            margin_rate,
            list(positions),
        )
        scale = order.quantity * multiplier
        adverse_cost = fee + abs(price - mark) * scale
        if leverage_limit is not None and (
            risk_price * scale + adverse_cost * leverage_limit > headroom
        ):
            return "gross leverage limit", record
        collateral_after = account.frozen_margin + decision.required_margin
        if not isfinite(fee) or not isfinite(collateral_after):
            raise ValueError("opening requires finite economics")
        if (
            not decision.approved
            or record.available_margin < decision.required_margin
            or account.balance - adverse_cost < collateral_after
        ):
            return decision.reason or "Insufficient funds for opening fee", record
        return None, record

    def review_execution(
        self,
        order: Order,
        *,
        funded: bool,
        cash: float,
        remaining: float,
        latest_price: float,
        economics: HardRiskEconomics,
        at: datetime,
        opening_reason: str | None = None,
        record: OpeningMargin | None = None,
    ) -> ExecutionReview:
        if funded:
            cost = economics.purchase_cost(order.symbol, latest_price, remaining, at)
            if cost > cash:
                return ExecutionReview("cancel", "insufficient cash at execution")
            return ExecutionReview("keep", cash_hold=cost)
        if record is None:
            raise ValueError("margin execution review requires its opening record")
        return ExecutionReview(
            "cancel" if opening_reason is not None else "keep",
            opening_reason,
            required_margin=record.required_margin,
            available_margin=record.available_margin,
        )


class ExperimentalMiniReferenceOrderOwner(MiniReferenceOrderOwner):
    def __init__(
        self,
        *,
        session: CheckedSessionPort,
        planner: PlanningPort | None = None,
        policy: Mapping[str, Any] | None = None,
        hard_risk: HardRiskPolicy | None = None,
    ) -> None:
        super().__init__(
            session=session,
            planner=planner,
            policy=policy,
            hard_risk=hard_risk if hard_risk is not None else DefaultHardRiskPolicy(),
        )
