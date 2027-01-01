from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction
from math import fsum, isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from joseph_api.execution import (
    ExecutionReport,
    ExecutionReportKind,
    LogicalOrder,
    OrderBookSnapshot,
    OrderOffset,
    OrderSide,
    PhysicalOrder,
)
from joseph_dal.execution_costs import CostRecord as FrozenCostRecord

from joseph_mini.oms import OrderOwnerError
from joseph_mini.oms.order_identity import OrderIdentityRegistry
from joseph_mini.oms.protocols import (
    AdmissionResult,
    CheckedSessionPort,
    LogicalOrderStatus,
    LogicalOrderSummary,
    OrderOwnerAction,
    OrderPlacement,
    PhysicalRefusal,
    PlanningPort,
    PlanningState,
    RemainderRecord,
    StepResult,
    WeightAdmission,
    WeightTarget,
)
from joseph_mini.trading.day_context import (
    MiniDayContext,
    OpeningMargin,
    OrderAction,
    opening_margin,
)
from joseph_mini.trading.models import (
    Bar,
    Fill,
    Order,
    PhysicalAccount,
    Position,
    require_fixed_quantity,
)
from joseph_mini.trading.oms import OrderManager, OrderSnapshot
from joseph_mini.trading.position import (
    Direction,
    PositionManager,
    leg_margin_rate,
    margin_rate_values,
)

if TYPE_CHECKING:
    from joseph_mini.experimental.hard_risk import HardRiskPolicy

_TERMINAL = frozenset({"FILLED", "CANCELLED", "REJECTED"})


@dataclass(frozen=True)
class _CashBasket:
    sells: frozenset[str]
    buys: frozenset[str]
    sale_ids: tuple[str, ...] = ()
    buy_ids: tuple[str, ...] = ()


class PartialTargetError(ValueError):
    """Keep confirmed reports available after a failed day rolls back."""

    def __init__(self, order: OrderSnapshot, fills: tuple[Fill, ...], reserved_cash: float) -> None:
        super().__init__("partial target order cannot be safely replanned")
        self.order = order
        self.fills = fills
        self.reserved_cash = reserved_cash


@dataclass(frozen=True)
class _Logical:
    order: LogicalOrder
    abandoned: float = 0
    reason: str | None = None


@dataclass(frozen=True)
class _Physical:
    order: PhysicalOrder
    filled: float = 0
    value: float = 0
    terminal: str | None = None
    cancel_reason: str | None = None
    reports: tuple[ExecutionReport, ...] = ()

    @property
    def remaining(self) -> float:
        return (
            require_fixed_quantity(self.order.quantity) - self.filled
            if self.terminal is None
            else 0
        )


def _has_live_estimation(session: Any) -> bool:
    target = getattr(session, "_session", session)
    return callable(getattr(target, "estimate_execution_price", None)) or callable(
        getattr(target, "estimate_opening_fee", None)
    )


def _estimation_symbols(day: MiniDayContext) -> frozenset[str]:
    symbols = getattr(day, "admission_symbols", None)
    return frozenset(day.multipliers) if symbols is None else symbols


class _RawEstimationSnapshot:
    def __init__(self, day: MiniDayContext, at: datetime) -> None:
        self.trading_day = getattr(day, "admission_day", None) or day.trading_date
        self.at = at
        context = getcontext()
        self.precision = context.prec
        self.rounding = context.rounding
        self.traps = MappingProxyType(dict(context.traps))
        self.emin = context.Emin
        self.emax = context.Emax
        self.clamp = context.clamp
        records = {}
        for symbol in _estimation_symbols(day):
            record = day.cost(symbol, at)
            if record is None or record.symbol != symbol or record.trading_date != self.trading_day:
                raise ValueError("missing or mismatched cost input")
            records[symbol] = FrozenCostRecord(
                symbol=record.symbol,
                trading_date=record.trading_date,
                known_at=record.known_at,
                rate=record.rate,
                fixed_per_lot=record.fixed_per_lot,
                multiplier=record.multiplier,
                close_rate=record.close_rate,
                close_today_rate=record.close_today_rate,
                close_fixed_per_lot=record.close_fixed_per_lot,
                close_today_fixed_per_lot=record.close_today_fixed_per_lot,
            )
        self._costs = MappingProxyType(records)

    def estimate_price(self, side: str, mark: float) -> float:
        return mark

    def cost(self, symbol: str, at: datetime) -> Any:
        record = self._costs.get(symbol)
        if record is None or at != self.at or record.trading_date != self.trading_day:
            raise ValueError("requested cost is outside the estimation snapshot scope")
        return record

    def estimate_fee(self, config: Any, at: datetime, price: float, quantity: float) -> float:
        record = self._costs.get(config.symbol)
        if record is None or at != self.at or config != record:
            raise ValueError("requested cost is outside the estimation snapshot scope")
        value = price * quantity * record.multiplier * record.rate + quantity * record.fixed_per_lot
        if not isfinite(value) or value < 0:
            raise ValueError("fee estimate requires finite non-negative economics")
        return float(value)


class _OwnerRiskEconomics:
    def __init__(self, owner: MiniReferenceOrderOwner, day: MiniDayContext, at: datetime) -> None:
        self.integer_lots = day.integer_lots
        self.leverage_limit = day.leverage_limit
        self.margin_basis = day.margin_basis
        self._multipliers = MappingProxyType(dict(day.multipliers))
        self._fill_rates = MappingProxyType(dict(day.fill_rates))
        snapshot = getattr(owner.session, "snapshot_estimates", None)
        if not callable(snapshot):
            if _has_live_estimation(owner.session):
                raise OrderOwnerError("custom live estimates require an estimation snapshot")
            self._snapshot = _RawEstimationSnapshot(day, at)
            return
        detached = snapshot(
            symbols=_estimation_symbols(day),
            trading_day=getattr(day, "admission_day", None) or day.trading_date,
            at=at,
        )
        if detached is None:
            if _has_live_estimation(owner.session):
                raise OrderOwnerError("custom live estimates require an estimation snapshot")
            self._snapshot = _RawEstimationSnapshot(day, at)
        else:
            self._snapshot = detached

    def multiplier(self, symbol: str) -> float:
        return self._multipliers[symbol]

    def margin_rate(self, symbol: str, direction: Direction) -> float:
        return leg_margin_rate(self._fill_rates[symbol], direction)

    def estimate_price(self, side: str, mark: float) -> float:
        return float(self._snapshot.estimate_price(side, mark))

    def cost(self, symbol: str, at: datetime) -> Any:
        return self._snapshot.cost(symbol, at)

    def estimate_fee(self, config: Any, at: datetime, price: float, quantity: float) -> float:
        return float(self._snapshot.estimate_fee(config, at, price, quantity))

    def purchase_cost(self, symbol: str, mark: float, quantity: float, at: datetime) -> float:
        with localcontext() as context:
            snapshot = self._snapshot
            context.prec = snapshot.precision
            context.rounding = snapshot.rounding
            context.Emin = snapshot.emin
            context.Emax = snapshot.emax
            context.clamp = snapshot.clamp
            for signal, enabled in snapshot.traps.items():
                context.traps[signal] = enabled
            price = self.estimate_price("BUY", mark)
            fee = self.estimate_fee(self.cost(symbol, at), at, price, quantity)
            return float(Decimal(str(price)) * Decimal(str(quantity)) + Decimal(str(fee)))


class _ActualPurchaseEconomics(_OwnerRiskEconomics):
    def __init__(
        self,
        owner: MiniReferenceOrderOwner,
        day: MiniDayContext,
        at: datetime,
        price: float,
        quantity: float,
        fee: float,
    ) -> None:
        super().__init__(owner, day, at)
        self._actual_cost = float(Decimal(str(price)) * Decimal(str(quantity)) + Decimal(str(fee)))

    def purchase_cost(self, symbol: str, mark: float, quantity: float, at: datetime) -> float:
        return self._actual_cost


class MiniReferenceOrderOwner:
    owner_id = "mini-reference"
    features = ("bar",)
    admitted_gateways = ("NaiveBarGateway",)

    @staticmethod
    def plan_automatic_offsets(request: dict[str, Any]) -> dict[str, Any]:
        from joseph_mini.oms.automatic_offsets import plan_automatic_offsets

        return plan_automatic_offsets(request)

    def __init__(
        self,
        *,
        session: CheckedSessionPort,
        planner: PlanningPort | None = None,
        policy: Mapping[str, Any] | None = None,
        hard_risk: HardRiskPolicy,
    ) -> None:
        self.session = session
        self.planner = planner
        self.policy = dict(policy or {})
        self._hard_risk = hard_risk
        self._account_id: str | None = None
        self._identities = OrderIdentityRegistry()
        self.positions: dict[str, dict[str, float]] = {
            symbol: dict(position)
            for symbol, position in self.policy.get("initial_positions", {}).items()
        }
        self.marks: dict[str, float] = {}
        self.logical: dict[str, _Logical] = {}
        self.physical: dict[str, _Physical] = {}
        self.reports: dict[str, ExecutionReport] = {}
        self._oms = OrderManager()
        self._held_orders: dict[str, tuple[Order, Bar, tuple[date, int]]] = {}
        self._known_orders: dict[str, Order] = {}
        self._cancel_reasons: dict[str, str] = {}
        self._reserved_margins: dict[str, OpeningMargin] = {}
        self._cash_holds: dict[str, float] = {}
        self._linked_account: str | None = None
        self._resize_cash_buys = False
        self._basket: _CashBasket | None = None
        self._pair: tuple[str, str] | None = None
        self._staged_sell: PhysicalOrder | None = None
        self._linked_ids: tuple[str, str] | None = None
        self._cash_batches: dict[datetime, float] = {}
        self._cash_batch_spent: dict[datetime, float] = {}
        self._cash_order_batches: dict[str, datetime] = {}
        self._sized: dict[str, float] = {}
        self._funded_target_orders: set[str] = set()
        self._conditional_purchase_ids: set[str] = set()
        self._pending_purchase_fills: dict[str, tuple[datetime, Fraction, Fraction, Fraction]] = {}
        self._day: MiniDayContext | None = None
        self._last_positions: PositionManager | None = None
        self._day_counter = 0
        self._day_logical: dict[str, LogicalOrder] = {}
        self._day_logical_physicals: dict[str, list[str]] = {}
        self._day_logical_refusals: dict[str, str] = {}
        self._deadlines: dict[str, datetime] = {}
        self._wakeups: dict[str, datetime] = {}
        self._timer_children: dict[str, PhysicalOrder] = {}

    def bind_account(self, account_id: str) -> None:
        if self._account_id is not None and self._account_id != account_id:
            raise OrderOwnerError("cannot change execution account")
        self._account_id = account_id

    def begin_day(self, context: MiniDayContext) -> None:
        if self._day is not None:
            raise OrderOwnerError("a Mini day is already bound")
        self._day = context
        self._last_positions = context.positions
        self._day_counter = 0

    def _resolve_close_allocation(
        self, symbol: str, side: str, offset: str, trading_day: date
    ) -> str | None:
        day = self._day
        if day is None or day.trading_date != trading_day:
            raise OrderOwnerError("close allocation has no bound trading day")
        candidates = [
            key
            for key, order in self._known_orders.items()
            if (order.symbol, order.side, order.offset) == (symbol, side, offset)
            and self._oms.snapshot(key).status not in _TERMINAL
            and (
                (
                    key in self._held_orders
                    and self._held_orders[key][2][0] < trading_day
                    and any(
                        event_symbol == symbol and stamp > order.timestamp
                        for event_symbol, stamp in day.execution_bars
                    )
                )
                or (key not in self._held_orders and order.timestamp.date() == trading_day)
            )
        ]
        if len(candidates) != 1:
            raise OrderOwnerError("close allocation has ambiguous or missing order identity")
        key = candidates[0]
        if key in self._held_orders:
            return key
        if self._known_orders[key].timestamp.date() == trading_day:
            # Immediate same-day matching is outside the next-close guard.
            return None
        raise OrderOwnerError("close allocation has no held order")

    def _next_close_unconfirmed(
        self, day: MiniDayContext, *, at: datetime | None = None
    ) -> list[str]:
        """Find live orders offered an execution bar without a terminal report."""
        pending: list[str] = []
        for key, (order, _, (decision_day, _)) in self._held_orders.items():
            if self._oms.snapshot(key).status in _TERMINAL:
                continue
            if day.trading_date <= decision_day:
                continue
            if any(
                symbol == order.symbol and stamp > order.timestamp and (at is None or stamp <= at)
                for symbol, stamp in day.execution_bars
            ):
                pending.append(key)
        return pending

    @property
    def requires_purchase_budget(self) -> bool:
        return self._resize_cash_buys or self._basket is not None

    def enable_cash_resize(self) -> None:
        self._resize_cash_buys = True

    def purchase_budget(self, *, order_id: str, at: datetime) -> tuple[Decimal, int] | None:
        day = self._day
        if (
            not (self._resize_cash_buys or (self._basket and order_id in self._basket.buy_ids))
            or day is None
            or not day.funded
            or order_id not in self._funded_target_orders
            or (self._linked_ids and order_id == self._linked_ids[1])
        ):
            return None
        cash = self._purchase_cash(day, order_id, at)
        if not isfinite(cash):
            raise OrderOwnerError("non-finite purchase budget")
        return Decimal(str(max(0.0, cash))), day.lot_size or 1

    def _purchase_cash(self, day: MiniDayContext, order_id: str, at: datetime) -> float:
        order = self._known_orders[order_id]
        if self._basket and order_id in self._basket.buy_ids:
            # Only confirmed sales enter the ledger. All basket buys share a reservation.
            return day.ledger.balance() - fsum(
                value for key, value in self._cash_holds.items() if key not in self._basket.buy_ids
            )
        opening = getattr(day, "next_open", False) or getattr(
            getattr(day, "latest_bars", {}).get(order.symbol), "is_opening_point", False
        )
        independent_batch = opening or getattr(day, "next_close", False)
        batch = self._cash_order_batches.get(order_id)
        # Lower-priority reservations in the same batch may compete only when
        # their own next-close bar is present at this very execution moment.
        # They remain held until a terminal report confirms their release.
        competing: set[str] = set()
        if getattr(day, "next_close", False) and batch is not None:
            seen = False
            for key, key_batch in self._cash_order_batches.items():
                if key == order_id:
                    seen = True
                    continue
                if (
                    not seen
                    or key_batch != batch
                    or key in self._cancel_reasons
                    or key in self._conditional_purchase_ids
                ):
                    continue
                held = self._held_orders.get(key)
                if held is None:
                    continue
                later, _, (decision_day, _) = held
                bar = day.latest_bars.get(later.symbol)
                if (
                    bar is not None
                    and bar.timestamp == at
                    and (later.symbol, at) in day.execution_bars
                    and bar.trading_date > decision_day
                    and later.timestamp < at
                ):
                    competing.add(key)
        cash = day.ledger.balance() - fsum(
            value
            for key, value in self._cash_holds.items()
            if key != order_id and key not in competing
        )
        if self._linked_ids and order_id == self._linked_ids[1]:
            return cash
        if independent_batch and batch is None:
            # A carried independent buy without its original budget cannot consume sale cash.
            cash = 0.0
        elif independent_batch and batch is not None:
            other_batch_holds = fsum(
                amount
                for key, amount in self._cash_holds.items()
                if key != order_id
                and key not in competing
                and self._cash_order_batches.get(key) == batch
            )
            cash = min(
                cash,
                max(
                    0.0,
                    self._cash_batches[batch] - self._cash_batch_spent[batch] - other_batch_holds,
                ),
            )
        return cash

    def review_purchase(
        self, *, order_id: str, at: datetime, price: float, quantity: float, fee: float
    ) -> str | None:
        day = self._day
        if day is None or not day.funded:
            return None
        order = self._known_orders[order_id]
        if getattr(day, "next_close", False):
            close_allocation = getattr(day, "close_allocation", None)
            if close_allocation is not None:
                close_allocation.require_close_confirmed()
            if self._pending_purchase_fills:
                raise OrderOwnerError("earlier next_close purchase fill is unconfirmed")
            unconfirmed = set(self._next_close_unconfirmed(day, at=at))
            for key in self._held_orders:
                if key == order_id:
                    break
                state = self._oms.snapshot(key)
                # A cancelled balance has already released its hold; only a live
                # remainder leaves the earlier purchase's cash commitment open.
                if (
                    key in self._funded_target_orders
                    and state.status not in _TERMINAL
                    and 0 < state.filled_quantity < self._known_orders[key].quantity
                ):
                    raise PartialTargetError(state, tuple(day.fills), self.reserved_cash())
                if self._known_orders[key].side != "BUY":
                    continue
                if key in unconfirmed:
                    raise OrderOwnerError("earlier next_close execution is unconfirmed")
        if (
            self._linked_ids
            and order_id == self._linked_ids[1]
            and self._oms.snapshot(self._linked_ids[0]).status != "FILLED"
        ):
            return "dependency unfilled"
        if self._basket and order_id in self._basket.buy_ids:
            for key in self._basket.sale_ids:
                sale = self._oms.snapshot(key)
                if sale.status != "FILLED" or sale.filled_at != at:
                    return "dependency unfilled"
        cash = self._purchase_cash(day, order_id, at)
        review = self._hard_risk.review_execution(
            order.model_copy(deep=True),
            funded=True,
            cash=cash,
            remaining=quantity,
            latest_price=price,
            economics=_ActualPurchaseEconomics(self, day, at, price, quantity, fee),
            at=at,
        )
        if review.action == "cancel":
            if review.reason is None:
                raise OrderOwnerError("hard-risk cancellation requires a reason")
            self._cancel_reasons[order_id] = review.reason
            if order_id in self._held_orders:
                _, _, (decision_day, index) = self._held_orders[order_id]
                day.actions.append(
                    OrderAction(
                        decision_day,
                        at,
                        order_id,
                        f"{decision_day.isoformat()}#{index}",
                        "cancel",
                        review.reason,
                        0.0,
                        0.0,
                    )
                )
            return review.reason
        if review.action != "keep":
            raise OrderOwnerError("hard-risk execution review returned an invalid action")
        if getattr(day, "next_close", False):
            self._pending_purchase_fills[order_id] = (
                at,
                Fraction(str(price)),
                Fraction(str(quantity)),
                Fraction(str(fee)),
            )
        return None

    def end_day(self) -> None:
        self._day = None

    def held_positions(self) -> list[Position]:
        positions = self._day.positions if self._day is not None else self._last_positions
        return [] if positions is None else positions.get_all_positions()

    def observe_bar(self, bar: Bar) -> None:
        if self._day is None:
            raise OrderOwnerError("no Mini day is bound")
        previous = self._day.latest_bars.get(bar.symbol)
        if previous is None or previous.timestamp <= bar.timestamp:
            self._day.latest_bars[bar.symbol] = bar

    def working_orders(self) -> tuple[OrderSnapshot, ...]:
        """Include a pending cancellation until its terminal report arrives."""
        return tuple(
            state
            for key in sorted(self._held_orders)
            if (state := self._oms.snapshot(key)).status not in _TERMINAL
        )

    def pending_cancellations(self) -> tuple[str, ...]:
        return tuple(sorted(key for key in self._cancel_reasons if key in self._held_orders))

    def settled_available_funds(self, at: datetime) -> float:
        """Use the same pending cost reserve as opening risk, including cancel requests."""
        day = self._day
        if day is None:
            raise OrderOwnerError("no Mini day is bound")
        held, _, _, long_margin, short_margin = self.margin_state()
        equity, _ = self._opening_capacity(day, held, at)
        return equity - day.collateral(long_margin, short_margin)

    def margin_state(
        self, exclude: str | None = None, pending_released: bool = False, *, marked: bool = True
    ) -> tuple[list[Position], float, float, float, float]:
        held = self.held_positions()
        day = self._day
        if day is not None and marked:
            # A short fill below the observed mark must not free collateral.
            # Keep the ledger's actual position untouched until settlement.
            for index, position in enumerate(held):
                symbol = position.symbol
                if symbol in day.latest_bars:
                    gross = (
                        day.latest_bars[symbol].close * position.quantity * day.multipliers[symbol]
                    )
                    required = gross * leg_margin_rate(day.fill_rates[symbol], position.direction)
                    if required > position.margin:
                        held[index] = position.model_copy(update={"margin": required})
        long_hold = short_hold = 0.0
        for candidate, _, _ in self._held_orders.values():
            if (
                candidate.offset == "OPEN"
                and candidate.order_id not in self._cash_holds
                and candidate.order_id != exclude
                and not (pending_released and candidate.order_id in self._cancel_reasons)
            ):
                value = self._reserved_margins[candidate.order_id].reserved_margin
                if candidate.side == "BUY":
                    long_hold += value
                else:
                    short_hold += value
        long_margin = fsum((fsum(p.margin for p in held if p.direction == "LONG"), long_hold))
        short_margin = fsum((fsum(p.margin for p in held if p.direction == "SHORT"), short_hold))
        return held, long_hold, short_hold, long_margin, short_margin

    def estimate_price(self, side: str, mark: float) -> float:
        estimate = getattr(self.session, "estimate_execution_price", None)
        price = mark if estimate is None else float(estimate(side=side, price=mark))
        if not isfinite(price) or price <= 0:
            raise ValueError("invalid gateway price estimate")
        return price

    def _opening_capacity(
        self,
        day: MiniDayContext,
        held: list[Position],
        at: datetime,
        exclude: str | None = None,
        pending_released: bool = False,
    ) -> tuple[float, float]:
        """Cash before collateral and gross headroom, net of unbooked costs."""
        losses = pending = 0.0
        used = 0.0
        for p in held:
            mark = day.latest_bars[p.symbol].close if p.symbol in day.latest_bars else p.avg_price
            scale = day.multipliers[p.symbol] * p.quantity
            used += mark * scale
            pnl = (mark - p.avg_price) * scale * (1 if p.direction == "LONG" else -1)
            losses += max(0.0, -pnl)
        for order, bar, _ in self._held_orders.values():
            if (
                order.offset != "OPEN"
                or order.order_id == exclude
                or (pending_released and order.order_id in self._cancel_reasons)
            ):
                continue
            state = self._oms.snapshot(order.order_id)
            remaining = state.quantity - state.filled_quantity
            scale = remaining * day.multipliers[order.symbol]
            mark = day.latest_bars.get(order.symbol, bar).close
            price = self.estimate_price(order.side, mark)
            used += max(mark, price) * scale
            config = day.cost(order.symbol, at)
            pending += self.estimate_fee(config, at, price, remaining) + abs(price - mark) * scale
        # Realized P&L and fill fees are already booked. Unrealized gains
        # cannot finance new positions, and pending closes release nothing.
        equity = day.ledger.balance() - losses - pending
        if day.leverage_limit is None:
            return equity, float("inf")
        return equity, max(0.0, day.leverage_limit * equity - used)

    def estimate_fee(self, config: Any, at: datetime, price: float, quantity: float) -> float:
        raw = price * quantity * config.multiplier * config.rate + quantity * config.fixed_per_lot
        estimator = getattr(self.session, "estimate_opening_fee", None)
        value = (
            estimator(
                symbol=config.symbol,
                trading_day=config.trading_date,
                at=at,
                price=price,
                quantity=quantity,
            )
            if estimator is not None
            else raw
        )
        if value is None:
            value = raw
        if not isfinite(value) or value < 0:
            raise ValueError("fee estimate requires finite non-negative economics")
        return float(value)

    def admit_opening(
        self,
        order: Order,
        decision_price: float,
        price: float,
        exclude: str | None = None,
        record: OpeningMargin | None = None,
        pending_released: bool = False,
    ) -> tuple[str | None, OpeningMargin]:
        if self._day is None:
            raise OrderOwnerError("no Mini day is bound")
        day = self._day
        held, long_hold, short_hold, long_margin, short_margin = self.margin_state(
            exclude, pending_released=pending_released
        )
        estimated_price = self.estimate_price(order.side, price)
        estimated_decision_price = self.estimate_price(order.side, decision_price)
        equity, headroom = self._opening_capacity(
            day, held, order.timestamp, exclude, pending_released
        )
        account = PhysicalAccount(
            balance=equity,
            frozen_margin=day.collateral(long_margin, short_margin),
            frozen_cash=0.0,
        )
        config = day.cost(order.symbol, order.timestamp)
        fee = self.estimate_fee(config, order.timestamp, estimated_price, order.quantity)
        reason, decision_record = self._hard_risk.admit_opening(
            order.model_copy(deep=True),
            decision_price,
            price,
            estimated_price=estimated_price,
            estimated_decision_price=estimated_decision_price,
            account=account,
            headroom=headroom,
            positions=tuple(position.model_copy(deep=True) for position in held),
            long_hold=long_hold,
            short_hold=short_hold,
            multiplier=day.multipliers[order.symbol],
            margin_rate=leg_margin_rate(
                day.fill_rates[order.symbol], "LONG" if order.side == "BUY" else "SHORT"
            ),
            margin_basis=day.margin_basis,
            leverage_limit=day.leverage_limit,
            fee=fee,
            record=record,
        )
        if not isinstance(decision_record, OpeningMargin):
            raise OrderOwnerError("hard-risk opening returned an invalid margin record")
        if decision_record.order_id != order.order_id:
            raise OrderOwnerError("hard-risk opening margin record has a mismatched order")
        if not all(
            isfinite(value)
            for value in (
                decision_record.required_margin,
                decision_record.reserved_margin,
                decision_record.available_margin,
            )
        ):
            raise OrderOwnerError("hard-risk opening margin record requires finite economics")
        if decision_record.required_margin < 0 or decision_record.reserved_margin < 0:
            raise OrderOwnerError("hard-risk opening margin record requires nonnegative margins")
        return reason, decision_record

    def reserved_cash(self) -> float:
        """Unspent purchase commitments, separate from margin and ledger debits."""
        return fsum(self._cash_holds.values())

    @staticmethod
    def _funded_cost(day: MiniDayContext, symbol: str, at: datetime) -> Any:
        config = day.cost_inputs.cost(symbol, day.trading_date, at)
        if config is None or config.symbol != symbol or config.trading_date != day.trading_date:
            raise ValueError("missing or mismatched funded cost input")
        if day.multipliers[symbol] != 1 or any(margin_rate_values(day.fill_rates[symbol])):
            raise ValueError("funded orders require unit multipliers and zero margin")
        if isinstance(config.multiplier, bool) or config.multiplier != 1:
            raise ValueError(
                f"multiplier conflict for {symbol} on {day.trading_date}: "
                f"contract=1, execution-costs={config.multiplier}"
            )
        return config

    def _purchase_cost(
        self, day: MiniDayContext, symbol: str, mark: float, quantity: float, at: datetime
    ) -> float:
        price = self.estimate_price("BUY", mark)
        config = self._funded_cost(day, symbol, at)
        fee = self.estimate_fee(config, at, price, quantity)
        return float(Decimal(str(price)) * Decimal(str(quantity)) + Decimal(str(fee)))

    @staticmethod
    def _validated_admissions(
        targets: tuple[WeightTarget, ...], admitted: tuple[WeightAdmission, ...]
    ) -> tuple[WeightAdmission, ...]:
        if len(admitted) != len(targets):
            raise OrderOwnerError("hard-risk admission must answer every target")
        for target, decision in zip(targets, admitted, strict=True):
            if not isinstance(decision, WeightAdmission):
                raise OrderOwnerError("hard-risk admission returned an invalid decision")
            quantity = decision.admitted_quantity
            if decision.opportunity_index != target.opportunity_index or (
                quantity is not None and not isfinite(quantity)
            ):
                raise OrderOwnerError("hard-risk admission returned an invalid target or quantity")
            if quantity is not None and (
                (target.quantity >= 0 and not 0 <= quantity <= target.quantity)
                or (target.quantity < 0 and not target.quantity <= quantity <= 0)
            ):
                raise OrderOwnerError("hard-risk admission exceeds the requested target")
        return admitted

    def enable_linked_cash(self, account_id: str) -> None:
        self.bind_account(account_id)
        self._linked_account = account_id

    def prepare_linked_cash(self, requests: list[WeightTarget], held: Mapping[str, float]) -> None:
        if self._linked_account is None:
            return
        sells = [r.symbol for r in requests if r.quantity < held.get(r.symbol, 0)]
        buys = [r.symbol for r in requests if r.quantity > held.get(r.symbol, 0)]
        if not sells or not buys:
            return
        if len(set(sells + buys)) != len(sells) + len(buys) or self.open_symbols():
            raise OrderOwnerError("linked rotation requires distinct available instruments")
        if len(sells) == len(buys) == 1 and not getattr(self._day, "next_close", False):
            self._pair = (sells[0], buys[0])
        else:
            supports = getattr(self.session, "supports_purchase_budget", None)
            if not callable(supports) or supports() is not True:
                raise OrderOwnerError("cash basket requires gateway purchase budget support")
            self._basket = _CashBasket(frozenset(sells), frozenset(buys))

    def check_linked_submission(self) -> None:
        if self._pair is not None:
            raise OrderOwnerError("incomplete linked submission")

    def finish_open(self, at: datetime) -> bool:
        if self._basket:
            ids = self._basket.sale_ids + self._basket.buy_ids
            if ids and self._known_orders[ids[0]].timestamp.date() >= at.date():
                return False
            pending = [key for key in ids if key in self._held_orders]
            for key in pending:
                self.cancel_order(key, reason="cash basket unavailable", at=at)
            self._basket = None
            return bool(pending)
        if (
            self._linked_ids is None
            or self._known_orders[self._linked_ids[0]].timestamp.date() >= at.date()
        ):
            return False
        self.cancel_order(self._linked_ids[0], reason="opening pair unavailable", at=at)
        return True

    def _funded_targets(
        self,
        day: MiniDayContext,
        targets: tuple[WeightTarget, ...],
        marks: Mapping[str, float],
        at: datetime,
    ) -> tuple[WeightAdmission, ...]:
        waiting = self.open_symbols()
        conditions: dict[str, Any] = {"conditional_buy": self._pair[1]} if self._pair else {}
        if self._basket:
            conditions["conditional_buy"] = self._basket.buys
        admitted = self._validated_admissions(
            targets,
            self._hard_risk.admit_targets(
                targets,
                funded=True,
                cash=day.ledger.balance() - self.reserved_cash(),
                **conditions,
                positions=tuple(
                    position.model_copy(deep=True) for position in self.held_positions()
                ),
                waiting_symbols=waiting,
                marks=MappingProxyType(dict(marks)),
                lot_size=day.lot_size,
                economics=_OwnerRiskEconomics(self, day, at),
                at=at,
            ),
        )
        for target in targets:
            if not waiting.intersection(target.managed_symbols) and target.quantity >= 0:
                self._sized[target.symbol] = target.quantity
        return admitted

    def sized_targets(self) -> Mapping[str, float]:
        """The last sized request per symbol; a holding below it still needs sizing."""
        return dict(self._sized)

    def cash_basket_order(self) -> tuple[str, ...]:
        """Match dependent buys in submission order, after all sales in the basket."""
        if not self._basket:
            return ()
        return tuple(self._known_orders[key].symbol for key in self._basket.buy_ids)

    def pending_funded_buy_symbols(self) -> tuple[str, ...]:
        """Return outstanding buy symbols in their original submission order."""
        return tuple(
            order.symbol
            for order, _, _ in self._held_orders.values()
            if order.side == "BUY" and order.offset == "OPEN"
        )

    def _recheck_funded_orders(self, day: MiniDayContext) -> None:
        # A new close can change both price and fees. Cancel before polling the
        # gateway, while the arriving bar is visible but still unmatched.
        cash = day.ledger.balance()
        for order_id, (order, _, (decision_day, index)) in self._held_orders.items():
            bar = day.latest_bars.get(order.symbol)
            if order_id in self._cancel_reasons or bar is None or bar.trading_date <= decision_day:
                cash -= self._cash_holds.get(order_id, 0.0)
                continue
            if bar.share_split:
                reason = "share split invalidated outstanding quantity"
                self.cancel_order(order_id, reason=reason, at=bar.timestamp)
                day.actions.append(
                    OrderAction(
                        decision_day,
                        bar.timestamp,
                        order_id,
                        f"{decision_day.isoformat()}#{index}",
                        "cancel",
                        reason,
                        0.0,
                        0.0,
                    )
                )
                continue
            if order.offset != "OPEN":
                self._funded_cost(day, order.symbol, bar.timestamp)
                continue
            if getattr(day, "purchase_review_enabled", False):
                cash -= self._cash_holds.get(order_id, 0.0)
                continue
            state = self._oms.snapshot(order_id)
            remaining = state.quantity - state.filled_quantity
            review = self._hard_risk.review_execution(
                order.model_copy(deep=True),
                funded=True,
                cash=cash,
                remaining=remaining,
                latest_price=bar.close,
                economics=_OwnerRiskEconomics(self, day, bar.timestamp),
                at=bar.timestamp,
            )
            if review.action == "cancel":
                if review.reason is None:
                    raise OrderOwnerError("hard-risk cancellation requires a reason")
                self.cancel_order(order_id, reason=review.reason, at=bar.timestamp)
                day.actions.append(
                    OrderAction(
                        decision_day,
                        bar.timestamp,
                        order_id,
                        f"{decision_day.isoformat()}#{index}",
                        "cancel",
                        review.reason,
                        review.required_margin or 0.0,
                        review.available_margin or 0.0,
                    )
                )
            elif review.action == "keep":
                if (
                    review.cash_hold is None
                    or not isfinite(review.cash_hold)
                    or review.cash_hold < 0
                ):
                    raise OrderOwnerError("hard-risk retention requires a finite cash reservation")
                self._cash_holds[order_id] = review.cash_hold
                cash -= review.cash_hold
            else:
                raise OrderOwnerError("hard-risk execution review returned an invalid action")

    def admit_weight_targets(
        self, targets: tuple[WeightTarget, ...], *, marks: Mapping[str, float], at: datetime
    ) -> tuple[WeightAdmission, ...]:
        day = self._day
        if day is None:
            raise OrderOwnerError("no Mini day is bound")
        if day.funded:
            return self._funded_targets(day, targets, marks, at)
        waiting_symbols = frozenset(order.symbol for order, _, _ in self._held_orders.values())
        held, _, _, long_margin, short_margin = self.margin_state()
        balance, headroom = self._opening_capacity(day, held, at)
        return self._validated_admissions(
            targets,
            self._hard_risk.admit_targets(
                targets,
                funded=False,
                cash=0.0,
                balance=balance,
                headroom=headroom,
                long_margin=long_margin,
                short_margin=short_margin,
                positions=tuple(position.model_copy(deep=True) for position in held),
                waiting_symbols=waiting_symbols,
                marks=MappingProxyType(dict(marks)),
                lot_size=day.lot_size,
                economics=_OwnerRiskEconomics(self, day, at),
                at=at,
            ),
        )

    def available_to_close(
        self, symbol: str, side: str, offset: str, *, ignore_reservations: bool = False
    ) -> float:
        direction = "SHORT" if side == "BUY" else "LONG"
        field_name = {"CLOSE_TODAY": "td_quantity", "CLOSE_YESTERDAY": "yd_quantity"}.get(
            offset, "quantity"
        )
        held = fsum(
            getattr(position, field_name)
            for position in self.held_positions()
            if position.symbol == symbol and position.direction == direction
        )
        if ignore_reservations:
            return held
        reserved = 0.0
        for order, _, _ in self._held_orders.values():
            if order.symbol != symbol or order.side != side or order.offset == "OPEN":
                continue
            if offset != "CLOSE" and order.offset not in ("CLOSE", offset):
                continue
            state = self._oms.snapshot(order.order_id)
            if state.status not in _TERMINAL:
                reserved += state.quantity - state.filled_quantity
        return max(0.0, held - reserved)

    def refresh_margins(self, at: datetime) -> None:
        if self._day is None:
            raise OrderOwnerError("no Mini day is bound")
        day = self._day
        for order, bar, _ in self._held_orders.values():
            if order.offset == "OPEN" and order.order_id not in self._cancel_reasons:
                price = day.latest_bars.get(order.symbol, bar).close
                held, _, _, long_margin, short_margin = self.margin_state(
                    order.order_id, pending_released=True
                )
                equity, _ = self._opening_capacity(
                    day, held, at, order.order_id, pending_released=True
                )
                account = PhysicalAccount(
                    balance=equity,
                    frozen_margin=day.collateral(long_margin, short_margin),
                    frozen_cash=0.0,
                )
                state = self._oms.snapshot(order.order_id)
                remaining = order.model_copy(
                    update={"quantity": state.quantity - state.filled_quantity}
                )
                self._reserved_margins[order.order_id] = opening_margin(
                    remaining,
                    max(bar.close, self.estimate_price(order.side, bar.close)),
                    max(price, self.estimate_price(order.side, price)),
                    day.multipliers[order.symbol],
                    leg_margin_rate(
                        day.fill_rates[order.symbol], "LONG" if order.side == "BUY" else "SHORT"
                    ),
                    account,
                )

    def recheck(self, stamp: datetime) -> bool:
        if self._day is None:
            raise OrderOwnerError("no Mini day is bound")
        day = self._day
        if day.funded:
            return False
        self.refresh_margins(stamp)
        cancelled = False
        marked = sorted(
            (
                key
                for key, (order, _, _) in self._held_orders.items()
                if order.offset == "OPEN" and key not in self._cancel_reasons
            ),
            key=lambda key: self._held_orders[key][2],
            reverse=True,
        )
        for order_id in marked:
            order, bar, decision = self._held_orders[order_id]
            record = self._reserved_margins[order_id]
            state = self._oms.snapshot(order_id)
            remaining = order.model_copy(
                update={"quantity": state.quantity - state.filled_quantity, "timestamp": stamp}
            )
            reason, record = self.admit_opening(
                remaining,
                bar.close,
                day.latest_bars.get(order.symbol, bar).close,
                exclude=order_id,
                record=record,
                pending_released=True,
            )
            review = self._hard_risk.review_execution(
                remaining,
                funded=False,
                cash=day.ledger.balance(),
                remaining=remaining.quantity,
                latest_price=day.latest_bars.get(order.symbol, bar).close,
                economics=_OwnerRiskEconomics(self, day, stamp),
                at=stamp,
                opening_reason=reason,
                record=record,
            )
            for value in (review.required_margin, review.available_margin):
                if value is not None and not isfinite(value):
                    raise OrderOwnerError("hard-risk review requires finite margin evidence")
            if review.required_margin is not None and review.required_margin < 0:
                raise OrderOwnerError("hard-risk review requires nonnegative required margin")
            if review.action == "cancel":
                if review.reason is None:
                    raise OrderOwnerError("hard-risk cancellation requires a reason")
                reason = review.reason
                self.session.cancel(order_id)
                self._cancel_reasons[order_id] = reason
                self.refresh_margins(stamp)
                cancelled = True
                decision_day, index = decision
                day.actions.append(
                    OrderAction(
                        decision_day,
                        stamp,
                        order_id,
                        f"{decision_day.isoformat()}#{index}",
                        "cancel",
                        reason,
                        (
                            review.required_margin
                            if review.required_margin is not None
                            else record.required_margin
                        ),
                        (
                            review.available_margin
                            if review.available_margin is not None
                            else record.available_margin
                        ),
                    )
                )
            elif review.action != "keep":
                raise OrderOwnerError("hard-risk execution review returned an invalid action")
        return cancelled

    def drain(self) -> bool:
        if self._day is None:
            raise OrderOwnerError("no Mini day is bound")
        day = self._day
        if day.funded and self._held_orders:
            self._recheck_funded_orders(day)
        landed = False
        filled_targets: set[str] = set()
        ended: list[str] = []
        day.partial_close_id = None
        for report in self.session.reports():
            order = self._known_orders.get(report.order_id)
            if self._account_id is not None:
                identity = self._identities.resolve(self._account_id, report)
                if order is None or identity.symbol != order.symbol:
                    raise OrderOwnerError("physical order symbol mismatch")
            if report.kind is ExecutionReportKind.RECEIVED:
                continue
            if order is None:
                raise ValueError(f"report for an unknown order: {report.order_id}")
            if report.kind is ExecutionReportKind.PLACED:
                self._oms.mark_placed(report.order_id, report.venue_clock)
                continue
            if report.kind is ExecutionReportKind.FILL:
                if day.allocated_close_id is not None and day.allocated_close_id != report.order_id:
                    raise ValueError("ambiguous partial close allocation")
                day.allocated_close_id = None
                if report.trading_day != day.trading_date:
                    raise ValueError("fill trading date differs from the replayed day")
                assert report.price is not None and report.quantity is not None
                if day.integer_lots and not float(report.quantity).is_integer():
                    raise ValueError("fractional fill on a whole-lot account")
                fee = getattr(report, "fee", None)
                if fee is None:
                    raise ValueError("fill fee is required")
                fill = Fill(
                    fill_id=report.report_id,
                    order_id=report.order_id,
                    timestamp=report.venue_clock,
                    trading_date=report.trading_day,
                    symbol=order.symbol,
                    side=order.side,
                    offset=order.offset,
                    fill_price=report.price,
                    fill_quantity=report.quantity,
                    fee=fee,
                    reference_bar_open=None,
                )
                if self._oms.has_fill(report.report_id):
                    self._oms.apply_fill(fill)
                    continue
                close_allocation = getattr(day, "close_allocation", None)
                if (
                    close_allocation is not None
                    and order.side == "SELL"
                    and order.offset == "CLOSE"
                    and order.order_id in self._held_orders
                ):
                    close_allocation.confirm_close(fill)
                if (
                    day.funded
                    and getattr(day, "next_close", False)
                    and order.side == "BUY"
                    and order.offset == "OPEN"
                ):
                    expected = self._pending_purchase_fills.get(order.order_id)
                    actual = (
                        report.venue_clock,
                        Fraction(str(report.price)),
                        Fraction(str(report.quantity)),
                        Fraction(str(fee)),
                    )
                    if expected != actual:
                        raise OrderOwnerError(
                            "next_close purchase fill differs from reviewed execution"
                        )
                    del self._pending_purchase_fills[order.order_id]
                day.positions.validate_fill_batch([fill], target_leg=order.target_leg)
                state = self._oms.apply_fill(fill)
                if fill.offset == "OPEN" and fill.order_id in self._reserved_margins:
                    record = self._reserved_margins[fill.order_id]
                    previous_remaining = state.quantity - state.filled_quantity + fill.fill_quantity
                    fraction = (state.quantity - state.filled_quantity) / previous_remaining
                    self._reserved_margins[fill.order_id] = replace(
                        record,
                        reserved_margin=record.reserved_margin * fraction,
                        required_margin=record.required_margin * fraction,
                    )
                day.partial_close_id = (
                    fill.order_id if state.status == "PARTIAL" and fill.offset == "CLOSE" else None
                )
                day.accounting.apply(
                    fill,
                    multiplier=day.multipliers[fill.symbol],
                    margin_rate=day.fill_rates[fill.symbol],
                )
                opening_fill = getattr(day, "next_open", False) or getattr(
                    getattr(day, "latest_bars", {}).get(fill.symbol), "is_opening_point", False
                )
                if (
                    (opening_fill or getattr(day, "next_close", False))
                    and fill.side == "BUY"
                    and fill.offset == "OPEN"
                ):
                    spent = Decimal(str(fill.fill_price)) * Decimal(
                        str(fill.fill_quantity)
                    ) + Decimal(str(fill.fee))
                    batch = self._cash_order_batches.get(fill.order_id)
                    if batch is not None:
                        self._cash_batch_spent[batch] = float(
                            Decimal(str(self._cash_batch_spent[batch])) + spent
                        )
                    if fill.order_id in self._cash_holds:
                        remaining = Decimal(str(self._cash_holds[fill.order_id])) - spent
                        self._cash_holds[fill.order_id] = float(max(Decimal(0), remaining))
                day.fills.append(fill)
                day.reports.append(report)
                landed = True
                if report.order_id in self._funded_target_orders:
                    filled_targets.add(report.order_id)
            elif report.kind in (ExecutionReportKind.CANCEL, ExecutionReportKind.REJECT):
                if day.funded and getattr(day, "next_close", False):
                    close_allocation = getattr(day, "close_allocation", None)
                    if close_allocation is not None:
                        close_allocation.require_close_confirmed()
                    if report.order_id in self._pending_purchase_fills:
                        raise OrderOwnerError("next_close purchase fill is unconfirmed")
                    current = self._oms.snapshot(report.order_id)
                    if (
                        (order.side != "SELL" or order.offset != "CLOSE")
                        and current.placed_at is not None
                        and current.filled_quantity == 0
                    ):
                        raise OrderOwnerError(
                            "next_close terminal after placement lacks fill evidence"
                        )
                # An identical terminal report may be delivered twice and stays
                # idempotent. A cancel confirming after a fill or a reject is a
                # settled race; a reject after a fill or a cancel, or with a new
                # reason, contradicts the recorded outcome. A cancel's reason is
                # the owner's, so only a reject is compared by its text.
                state = self._oms.snapshot(report.order_id)
                rejected = report.kind is ExecutionReportKind.REJECT
                if state.status not in _TERMINAL:
                    if rejected:
                        self._oms.reject(report.order_id, report.reason or "rejected")
                    elif state.status in ("ACCEPTED", "PARTIAL"):
                        if (
                            day.funded
                            and order.side == "BUY"
                            and (self._resize_cash_buys or self._linked_account is not None)
                        ):
                            logging.getLogger(__name__).warning(
                                "cash buy warning account=%s time=%s order=%s symbol=%s "
                                "requested=%s filled=%s reason=%s",
                                self._account_id,
                                report.venue_clock,
                                report.order_id,
                                order.symbol,
                                state.quantity,
                                state.filled_quantity,
                                self._cancel_reasons.get(report.order_id, report.reason),
                            )
                        self._oms.cancel(
                            report.order_id,
                            self._cancel_reasons.get(report.order_id, report.reason),
                        )
                elif rejected and (
                    state.status != "REJECTED" or state.reason != (report.reason or "rejected")
                ):
                    raise OrderOwnerError("conflicting terminal report for a finished order")
            else:
                self._oms.reject(report.order_id, report.reason or "rejected")
            if self._oms.snapshot(report.order_id).status in _TERMINAL:
                if day.partial_close_id == report.order_id:
                    day.partial_close_id = None
                ended.append(report.order_id)
                self._cash_holds.pop(report.order_id, None)
        for order_id in dict.fromkeys(ended):
            batch = self._cash_order_batches.pop(order_id, None)
            if batch is not None and batch not in self._cash_order_batches.values():
                self._cash_batches.pop(batch, None)
                self._cash_batch_spent.pop(batch, None)
            self._held_orders.pop(order_id, None)
            self._reserved_margins.pop(order_id, None)
            self._cancel_reasons.pop(order_id, None)
            if order_id not in day.published:
                day.published.add(order_id)
                day.snapshots.append(self._oms.snapshot(order_id))
        self._funded_target_orders.difference_update(ended)
        self._conditional_purchase_ids.difference_update(ended)
        if self._linked_ids and all(key in ended for key in self._linked_ids):
            filled_targets.difference_update(self._linked_ids)
            self._linked_ids = None
        for order_id in sorted(filled_targets):
            state = self._oms.snapshot(order_id)
            # The gateway cancels an unfilled balance after a partial fill and the
            # terminal report above released its hold; only a live remainder
            # without a terminal report cannot be replanned safely.
            if (
                state.status not in _TERMINAL
                and 0 < state.filled_quantity < self._known_orders[order_id].quantity
            ):
                raise PartialTargetError(state, tuple(day.fills), self.reserved_cash())
        close_allocation = getattr(day, "close_allocation", None)
        if close_allocation is not None:
            close_allocation.require_close_confirmed()
        if day.funded and getattr(day, "next_close", False) and self._pending_purchase_fills:
            raise OrderOwnerError("next_close purchase fill is unconfirmed")
        if day.funded and getattr(day, "next_close", False) and self._next_close_unconfirmed(day):
            raise OrderOwnerError("next_close execution is unconfirmed")
        if (
            day.funded
            and getattr(day, "next_close", False)
            and Fraction(str(day.ledger.balance()))
            < sum((Fraction(str(value)) for value in self._cash_holds.values()), Fraction(0))
        ):
            raise OrderOwnerError("unconfirmed purchase reservations exceed cash after review")
        return landed

    @staticmethod
    def _side(order: PhysicalOrder) -> str:
        return "long" if (order.side == "BUY") == (order.offset == "OPEN") else "short"

    def _positions(
        self, include_closes: bool = True, excluded: set[str] | None = None
    ) -> dict[str, dict[str, float]]:
        positions = {symbol: dict(position) for symbol, position in self.positions.items()}
        for item in self.physical.values():
            order = item.order
            if (excluded and order.order_id in excluded) or not item.remaining:
                continue
            if order.offset != "OPEN" and not include_closes:
                continue
            pos = positions.setdefault(order.symbol, {"long": 0.0, "short": 0.0})
            side = self._side(order)
            pos[side] = pos.get(side, 0.0) + item.remaining * (1 if order.offset == "OPEN" else -1)
        return positions

    def _margin(self, positions: Mapping[str, Mapping[str, float]]) -> float:
        total = 0.0
        for symbol, pos in positions.items():
            per_lot = self.policy.get("margin_per_lot")
            if per_lot is None:
                if "margin_rate" in self.policy:
                    per_lot = (
                        self.policy["margin_rate"]
                        * self.policy.get("multiplier", 1.0)
                        * self.marks.get(symbol, 0.0)
                    )
                else:
                    per_lot = 144000.0
            long = pos.get("long", 0.0) * per_lot
            short = pos.get("short", 0.0) * per_lot
            total += (
                long + short
                if self.policy.get("margin_basis", "larger_side") == "sum_both_sides"
                else max(long, short)
            )
        return total

    def snapshot(self) -> OrderBookSnapshot:
        if self._day is not None or self._last_positions is not None:
            positions = self.held_positions()
            rows: dict[str, dict[str, Any]] = {}
            for position in positions:
                row = rows.setdefault(
                    position.symbol,
                    {
                        "symbol": position.symbol,
                        "current_long": 0.0,
                        "current_short": 0.0,
                        "estimated_long": 0.0,
                        "estimated_short": 0.0,
                    },
                )
                side = position.direction.lower()
                row[f"current_{side}"] += position.quantity
                row[f"estimated_{side}"] += position.quantity
            for order, _, _ in self._held_orders.values():
                state = self._oms.snapshot(order.order_id)
                if state.status in _TERMINAL:
                    continue
                row = rows.setdefault(
                    order.symbol,
                    {
                        "symbol": order.symbol,
                        "current_long": 0.0,
                        "current_short": 0.0,
                        "estimated_long": 0.0,
                        "estimated_short": 0.0,
                    },
                )
                side = "long" if (order.side == "BUY") == (order.offset == "OPEN") else "short"
                row[f"estimated_{side}"] += (state.quantity - state.filled_quantity) * (
                    1 if order.offset == "OPEN" else -1
                )
            long_margin = fsum(p.margin for p in positions if p.direction == "LONG")
            short_margin = fsum(p.margin for p in positions if p.direction == "SHORT")
            _, _, _, max_long, max_short = self.margin_state()
            return OrderBookSnapshot.model_validate(
                {
                    "positions": [rows[symbol] for symbol in sorted(rows)],
                    "margins": [
                        {
                            "account_id": self.policy.get("account_id", "acct-1"),
                            "margin_current": max(long_margin, short_margin),
                            "margin_max": max(max_long, max_short),
                        }
                    ],
                }
            )
        estimated = self._positions()
        standalone_rows = []
        for symbol in sorted(set(self.positions) | set(estimated)):
            current = self.positions.get(symbol, {})
            future = estimated.get(symbol, {})
            standalone_rows.append(
                {
                    "symbol": symbol,
                    "current_long": current.get("long", 0),
                    "current_short": current.get("short", 0),
                    "estimated_long": future.get("long", 0),
                    "estimated_short": future.get("short", 0),
                }
            )
        return OrderBookSnapshot.model_validate(
            {
                "positions": standalone_rows,
                "margins": [
                    {
                        "account_id": self.policy.get("account_id", "acct-1"),
                        "margin_current": self._margin(self.positions),
                        "margin_max": self._margin(self._positions(False)),
                    }
                ],
            }
        )

    def _state(self, lid: str) -> PlanningState:
        logical = self.logical[lid]
        quantity = require_fixed_quantity(logical.order.quantity)
        items = [item for item in self.physical.values() if item.order.logical_order_id == lid]
        filled = sum(item.filled for item in items)
        return PlanningState(
            lid,
            quantity,
            filled,
            quantity - filled - logical.abandoned,
            tuple(item.order for item in items if item.remaining),
            tuple(report for item in items for report in item.reports),
        )

    def _admit(self, orders: tuple[PhysicalOrder, ...]) -> AdmissionResult:
        ids = set(self.physical)
        proposed: dict[str, float] = {}
        reason = None
        for order in orders:
            if order.quantity is None:
                reason = "fixed quantity required"
                break
            if order.deadline is not None:
                reason = "deadline-cancel is unsupported"
                break
            lid = order.logical_order_id
            if lid is not None and lid not in self.logical:
                reason = f"physical {order.order_id}: unknown logical order {lid}"
                break
            if order.order_id in ids:
                reason = f"duplicate physical order {order.order_id}"
                break
            ids.add(order.order_id)
            if lid is not None:
                proposed[lid] = proposed.get(lid, 0) + order.quantity
                inflight = sum(
                    item.remaining
                    for item in self.physical.values()
                    if item.order.logical_order_id == lid
                )
                if (
                    self._state(lid).filled_quantity + inflight + proposed[lid]
                    > require_fixed_quantity(self.logical[lid].order.quantity)
                    - self.logical[lid].abandoned
                    + 1e-9
                ):
                    reason = f"logical order {lid} allowance exceeded"
                    break
        if reason:
            return AdmissionResult(
                refused=tuple(PhysicalRefusal(o.order_id, reason) for o in orders)
            )
        admitted: list[PhysicalOrder] = []
        refused: list[PhysicalRefusal] = []
        for order in orders:
            quantity = require_fixed_quantity(order.quantity)
            side = self._side(order)
            if order.offset != "OPEN":
                held = self.positions.get(order.symbol, {}).get(side, 0.0)
                reserved = sum(
                    item.remaining
                    for item in self.physical.values()
                    if item.order.symbol == order.symbol
                    and item.order.offset != "OPEN"
                    and self._side(item.order) == side
                )
                if quantity > held - reserved:
                    refused.append(
                        PhysicalRefusal(
                            order.order_id,
                            f"available-to-close {held - reserved}, held lots {held}",
                        )
                    )
                    continue
            else:
                before = self._margin(self._positions(False))
                positions = self._positions(False)
                pos = positions.setdefault(order.symbol, {"long": 0.0, "short": 0.0})
                pos[side] = pos.get(side, 0.0) + quantity
                required = (
                    self._margin(positions)
                    - before
                    + self.policy.get("opening_fee_per_lot", 0.0) * quantity
                )
                available = self.policy.get("available_cash", 2000000.0) - before
                if required > available + 1e-9:
                    refused.append(
                        PhysicalRefusal(
                            order.order_id,
                            f"required margin {required}, available margin {available}",
                        )
                    )
                    continue
            if self._account_id is not None:
                self._identities.register(self._account_id, order)
            self.session.submit(order.as_command())
            self.physical[order.order_id] = _Physical(order)
            admitted.append(order)
        return AdmissionResult(tuple(admitted), tuple(refused))

    def _place_day_physical(
        self, order: PhysicalOrder, *, decision: tuple[date, int] | None, forced: bool, mark: float
    ) -> AdmissionResult:
        quantity = require_fixed_quantity(order.quantity)
        day = self._day
        if day is None:
            raise OrderOwnerError("no Mini day is bound")
        bar = day.latest_bars[order.symbol].model_copy(update={"close": mark})
        mini = Order(
            order_id=order.order_id,
            timestamp=order.as_of,
            symbol=order.symbol,
            side=order.side,
            offset=order.offset,
            order_type=order.type,
            quantity=quantity,
            price=order.price,
        )
        reason = None
        record = None
        purchase = None
        linked = self._pair is not None and order.symbol in self._pair
        basket = self._basket
        basket_buy = basket is not None and order.symbol in basket.buys and order.side == "BUY"
        if (day.integer_lots or day.funded) and not float(quantity).is_integer():
            reason = "whole lots required"
        elif day.funded and (order.side, order.offset) not in (("BUY", "OPEN"), ("SELL", "CLOSE")):
            reason = "funded orders must buy to open or sell to close"
        elif day.funded and order.offset == "OPEN":
            purchase = self._purchase_cost(day, order.symbol, mark, quantity, order.as_of)
            if linked or basket_buy:
                purchase = max(0.0, day.ledger.balance() - self.reserved_cash())
            elif purchase > day.ledger.balance() - self.reserved_cash():
                reason = "insufficient cash"
        elif order.offset == "OPEN":
            reason, record = self.admit_opening(mini, bar.close, bar.close)
        else:
            if day.funded:
                self._funded_cost(day, order.symbol, order.as_of)
            available = self.available_to_close(
                order.symbol, order.side, order.offset, ignore_reservations=forced
            )
            if quantity > available + 1e-9:
                reason = f"available-to-close {available}, held lots insufficient"
        if reason is not None:
            if not day.has_target and order.offset != "OPEN":
                raise ValueError(reason)
            self._oms.submit(mini)
            day.published.add(order.order_id)
            day.snapshots.append(self._oms.reject(order.order_id, reason))
            return AdmissionResult(refused=(PhysicalRefusal(order.order_id, reason),))
        self._oms.submit(mini)
        self._oms.accept(order.order_id)
        if self._account_id is not None:
            self._identities.register(self._account_id, order)
        self._known_orders[order.order_id] = mini
        if day.funded and purchase is not None and not linked and not basket_buy:
            batch = order.as_of
            if batch not in self._cash_batches:
                self._cash_batches[batch] = max(0.0, day.ledger.balance() - self.reserved_cash())
                self._cash_batch_spent[batch] = 0.0
            self._cash_order_batches[order.order_id] = batch
            if order.after or order.funding_order_ids:
                self._conditional_purchase_ids.add(order.order_id)
        if day.funded and day.has_target:
            self._funded_target_orders.add(order.order_id)
        if linked:
            if order.side == "SELL":
                self._staged_sell = order
            else:
                sell = self._staged_sell
                if not sell or purchase is None or sell.as_of != order.as_of:
                    raise OrderOwnerError("missing matching sale")
                self._linked_ids = (sell.order_id, order.order_id)
                submit_pair = getattr(self.session, "submit_linked_open", None)
                if not callable(submit_pair):
                    raise OrderOwnerError("missing linked session")
                submit_pair(
                    sell.as_command(),
                    order.as_command(),
                    account_id=self._linked_account,
                    available_cash=Decimal(str(purchase)),
                    lot_size=day.lot_size,
                )
                self._pair = None
                self._staged_sell = None
        else:
            command = order.as_command()
            if basket and order.side == "SELL" and order.symbol in basket.sells:
                self._basket = replace(basket, sale_ids=(*basket.sale_ids, order.order_id))
            elif basket and basket_buy:
                if len(basket.sale_ids) != len(basket.sells) or any(
                    self._known_orders[key].timestamp != order.as_of for key in basket.sale_ids
                ):
                    raise OrderOwnerError("incomplete cash basket sales")
                command = command.model_copy(update={"after": (*command.after, *basket.sale_ids)})
                self._basket = replace(basket, buy_ids=(*basket.buy_ids, order.order_id))
            self.session.submit(command)
        if self.drain() and self.recheck(order.as_of):
            self.drain()
        state = self._oms.snapshot(order.order_id)
        if forced and state.status != "FILLED":
            raise ValueError(f"forced close returned no fill for {order.symbol}")
        if state.status == "REJECTED":
            return AdmissionResult(
                refused=(PhysicalRefusal(order.order_id, state.reason or "rejected"),)
            )
        if state.status in ("ACCEPTED", "PARTIAL"):
            if decision is None:
                decision = (day.trading_date, self._day_counter)
                self._day_counter += 1
            self._held_orders[order.order_id] = (mini, bar, decision)
            if purchase is not None:
                self._cash_holds[order.order_id] = purchase
            if record is not None:
                self._reserved_margins[order.order_id] = record
                self.refresh_margins(order.as_of)
        # On a funded day a cancelled balance has released its cash hold, so the
        # partial fill is booked and the next plan sizes from actual holdings.
        released_partial = day.funded and state.status in ("CANCELLED", "REJECTED")
        if (
            day.has_target
            and 0 < state.filled_quantity < quantity
            and state.status != "FILLED"
            and not released_partial
        ):
            raise ValueError("partial target order cannot be safely replanned")
        return AdmissionResult(admitted=(order,))

    def describe_order(self, order_id: str) -> tuple[str, OrderSide, OrderOffset] | None:
        order = self._known_orders.get(order_id)
        if order is not None:
            return order.symbol, order.side, order.offset
        item = self.physical.get(order_id)
        if item is None:
            return None
        return item.order.symbol, item.order.side, item.order.offset

    def _timer_feature(self, feature: str) -> bool:
        return self._day is not None and self._day.owner_timers and feature in self.features

    def _timer_refusal(
        self, orders: tuple[PhysicalOrder, ...], wakeup: datetime | None, at: datetime
    ) -> str | None:
        if any(child.deadline is not None for child in orders):
            if not self._timer_feature("deadline-cancel"):
                return "deadline-cancel is unsupported"
            if any(child.deadline is not None and child.deadline <= at for child in orders):
                return "deadline must be later than the admission time"
        if wakeup is not None and wakeup <= at:
            return "next_wakeup must be later than the current time"
        if (
            self._day is not None
            and self._day.owner_timers
            and self.planner is not None
            and "gap-fill" in self.planner.features
        ):
            return "gap-fill is unsupported on the timer path"
        return None

    def _keep_timers(
        self, logical_order_id: str, admitted: list[PhysicalOrder], wakeup: datetime | None
    ) -> None:
        for child in admitted:
            self._timer_children[child.order_id] = child
            if child.deadline is not None:
                self._deadlines[child.order_id] = child.deadline
        if wakeup is not None:
            self._wakeups[logical_order_id] = wakeup

    def _working(self, order_id: str) -> bool:
        return order_id not in self._cancel_reasons and self._oms.snapshot(order_id).status in (
            "ACCEPTED",
            "PARTIAL",
        )

    def pending_wakeups(self) -> tuple[datetime, ...]:
        """The times a timer-path host steps this owner at: the deadlines of working child
        orders and the pending planner wake-ups. Derived from checkpointed state, so a
        restored owner re-queues them."""
        times = {deadline for key, deadline in self._deadlines.items() if self._working(key)}
        times.update(map(self._wake_time, self._wakeups.values()))
        return tuple(sorted(times))

    def _wake_time(self, wakeup: datetime) -> datetime:
        floor = self._day.wake_from if self._day is not None else None
        return wakeup if floor is None else max(wakeup, floor)

    def _day_decision(self, order: LogicalOrder) -> tuple[date, int]:
        day_text, index_text = order.decision_id.rsplit("#", 1)
        return date.fromisoformat(day_text), int(index_text)

    def _step_timers(self, day: MiniDayContext, at: datetime, window_end: bool) -> None:
        """Cancel working children whose deadline has come, then replan due wake-ups."""
        cancelled = False
        for order_id, deadline in sorted(self._deadlines.items(), key=lambda item: item[::-1]):
            if deadline > at:
                continue
            del self._deadlines[order_id]
            if not self._working(order_id):
                continue
            self.session.cancel(order_id)
            self._cancel_reasons[order_id] = "deadline"
            cancelled = True
            decision_day, index = self._held_orders[order_id][2]
            record = self._reserved_margins.get(order_id)
            day.actions.append(
                OrderAction(
                    decision_day,
                    at,
                    order_id,
                    f"{decision_day.isoformat()}#{index}",
                    "cancel",
                    "deadline",
                    record.required_margin if record is not None else 0.0,
                    record.available_margin if record is not None else 0.0,
                )
            )
        if cancelled:
            self.refresh_margins(at)
            self.drain()
        if window_end:
            self._wakeups.clear()
            return
        for logical_order_id, wakeup in sorted(self._wakeups.items(), key=lambda item: item[::-1]):
            if self._wake_time(wakeup) <= at:
                del self._wakeups[logical_order_id]
                self._wake(day, logical_order_id, at)

    def _wake(self, day: MiniDayContext, logical_order_id: str, at: datetime) -> None:
        order = self._day_logical[logical_order_id]
        quantity = require_fixed_quantity(order.quantity)
        ids = self._day_logical_physicals[logical_order_id]
        states = {key: self._oms.snapshot(key) for key in ids}
        filled = sum(state.filled_quantity for state in states.values())
        working = [key for key in ids if self._working(key)]
        in_flight = sum(states[key].quantity - states[key].filled_quantity for key in working)
        state = PlanningState(
            logical_order_id,
            quantity,
            filled,
            quantity - filled - in_flight,
            tuple(self._timer_children[key] for key in working if key in self._timer_children),
            tuple(report for report in day.reports if report.order_id in states),
        )
        assert self.planner is not None
        plan = self.planner.plan(order, trigger="wakeup", at=at, state=state, remainder=None)
        children = plan.orders
        child_ids = [child.order_id for child in children]
        reason = None
        if (timer_reason := self._timer_refusal(children, plan.next_wakeup, at)) is not None:
            reason = timer_reason
        elif any(child.logical_order_id != logical_order_id for child in children):
            reason = "physical order has incorrect logical order id"
        elif len(child_ids) != len(set(child_ids)) or any(
            key in self._known_orders for key in child_ids
        ):
            reason = "duplicate physical order id"
        elif any(child.quantity is None for child in children):
            reason = "fixed quantity required"
        elif (
            sum(require_fixed_quantity(child.quantity) for child in children)
            > state.remaining_quantity + 1e-9
        ):
            reason = "physical quantity exceeds logical quantity"
        elif missing := sorted({c.symbol for c in children} - day.latest_bars.keys()):
            reason = f"no visible mark for {missing[0]}"
        decision = self._day_decision(order)
        admitted: list[PhysicalOrder] = []
        if reason is None:
            for child in children:
                result = self._place_day_physical(
                    child,
                    decision=decision,
                    forced=False,
                    mark=day.latest_bars[child.symbol].close,
                )
                ids.append(child.order_id)
                admitted.extend(result.admitted)
                if result.refused and reason is None:
                    reason = result.refused[0].reason
        if reason is None:
            self._keep_timers(logical_order_id, admitted, plan.next_wakeup)
        else:
            self._day_logical_refusals[logical_order_id] = reason
            for child in admitted:
                self._timer_children[child.order_id] = child
                if child.deadline is not None:
                    self._deadlines[child.order_id] = child.deadline
        day.actions.append(
            OrderAction(
                decision[0],
                at,
                logical_order_id,
                order.decision_id,
                "wakeup",
                "next_wakeup" if reason is None else f"next_wakeup: {reason}",
                0.0,
                0.0,
            )
        )

    def submit_logical(
        self, order: LogicalOrder, *, marks: Mapping[str, float], at: datetime
    ) -> AdmissionResult:
        quantity = require_fixed_quantity(order.quantity)
        if self._day is not None:
            if order.order_id in self._day_logical:
                raise OrderOwnerError(f"duplicate logical order {order.order_id}")
            self._day_logical[order.order_id] = order
            self._day_logical_physicals[order.order_id] = []
            self.marks.update(marks)
            if self.planner is not None:
                state = PlanningState(order.order_id, quantity, 0, quantity, (), ())
                plan = self.planner.plan(
                    order, trigger="decision", at=at, state=state, remainder=None
                )
                if plan.next_wakeup is not None and not self._timer_feature("stepping"):
                    raise OrderOwnerError("stepping is unsupported")
                orders = plan.orders
                wakeup = plan.next_wakeup
            else:
                orders = (
                    PhysicalOrder.model_validate(
                        {
                            **order.model_dump(exclude={"decision_id", "leg"}),
                            "logical_order_id": order.order_id,
                        }
                    ),
                )
                wakeup = None
            ids = [child.order_id for child in orders]
            reason = None
            if (timer_reason := self._timer_refusal(orders, wakeup, at)) is not None:
                reason = timer_reason
            elif any(child.logical_order_id != order.order_id for child in orders):
                reason = "physical order has incorrect logical order id"
            elif len(ids) != len(set(ids)) or any(oid in self._known_orders for oid in ids):
                reason = "duplicate physical order id"
            elif any(child.quantity is None for child in orders):
                reason = "fixed quantity required"
            elif sum(require_fixed_quantity(child.quantity) for child in orders) > quantity + 1e-9:
                reason = "physical quantity exceeds logical quantity"
            elif len(orders) != 1:
                reason = "mini-day owner requires one physical order"
            elif (
                self.planner is not None
                and "single-physical" in self.planner.features
                and any(
                    getattr(orders[0], field) != getattr(order, field)
                    for field in (
                        "order_id",
                        "symbol",
                        "side",
                        "offset",
                        "type",
                        "quantity",
                        "price",
                        "as_of",
                        "after",
                    )
                )
            ):
                reason = "single physical order differs from logical order"
            if reason is not None:
                self._day_logical_refusals[order.order_id] = reason
                return AdmissionResult(
                    refused=tuple(PhysicalRefusal(c.order_id, reason) for c in orders)
                )
            try:
                day_text, index_text = order.decision_id.rsplit("#", 1)
                decision = (date.fromisoformat(day_text), int(index_text))
            except ValueError:
                decision = (self._day.trading_date, self._day_counter)
            self._day_counter = max(self._day_counter + 1, decision[1] + 1)
            admitted: list[PhysicalOrder] = []
            refused: list[PhysicalRefusal] = []
            for child in orders:
                result = self._place_day_physical(
                    child, decision=decision, forced=False, mark=marks[child.symbol]
                )
                self._day_logical_physicals[order.order_id].append(child.order_id)
                admitted.extend(result.admitted)
                refused.extend(result.refused)
            if refused:
                self._day_logical_refusals[order.order_id] = refused[0].reason
            elif self._day.owner_timers:
                self._keep_timers(order.order_id, admitted, wakeup)
            return AdmissionResult(tuple(admitted), tuple(refused))
        if order.order_id in self.logical:
            raise OrderOwnerError(f"duplicate logical order {order.order_id}")
        self.marks.update(marks)
        self.logical[order.order_id] = _Logical(order)
        if self.planner is None:
            return AdmissionResult()
        plan = self.planner.plan(
            order, trigger="decision", at=at, state=self._state(order.order_id), remainder=None
        )
        if plan.next_wakeup is not None:
            raise OrderOwnerError("stepping is unsupported")
        result = self._admit(plan.orders)
        if result.refused:
            self.logical[order.order_id] = replace(
                self.logical[order.order_id], reason=result.refused[0].reason
            )
        return result

    def submit_physical(
        self, order: PhysicalOrder, *, marks: Mapping[str, float], at: datetime
    ) -> AdmissionResult:
        require_fixed_quantity(order.quantity)
        if order.deadline is not None:
            return AdmissionResult(
                refused=(PhysicalRefusal(order.order_id, "deadline-cancel is unsupported"),)
            )
        self.marks.update(marks)
        if self._day is not None:
            return self._place_day_physical(
                order,
                decision=None,
                forced=self._day.finalizing,
                mark=marks[order.symbol],
            )
        return self._admit((order,))

    def cancel_order(self, order_id: str, *, reason: str, at: datetime) -> None:
        if order_id in self._known_orders:
            if (
                self._oms.snapshot(order_id).status in ("ACCEPTED", "PARTIAL")
                and order_id not in self._cancel_reasons
            ):
                self.session.cancel(order_id)
                self._cancel_reasons[order_id] = reason
            return
        item = self.physical[order_id]
        if item.terminal is None and item.cancel_reason is None:
            self.session.cancel(order_id)
            self.physical[order_id] = replace(item, cancel_reason=reason)

    def step(
        self, *, at: datetime, marks: Mapping[str, float], window_end: bool = False
    ) -> StepResult:
        if self._day is not None:
            self.marks.update(marks)
            day = self._day
            landed = self.drain()
            if (landed or window_end) and self.recheck(at):
                self.drain()
            if day.owner_timers:
                self._step_timers(day, at, window_end)
            day_actions = tuple(
                OrderOwnerAction(
                    action.trading_date,
                    action.timestamp,
                    action.order_id,
                    action.decision_id,
                    action.action,
                    action.reason,
                    action.required_margin,
                    action.available_margin,
                )
                for action in day.actions[day.action_cursor :]
            )
            day_fills = tuple(day.reports[day.report_cursor :])
            day.action_cursor = len(day.actions)
            day.report_cursor = len(day.reports)
            return StepResult(actions=day_actions, fills=day_fills)
        actions: list[OrderOwnerAction] = []
        remainders: list[RemainderRecord] = []
        fills: list[ExecutionReport] = []
        placements: list[OrderPlacement] = []
        before = self.checkpoint()
        try:
            for report in self.session.reports():
                if self._account_id is not None:
                    self._identities.resolve(self._account_id, report)
                if report.order_id not in self.physical:
                    raise OrderOwnerError(f"unknown order {report.order_id}")
                if report.report_id in self.reports:
                    if self.reports[report.report_id] != report:
                        raise OrderOwnerError(f"conflicting report {report.report_id}")
                    continue
                item = self.physical[report.order_id]
                if report.kind == "placed":
                    placements.append(OrderPlacement(report.order_id, report.venue_clock))
                if report.kind == "fill":
                    if (
                        item.terminal is not None
                        or report.quantity is None
                        or report.quantity > item.remaining + 1e-9
                    ):
                        raise OrderOwnerError(f"invalid fill for {report.order_id}")
                    qty = report.quantity
                    item = replace(
                        item, filled=item.filled + qty, value=item.value + qty * (report.price or 0)
                    )
                    pos = self.positions.setdefault(item.order.symbol, {"long": 0.0, "short": 0.0})
                    side = self._side(item.order)
                    pos[side] = pos.get(side, 0.0) + qty * (
                        1 if item.order.offset == "OPEN" else -1
                    )
                    fills.append(report)
                elif report.kind in ("cancel", "reject"):
                    if item.terminal is not None:
                        raise OrderOwnerError(f"conflicting terminal report for {report.order_id}")
                    unfilled = item.remaining
                    item = replace(item, terminal=report.kind)
                    lid = item.order.logical_order_id
                    if lid is not None and unfilled:
                        logical = self.logical[lid]
                        self.logical[lid] = replace(logical, abandoned=logical.abandoned + unfilled)
                        remainders.append(
                            RemainderRecord(
                                lid,
                                item.order.order_id,
                                unfilled,
                                0,
                                unfilled,
                                item.cancel_reason or report.kind,
                            )
                        )
                self.physical[report.order_id] = replace(item, reports=(*item.reports, report))
                self.reports[report.report_id] = report
        except Exception:
            self.restore(before)
            raise
        self.marks.update(marks)

        def request(
            item: _Physical,
            reason: str,
            required: float | None = None,
            available: float | None = None,
        ) -> None:
            self.cancel_order(item.order.order_id, reason=reason, at=at)
            lid = item.order.logical_order_id
            decision = (
                self.logical[lid].order.decision_id
                if lid is not None and lid in self.logical
                else None
            )
            actions.append(
                OrderOwnerAction(
                    at.date(),
                    at,
                    item.order.order_id,
                    decision,
                    "cancel",
                    reason,
                    required,
                    available,
                )
            )

        if window_end:
            for lid, logical in self.logical.items():
                self.logical[lid] = replace(logical, reason="window end")
            for item in list(self.physical.values()):
                if item.remaining and item.cancel_reason is None:
                    request(item, "window end")
        else:
            required = self._margin(self._positions(False))
            available = self.policy.get("available_cash", 2000000.0)
            if required > available:
                items = list(self.physical.values())
                indexed = list(enumerate(items))
                indexed.sort(
                    key=lambda pair: (
                        self.logical[pair[1].order.logical_order_id].order.as_of
                        if pair[1].order.logical_order_id in self.logical
                        else pair[1].order.as_of,
                        pair[0],
                    ),
                    reverse=True,
                )
                excluded = {item.order.order_id for item in items if item.cancel_reason is not None}
                for _, item in indexed:
                    if self._margin(self._positions(False, excluded)) <= available:
                        break
                    if (
                        item.remaining
                        and item.order.offset == "OPEN"
                        and item.cancel_reason is None
                    ):
                        lid = item.order.logical_order_id
                        if lid is not None and lid in self.logical:
                            self.logical[lid] = replace(self.logical[lid], reason="risk re-check")
                        request(item, "risk re-check", required, available)
                        excluded.add(item.order.order_id)
        return StepResult(
            tuple(actions),
            tuple(remainders),
            tuple(fills),
            self.snapshot(),
            placed=tuple(placements),
        )

    def logical_status(self, logical_order_id: str) -> LogicalOrderSummary:
        if logical_order_id in self._day_logical:
            order = self._day_logical[logical_order_id]
            quantity = require_fixed_quantity(order.quantity)
            states = [
                self._oms.snapshot(key) for key in self._day_logical_physicals[logical_order_id]
            ]
            filled = sum(state.filled_quantity for state in states)
            working = [
                state for state in states if state.status in ("PENDING", "ACCEPTED", "PARTIAL")
            ]
            inflight = sum(state.quantity - state.filled_quantity for state in working)
            refusal = self._day_logical_refusals.get(logical_order_id)
            waiting = bool(working) or logical_order_id in self._wakeups
            status: LogicalOrderStatus
            if filled >= quantity:
                status = "FILLED"
            elif waiting and filled:
                status = "PARTIAL"
            elif any(state.status in ("ACCEPTED", "PARTIAL") for state in working):
                status = "ACCEPTED"
            elif waiting or not states and not refusal:
                status = "PENDING"
            elif any(state.status == "CANCELLED" for state in states) or filled:
                status = "CANCELLED"
            else:
                status = "REJECTED"
            reason = next((state.reason for state in states if state.reason), refusal)
            value = sum((state.average_fill_price or 0) * state.filled_quantity for state in states)
            return LogicalOrderSummary(
                logical_order_id,
                order.decision_id,
                quantity,
                filled,
                quantity - filled,
                inflight,
                value / filled if filled else None,
                status,
                reason,
                len(states),
            )
        logical = self.logical[logical_order_id]
        quantity = require_fixed_quantity(logical.order.quantity)
        items = [
            item
            for item in self.physical.values()
            if item.order.logical_order_id == logical_order_id
        ]
        filled = sum(item.filled for item in items)
        inflight = sum(item.remaining for item in items)
        if filled >= quantity:
            status = "FILLED"
        elif filled > 0 and inflight:
            status = "PARTIAL"
        elif inflight and any(
            report.kind in ("placed", "fill") for item in items for report in item.reports
        ):
            status = "ACCEPTED"
        elif inflight:
            status = "PENDING"
        elif items and (filled > 0 or any(item.terminal != "reject" for item in items)):
            status = "CANCELLED"
        else:
            status = "REJECTED"
        terminal_reason = logical.reason
        if status in ("REJECTED", "CANCELLED"):
            for report in self.reports.values():
                if (
                    report.kind in ("reject", "cancel")
                    and self.physical[report.order_id].order.logical_order_id == logical_order_id
                ):
                    terminal_reason = (
                        report.reason or self.physical[report.order_id].cancel_reason or report.kind
                    )
                    break
        return LogicalOrderSummary(
            logical_order_id,
            logical.order.decision_id,
            quantity,
            filled,
            quantity - filled,
            inflight,
            sum(item.value for item in items) / filled if filled else None,
            status,
            terminal_reason,
            len(items),
        )

    def has_open_order(self, symbol: str) -> bool:
        return symbol in self.open_symbols()

    def open_symbols(self) -> frozenset[str]:
        symbols = {item.order.symbol for item in self.physical.values() if item.remaining}
        symbols.update(order.symbol for order, _, _ in self._held_orders.values())
        symbols.update(
            order.symbol
            for order_id, order in self._known_orders.items()
            if self._oms.snapshot(order_id).status not in _TERMINAL
        )
        return frozenset(symbols)

    def has_any_pending(self) -> bool:
        return bool(self.open_symbols())

    def checkpoint(self) -> object:
        return (
            {symbol: dict(pos) for symbol, pos in self.positions.items()},
            dict(self.marks),
            dict(self.logical),
            dict(self.physical),
            dict(self.reports),
            self._identities.copy(),
            self._oms._fork(),
            self._held_orders.copy(),
            self._known_orders.copy(),
            self._cancel_reasons.copy(),
            self._reserved_margins.copy(),
            self._cash_holds.copy(),
            self._cash_batches.copy(),
            self._cash_batch_spent.copy(),
            self._cash_order_batches.copy(),
            self._basket,
            self._pair,
            self._staged_sell,
            self._linked_ids,
            self._last_positions,
            self._day_counter,
            self._day_logical.copy(),
            {key: value.copy() for key, value in self._day_logical_physicals.items()},
            self._day_logical_refusals.copy(),
            self._sized.copy(),
            self._funded_target_orders.copy(),
            self._conditional_purchase_ids.copy(),
            self._pending_purchase_fills.copy(),
            self._deadlines.copy(),
            self._wakeups.copy(),
            self._timer_children.copy(),
        )

    def restore(self, checkpoint: object) -> None:
        (
            positions,
            marks,
            logical,
            physical,
            reports,
            identities,
            oms,
            held,
            known,
            reasons,
            margins,
            cash_holds,
            cash_batches,
            cash_batch_spent,
            cash_order_batches,
            self._basket,
            self._pair,
            self._staged_sell,
            self._linked_ids,
            last_positions,
            counter,
            day_logical,
            day_physicals,
            day_refusals,
            sized,
            funded_target_orders,
            conditional_purchase_ids,
            pending_purchase_fills,
            deadlines,
            wakeups,
            timer_children,
        ) = cast(
            tuple[
                dict[str, dict[str, float]],
                dict[str, float],
                dict[str, _Logical],
                dict[str, _Physical],
                dict[str, ExecutionReport],
                OrderIdentityRegistry,
                OrderManager,
                dict[str, tuple[Order, Bar, tuple[date, int]]],
                dict[str, Order],
                dict[str, str],
                dict[str, OpeningMargin],
                dict[str, float],
                dict[datetime, float],
                dict[datetime, float],
                dict[str, datetime],
                _CashBasket | None,
                tuple[str, str] | None,
                PhysicalOrder | None,
                tuple[str, str] | None,
                PositionManager | None,
                int,
                dict[str, LogicalOrder],
                dict[str, list[str]],
                dict[str, str],
                dict[str, float],
                set[str],
                set[str],
                dict[str, tuple[datetime, Fraction, Fraction, Fraction]],
                dict[str, datetime],
                dict[str, datetime],
                dict[str, PhysicalOrder],
            ],
            checkpoint,
        )
        self.positions = {symbol: dict(pos) for symbol, pos in positions.items()}
        self.marks = dict(marks)
        self.logical = dict(logical)
        self.physical = dict(physical)
        self.reports = dict(reports)
        self._identities = identities.copy()
        self._oms = oms._fork()
        self._held_orders = held.copy()
        self._known_orders = known.copy()
        self._cancel_reasons = reasons.copy()
        self._reserved_margins = margins.copy()
        self._cash_holds = cash_holds.copy()
        self._cash_batches = cash_batches.copy()
        self._cash_batch_spent = cash_batch_spent.copy()
        self._cash_order_batches = cash_order_batches.copy()
        self._last_positions = last_positions
        self._day_counter = counter
        self._day_logical = day_logical.copy()
        self._day_logical_physicals = {key: value.copy() for key, value in day_physicals.items()}
        self._day_logical_refusals = day_refusals.copy()
        self._sized = sized.copy()
        self._funded_target_orders = funded_target_orders.copy()
        self._conditional_purchase_ids = conditional_purchase_ids.copy()
        self._pending_purchase_fills = pending_purchase_fills.copy()
        self._deadlines = deadlines.copy()
        self._wakeups = wakeups.copy()
        self._timer_children = timer_children.copy()
