"""Read-only Tick decisions and validation of staged physical order intents."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from fractions import Fraction
from importlib import import_module
from inspect import signature
from math import fsum, isfinite
from typing import Any, cast

from joseph_api.execution import PhysicalOrder

_AUTO_CHILD_ORDER_SEPARATOR = "#auto#"


def _clock(value: Any) -> bool:
    return isinstance(value, datetime) and value.utcoffset() == timedelta(0)


@dataclass(frozen=True, slots=True)
class TickObservation:
    """One detached observation from an admitted input, with its actual visibility."""

    symbol: str
    event_at: datetime
    received_at: datetime
    available_at: datetime
    visible_at: datetime
    sequence: int
    payload: bytes

    def __post_init__(self) -> None:
        clocks = (self.event_at, self.received_at, self.available_at, self.visible_at)
        if (
            type(self.symbol) is not str
            or not self.symbol
            or type(self.sequence) is not int
            or self.sequence < 0
            or type(self.payload) is not bytes
            or not all(_clock(clock) for clock in clocks)
            or any(clock > self.visible_at for clock in clocks[:-1])
        ):
            raise ValueError("invalid visible tick observation")


@dataclass(frozen=True, slots=True)
class TickPosition:
    symbol: str
    long_today: float
    long_yesterday: float
    short_today: float
    short_yesterday: float

    def __post_init__(self) -> None:
        quantities = (self.long_today, self.long_yesterday, self.short_today, self.short_yesterday)
        if (
            type(self.symbol) is not str
            or not self.symbol
            or any(
                type(value) not in (int, float) or not isfinite(value) or value < 0
                for value in quantities
            )
        ):
            raise ValueError("invalid tick position facts")


@dataclass(frozen=True, slots=True)
class TickFill:
    fill_id: str
    order_id: str
    symbol: str
    side: str
    offset: str
    at: datetime
    visible_at: datetime
    quantity: float
    price: float
    fee: float

    def __post_init__(self) -> None:
        if (
            any(
                type(value) is not str or not value
                for value in (self.fill_id, self.order_id, self.symbol)
            )
            or self.side not in ("BUY", "SELL")
            or self.offset not in ("OPEN", "CLOSE_TODAY", "CLOSE_YESTERDAY")
            or not _clock(self.at)
            or not _clock(self.visible_at)
            or self.at > self.visible_at
            or any(
                type(value) not in (int, float) or not isfinite(value)
                for value in (self.quantity, self.price, self.fee)
            )
            or self.quantity <= 0
            or self.price <= 0
            or self.fee < 0
        ):
            raise ValueError("invalid visible fill facts")


@dataclass(frozen=True, slots=True)
class TickRefusal:
    """A physical admission refusal made earlier in the current trading day."""

    order_id: str
    reason: str

    def __post_init__(self) -> None:
        if any(
            type(value) is not str or not value.strip() for value in (self.order_id, self.reason)
        ):
            raise ValueError("invalid tick admission refusal")


@dataclass(frozen=True, slots=True)
class TickActiveOrder:
    order_id: str
    symbol: str
    side: str
    offset: str
    original_quantity: int | float
    remaining_quantity: int | float
    status: str
    reason: str | None = None

    def __post_init__(self) -> None:
        if (
            any(type(v) is not str or not v for v in (self.order_id, self.symbol))
            or self.side not in ("BUY", "SELL")
            or self.offset not in ("OPEN", "CLOSE_TODAY", "CLOSE_YESTERDAY")
            or not _number(self.original_quantity)
            or not _number(self.remaining_quantity)
            or not 0 < self.remaining_quantity <= self.original_quantity
            or self.status not in ("OPEN", "PARTIALLY_FILLED", "CANCEL_PENDING")
            or (self.status == "OPEN" and self.remaining_quantity != self.original_quantity)
            or (
                self.status == "PARTIALLY_FILLED"
                and self.remaining_quantity >= self.original_quantity
            )
            or (
                self.reason is not None
                and (type(self.reason) is not str or not self.reason.strip())
            )
        ):
            raise ValueError("invalid active tick order")


@dataclass(frozen=True, slots=True)
class TickValuationLeg:
    """A held leg's historical booked margin and current visible valuation."""

    symbol: str
    direction: str
    quantity: float
    last_price: float
    price_time: datetime
    booked_margin: float
    margin_latest: float
    unrealized_pnl: float
    margin_group: str
    last_price_exact: str | None = None


@dataclass(frozen=True, slots=True)
class TickAccountValuation:
    """Account facts at the decision cutoff; excludes in-flight reservations."""

    account_id: str
    binding_generation: str
    ledger_revision: str
    valuation_revision: str
    report_watermark: tuple[tuple[str, str], ...] | None
    processed_fill_ids: tuple[str, ...]
    margin_basis: str
    margin_latest: float
    legs: tuple[TickValuationLeg, ...]
    four_rate_terms_verified: bool = False

    @property
    def margin_estimated(self) -> float:
        raise NotImplementedError("estimated margin is not implemented")


@dataclass(frozen=True, slots=True)
class TickMarginUsage:
    """Exact joined owner values, if supplied for the same account and cutoff."""

    as_of: datetime
    account_id: str
    binding_generation: str
    ledger_revision: str
    valuation_revision: str
    report_watermark: tuple[tuple[str, str], ...]
    processed_fill_ids: tuple[str, ...]
    reservation_revision: int
    risk_funds: Fraction
    margin_max: Fraction

    def __post_init__(self) -> None:
        if (
            not _clock(self.as_of)
            or type(self.account_id) is not str
            or not self.account_id
            or type(self.binding_generation) is not str
            or not self.binding_generation
            or type(self.ledger_revision) is not str
            or not self.ledger_revision
            or type(self.valuation_revision) is not str
            or not self.valuation_revision
            or type(self.report_watermark) is not tuple
            or type(self.processed_fill_ids) is not tuple
            or type(self.reservation_revision) is not int
            or self.reservation_revision < 0
            or type(self.risk_funds) is not Fraction
            or type(self.margin_max) is not Fraction
            or self.margin_max < 0
        ):
            raise ValueError("invalid exact joined margin usage")

    @property
    def ratio(self) -> Fraction | None:
        return self.margin_max / self.risk_funds if self.risk_funds > 0 else None

    @property
    def level(self) -> str | None:
        if self.margin_max > self.risk_funds:
            return "ERROR"
        if self.risk_funds > 0 and 100 * self.margin_max >= 95 * self.risk_funds:
            return "WARNING"
        return None

    @property
    def opening_blocked(self) -> bool:
        return self.risk_funds <= 0 or self.margin_max >= self.risk_funds

    @property
    def risk_funds_nonpositive(self) -> bool:
        return self.risk_funds <= 0


@dataclass(frozen=True, slots=True)
class TickAccountFacts:
    """A detached account snapshot, not an owner or account control interface."""

    as_of: datetime
    cash: float
    positions: tuple[TickPosition, ...]
    fills: tuple[TickFill, ...]
    refusals: tuple[TickRefusal, ...] = ()
    active_orders: tuple[TickActiveOrder, ...] = ()
    cancellation_refusals: tuple[TickRefusal, ...] = ()
    active_orders_available: bool = False
    valuation: TickAccountValuation | None = None
    margin_usage: TickMarginUsage | None = None

    @property
    def margin_estimated(self) -> float:
        raise NotImplementedError("estimated margin is not implemented")

    def __post_init__(self) -> None:
        if (
            not _clock(self.as_of)
            or type(self.cash) not in (int, float)
            or not isfinite(self.cash)
            or type(self.positions) is not tuple
            or type(self.fills) is not tuple
            or type(self.refusals) is not tuple
            or type(self.active_orders_available) is not bool
            or (self.valuation is not None and type(self.valuation) is not TickAccountValuation)
            or (self.margin_usage is not None and type(self.margin_usage) is not TickMarginUsage)
            or (
                self.margin_usage is not None
                and (
                    self.valuation is None
                    or self.margin_usage.as_of != self.as_of
                    or self.margin_usage.account_id != self.valuation.account_id
                    or self.margin_usage.binding_generation != self.valuation.binding_generation
                    or self.margin_usage.ledger_revision != self.valuation.ledger_revision
                    or self.margin_usage.valuation_revision != self.valuation.valuation_revision
                    or self.margin_usage.report_watermark != self.valuation.report_watermark
                    or self.margin_usage.processed_fill_ids != self.valuation.processed_fill_ids
                )
            )
            or (not self.active_orders_available and bool(self.active_orders))
            or type(self.active_orders) is not tuple
            or any(type(item) is not TickActiveOrder for item in self.active_orders)
            or len({item.order_id for item in self.active_orders}) != len(self.active_orders)
            or type(self.cancellation_refusals) is not tuple
            or any(type(item) is not TickRefusal for item in self.cancellation_refusals)
            or any(type(item) is not TickRefusal for item in self.refusals)
            or len({item.order_id for item in self.refusals}) != len(self.refusals)
            or any(type(item) is not TickPosition for item in self.positions)
            or any(
                type(item) is not TickFill or item.visible_at > self.as_of for item in self.fills
            )
            or len({item.symbol for item in self.positions}) != len(self.positions)
            or len({item.fill_id for item in self.fills}) != len(self.fills)
        ):
            raise ValueError("invalid account facts at tick cutoff")


@dataclass(frozen=True, slots=True)
class TickDecisionContext:
    """Current visible prefix and detached account facts; no order or session access."""

    as_of: datetime
    current: TickObservation
    observations: tuple[TickObservation, ...]
    account: TickAccountFacts

    def __post_init__(self) -> None:
        if (
            not _clock(self.as_of)
            or type(self.current) is not TickObservation
            or type(self.observations) is not tuple
            or not self.observations
            or any(type(item) is not TickObservation for item in self.observations)
            or self.observations[-1] != self.current
            or self.current.visible_at != self.as_of
            or any(item.visible_at > self.as_of for item in self.observations)
            or any(
                (a.visible_at, a.sequence) >= (b.visible_at, b.sequence)
                for a, b in zip(self.observations, self.observations[1:])
            )
            or len({item.sequence for item in self.observations}) != len(self.observations)
            or type(self.account) is not TickAccountFacts
            or self.account.as_of != self.as_of
        ):
            raise ValueError("invalid tick decision context")


def _number(value: object) -> bool:
    """Only accept finite numeric values that survive the gateway float conversion."""
    if type(value) not in (int, float):
        return False
    try:
        converted = float(cast(Any, value))
        return isfinite(converted) and (type(value) is float or int(converted) == value)
    except (OverflowError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class TickOrderIntent:
    """Raw strategy values, before any gateway model can coerce their types."""

    order_id: str
    symbol: str
    side: str
    offset: str
    type: str
    quantity: int | float
    price: int | float | None
    as_of: datetime
    deadline: datetime | None = None

    def __post_init__(self) -> None:
        if (
            any(
                type(v) is not str or not v or v.strip() != v
                for v in (self.order_id, self.symbol, self.side, self.offset, self.type)
            )
            or self.side not in ("BUY", "SELL")
            or self.offset not in ("OPEN", "CLOSE_TODAY", "CLOSE_YESTERDAY", "AUTO")
            or self.type not in ("MARKET", "LIMIT")
            or not _number(self.quantity)
            or self.quantity <= 0
            or not float(self.quantity).is_integer()
            or not _clock(self.as_of)
            or (
                self.deadline is not None
                and (
                    self.type != "LIMIT" or not _clock(self.deadline) or self.deadline <= self.as_of
                )
            )
            or (self.type == "MARKET" and self.price is not None)
            or (
                self.type == "LIMIT"
                and (not _number(self.price) or self.price is None or self.price <= 0)
            )
        ):
            raise ValueError("invalid raw tick order intent")


@dataclass(frozen=True, slots=True)
class TickCancelIntent:
    """Request cancellation of an order visible in the decision snapshot."""

    order_id: str
    as_of: datetime

    def __post_init__(self) -> None:
        if type(self.order_id) is not str or not self.order_id or not _clock(self.as_of):
            raise ValueError("invalid tick cancellation intent")


class TickIntentValidator:
    """Validate staged intents with a trusted, explicitly advanced trading day."""

    def __init__(
        self,
        callback: Callable[[TickDecisionContext], tuple[TickOrderIntent | TickCancelIntent, ...]],
        *,
        contracts: tuple[str, ...],
        history_limit: int | None = None,
        precision: str = "microsecond",
        allow_auto: bool = False,
    ):
        if not callable(callback):
            raise TypeError("tick decision callback is required")
        try:
            signature(callback).bind(object())
        except (TypeError, ValueError):
            raise ValueError("tick decision callback has incompatible signature") from None
        if (
            type(contracts) is not tuple
            or not contracts
            or any(type(s) is not str or not s for s in contracts)
            or len(set(contracts)) != len(contracts)
        ):
            raise ValueError("tick contracts must be unique and nonempty")
        if history_limit is not None and (type(history_limit) is not int or history_limit < 1):
            raise ValueError("tick history limit must be a positive integer")
        if precision not in ("microsecond", "nanosecond") or type(allow_auto) is not bool:
            raise ValueError("unsupported tick decision precision or automatic offset mode")
        self._allow_auto = allow_auto
        self._exact_clock = (
            import_module("joseph_api.clock").EpochNanosecond if precision == "nanosecond" else None
        )
        self._history_limit = history_limit
        self._sequences: set[int] = set()
        self._last_sequence: int | None = None
        self._history: tuple[TickObservation, ...] = ()
        self._callback = callback
        self._contracts = frozenset(contracts)
        self._seen: set[str] = set()
        self._day: date | None = None
        self._prefix: tuple[TickObservation, ...] = ()
        self._last_clock: datetime | None = None
        self._immutable_progress: dict[int, Any] = {}

    def begin_day(self, day: date) -> None:
        """Advance at a host-verified trading-day boundary, never a civil-date guess."""
        if type(day) is not date or (self._day is not None and day <= self._day):
            raise ValueError("tick trading days must advance")
        self._day = day
        self._prefix = ()
        self._sequences.clear()
        self._history = ()
        self._last_sequence = None

    def observations_with(self, current: TickObservation) -> tuple[TickObservation, ...]:
        """Build a detached daily history without sharing the validator's saved objects."""
        return (*self._history, current)

    def decide(
        self, context: TickDecisionContext
    ) -> tuple[PhysicalOrder | TickOrderIntent | TickCancelIntent, ...]:
        if self._day is None or type(context) is not TickDecisionContext:
            raise ValueError("tick decision requires a trusted day and detached context")
        if self._exact_clock is not None and type(context.as_of) is not self._exact_clock:
            raise ValueError("tick decision requires an exact nanosecond clock")
        if (
            context.observations != (*self._prefix, context.current)
            or context.current.sequence in self._sequences
            or (
                self._last_clock == context.as_of
                and self._last_sequence is not None
                and context.current.sequence <= self._last_sequence
            )
            or (self._last_clock is not None and context.as_of < self._last_clock)
        ):
            raise ValueError("tick observation prefix or clock changed")
        if (
            any(item.symbol not in self._contracts for item in context.observations)
            or any(item.symbol not in self._contracts for item in context.account.positions)
            or any(item.symbol not in self._contracts for item in context.account.fills)
            or any(item.symbol not in self._contracts for item in context.account.active_orders)
        ):
            raise ValueError("tick decision contains an unadmitted contract")
        # The progress values are immutable tuples of primitive identifiers. Keep
        # copying the enclosing views so attribute replacement is still detected.
        memo: dict[int, Any] = {}
        for view in (context.account.valuation, context.account.margin_usage):
            if view is None:
                continue
            prefix, fills = view.report_watermark, view.processed_fill_ids
            if type(prefix) is tuple and (
                self._immutable_progress.get(id(prefix)) is prefix
                or all(
                    type(entry) is tuple
                    and len(entry) == 2
                    and type(entry[0]) is str
                    and type(entry[1]) is str
                    for entry in prefix
                )
            ):
                memo[id(prefix)] = prefix
            if type(fills) is tuple and (
                self._immutable_progress.get(id(fills)) is fills
                or all(type(item) is str for item in fills)
            ):
                memo[id(fills)] = fills
        self._immutable_progress = memo.copy()
        detached = deepcopy(context, memo)
        result = self._callback(context)
        if context != detached:
            raise ValueError("tick callback modified its detached context")
        if type(result) is not tuple or any(
            type(item) not in (TickOrderIntent, TickCancelIntent) for item in result
        ):
            raise ValueError("tick decision must return a tuple of raw tick order intents")
        staged: list[PhysicalOrder | TickOrderIntent | TickCancelIntent] = []
        ids: set[str] = set()
        for item in result:
            # Revalidate even frozen objects: callers can bypass constructors.
            item.__post_init__()
            if isinstance(item, TickCancelIntent):
                if (
                    not context.account.active_orders_available
                    or item.as_of != context.as_of
                    or not any(
                        order.order_id == item.order_id and order.status != "CANCEL_PENDING"
                        for order in context.account.active_orders
                    )
                ):
                    raise ValueError("unsupported tick cancellation intent")
                staged.append(item)
                continue
            if self._allow_auto and _AUTO_CHILD_ORDER_SEPARATOR in item.order_id:
                raise ValueError("tick order ID uses the reserved automatic child separator")
            if (
                item.order_id in self._seen
                or item.order_id in ids
                or item.symbol not in self._contracts
                or item.as_of != context.as_of
                or (
                    self._exact_clock is not None
                    and item.deadline is not None
                    and type(item.deadline) is not self._exact_clock
                )
            ):
                raise ValueError("unsupported tick order intent")
            if item.offset == "AUTO":
                if not self._allow_auto or item.quantity > 2**53:
                    raise ValueError("automatic tick intent is not admitted")
                ids.add(item.order_id)
                staged.append(item)
                continue
            try:
                order = PhysicalOrder.model_validate(
                    {
                        "order_id": item.order_id,
                        "symbol": item.symbol,
                        "side": item.side,
                        "offset": item.offset,
                        "type": item.type,
                        "quantity": item.quantity,
                        "price": item.price,
                        "as_of": item.as_of,
                        "deadline": item.deadline,
                    }
                )
            except ValueError:
                raise ValueError("invalid tick physical order") from None
            if (
                order.quantity != item.quantity
                or order.price != item.price
                or order.as_of != item.as_of
                or order.deadline != item.deadline
                or order.order_id != item.order_id
                or order.symbol != item.symbol
                or order.side != item.side
                or order.offset != item.offset
                or order.type != item.type
            ):
                raise ValueError("tick physical order changed during conversion")
            ids.add(item.order_id)
            staged.append(order)
        self._seen.update(ids)
        self._prefix = detached.observations
        self._history = context.observations
        self._last_sequence = detached.current.sequence
        if self._history_limit is not None:
            self._sequences.add(detached.current.sequence)
            if len(self._prefix) == self._history_limit:
                self._prefix = self._prefix[1:]
                self._history = self._history[1:]
        self._last_clock = detached.as_of
        return tuple(staged)


def tick_account_valuation(projection: Any) -> TickAccountValuation:
    """Build decision-visible valuation from a single ledger projection."""
    groups: dict[str, list[list[float]]] = {}
    valuation_legs = []
    for leg in projection.legs:
        sides = groups.setdefault(leg.margin_group, [[], []])
        sides[0 if leg.direction == "LONG" else 1].append(leg.current_margin)
        valuation_legs.append(
            TickValuationLeg(
                leg.symbol,
                leg.direction,
                leg.quantity,
                leg.mark,
                leg.mark_time,
                leg.booked_margin,
                leg.current_margin,
                leg.unrealized_pnl,
                leg.margin_group,
                projection.marks[leg.symbol].price_exact,
            )
        )
    if projection.margin_basis == "gross":
        margin_latest = fsum(value for sides in groups.values() for side in sides for value in side)
    elif projection.margin_basis == "cffex_index_larger_side":
        margin_latest = fsum(max(fsum(side) for side in sides) for sides in groups.values())
    else:
        raise ValueError("unsupported tick margin basis")
    return TickAccountValuation(
        projection.account_id,
        projection.binding_generation,
        projection.ledger_revision,
        projection.valuation_revision,
        projection.report_watermark,
        projection.processed_fill_ids,
        projection.margin_basis,
        margin_latest,
        tuple(valuation_legs),
        bool(projection.economics)
        and all(
            getattr(item, "research_availability_validated", False) is True
            for item in projection.economics.values()
        ),
    )
