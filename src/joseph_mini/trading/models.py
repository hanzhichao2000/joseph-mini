from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite
from typing import Any, Literal

import joseph_api
from joseph_api.enums import Exchange
from joseph_api.symbol_utils import (
    InternalSymbolMixin,
    format_internal_symbol,
    validate_symbol_contract,
)
from pydantic import (
    BaseModel,
    Field,
    ValidationInfo,
    computed_field,
    field_validator,
    model_validator,
)

TargetLeg = Literal["LONG", "SHORT", "NET"]
IntentKind = Literal["OPEN", "CLOSE", "UNLOCK", "REVERSAL", "FORCED_CLOSE"]
IntentSource = Literal[
    "STRATEGY", "DAY_END_CLEANUP", "ROLLOVER_CLEANUP", "BACKTEST_FINALIZE", "RISK_FORCE_FLAT"
]


class Event(BaseModel):
    """Base class for all events in the system.

    All events are timestamped and immutable.
    Provides foundation for event sourcing and audit trail.
    """

    timestamp: datetime = Field(..., description="Event timestamp")

    model_config = {"frozen": True}


class MarketDataEvent(InternalSymbolMixin, Event):
    """Base class for all market data events.

    Market data events come from external sources (exchanges, data providers)
    and always reference a specific instrument/contract.
    """

    symbol: str = Field(..., min_length=1, description="Contract/instrument symbol")
    source_sequence_id: str | None = Field(
        default=None,
        description="Optional provider/runtime ordering key for deterministic sequencing",
    )

    @property
    def event_time(self) -> datetime:
        """Normalized event-time view for core consumers."""
        return self.timestamp

    @property
    def source_kind(self) -> str:
        """Normalized market-event kind label for core routing."""
        return self.__class__.__name__.lower()

    @property
    def sequence_id(self) -> str | None:
        """Normalized ordering key if provided by the source/runtime."""
        return self.source_sequence_id


class ExecutionEvent(InternalSymbolMixin, Event):
    """Base class for execution-related events.

    Execution events track the order lifecycle and fills.
    """

    symbol: str = Field(..., min_length=1, description="Contract symbol")
    side: Literal["BUY", "SELL"] = Field(..., description="Order side")
    offset: Literal["OPEN", "CLOSE", "CLOSE_TODAY", "CLOSE_YESTERDAY"] = Field(
        ..., description="Position offset (for futures)"
    )


@dataclass(slots=True, frozen=True)
class BarData:
    """Lightweight OHLC bar data for performance-critical paths.

    This dataclass provides ~90% memory reduction and ~5x faster object creation
    compared to the Pydantic Bar model. Use this for hot paths during backtesting.

    Key differences from Bar:
    - No validation (validation done at data source/DAL layer)
    - Uses __slots__ for memory efficiency
    - Frozen (immutable) for thread safety

    For API boundaries and serialization, use the Pydantic Bar model instead.

    Attributes:
        timestamp: Bar close time (same as Bar.timestamp)
        symbol: Contract/instrument symbol (e.g., "CFFEX.IF2506")
        exchange: Exchange enum
        open_time: Bar period start time
        trading_date: Trading date for this bar
        open: Opening price
        high: Highest price
        low: Lowest price
        close: Closing price
        settle: Settlement price (for futures)
        volume: Total volume
        open_interest: Open interest (for futures)

    Example:
        >>> from datetime import date, datetime
        >>> from joseph_api.enums import Exchange
        >>> bar_data = BarData(
        ...     timestamp=datetime(2024, 1, 15, 15, 0, 0),
        ...     symbol="CFFEX.IF2506",
        ...     exchange=Exchange.CFFEX,
        ...     open_time=datetime(2024, 1, 15, 9, 30, 0),
        ...     trading_date=date(2024, 1, 15),
        ...     open=4000.0,
        ...     high=4050.0,
        ...     low=3950.0,
        ...     close=4020.0,
        ...     settle=4025.0,
        ...     volume=100000.0,
        ...     open_interest=50000.0,
        ... )
        >>> bar_data.close
        4020.0
    """

    timestamp: datetime
    symbol: str
    exchange: Exchange
    open_time: datetime
    trading_date: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    settle: float | None = None  # Only available for daily bars or day-end
    open_interest: float | None = None  # May be unavailable for intraday
    limit_up: float | None = None
    limit_down: float | None = None
    execution_point: Literal["open", "valuation"] | None = None
    opening_capacity: float | None = None

    def to_pydantic(self) -> Bar:
        """Convert to Pydantic Bar model for serialization/API boundaries.

        Returns:
            Bar: Pydantic model instance with validation

        Example:
            >>> bar_data = BarData(
            ...     timestamp=datetime(2024, 1, 15, 15, 0, 0),
            ...     symbol="CFFEX.IF2506",
            ...     exchange=Exchange.CFFEX,
            ...     open_time=datetime(2024, 1, 15, 9, 30, 0),
            ...     trading_date=date(2024, 1, 15),
            ...     open=4000.0, high=4050.0, low=3950.0, close=4020.0,
            ...     settle=4025.0, volume=100000.0, open_interest=50000.0,
            ... )
            >>> bar = bar_data.to_pydantic()
            >>> isinstance(bar, Bar)
            True
        """
        # Convert to internal symbol format if needed
        symbol = self.symbol
        if "." not in symbol:
            symbol = format_internal_symbol(self.exchange, symbol)

        return Bar(
            timestamp=self.timestamp,
            symbol=symbol,
            open_time=self.open_time,
            trading_date=self.trading_date,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            settle=self.settle,
            volume=self.volume,
            open_interest=self.open_interest,
            limit_up=self.limit_up,
            limit_down=self.limit_down,
            execution_point=self.execution_point,
            opening_capacity=self.opening_capacity,
        )


class Bar(MarketDataEvent):
    """OHLC bar data event.

    Aggregated market data over a time period (daily, hourly, etc.).
    Logically derived from ticks, but in MVP provided pre-aggregated.

    Time range semantics:
    - First bar of each session (morning/afternoon/night): [open_time, close_time]
    - Subsequent bars within session: (open_time, close_time]

    Example (5-min bars):
    - Morning 1st:  [09:30, 09:35] includes 09:30:00 tick
    - Morning 2nd:  (09:35, 09:40] excludes 09:35:00, includes up to 09:40:00
    - Afternoon 1st: [13:00, 13:05] includes 13:00:00 tick
    - Night 1st:    [21:00, 21:05] includes 21:00:00 tick
    """

    share_split: bool = False
    open_time: datetime = Field(..., description="Bar period start time")
    # Note: close_time is inherited as 'timestamp' from Event base class
    trading_date: date = Field(..., description="Trading date for this bar")
    open: float = Field(..., gt=0, description="Opening price")
    high: float = Field(..., gt=0, description="Highest price")
    low: float = Field(..., gt=0, description="Lowest price")
    close: float = Field(..., gt=0, description="Closing price")
    settle: float | None = Field(
        default=None, gt=0, description="Settlement price (daily bars only)"
    )
    volume: float = Field(..., ge=0, description="Total volume")
    open_interest: float | None = Field(
        default=None, ge=0, description="Open interest (may be unavailable for intraday)"
    )
    limit_up: float | None = Field(default=None, gt=0, description="Upper price limit")
    limit_down: float | None = Field(default=None, gt=0, description="Lower price limit")
    execution_point: Literal["open", "valuation"] | None = None
    opening_capacity: float | None = None

    @staticmethod
    def from_spot_minute(record: object) -> Bar:
        """Project a typed, completed spot minute for observation in direct replay."""
        record_type = getattr(joseph_api, "SpotClosedMinute", None)
        if record_type is None or not isinstance(record, record_type):
            raise ValueError("expected a joseph_api.SpotClosedMinute record")
        minute = record_type.model_validate_json(record.model_dump_json())
        if minute.closed is not True:
            raise ValueError("spot minute must be confirmed closed")
        if minute.source.locator.kind != "archive":
            raise ValueError("expected an archived spot minute")
        opened = minute.window.start.to_datetime()
        return _SpotMinuteBar(
            instrument=minute.instrument,
            symbol=minute.instrument.symbol,
            open_time=opened,
            timestamp=opened + timedelta(minutes=1),
            trading_date=opened.date(),
            source_sequence_id=str(minute.source.locator.row),
            open=minute.open,
            high=minute.high,
            low=minute.low,
            close=minute.close,
            volume=minute.base_volume,
        )

    @field_validator("opening_capacity", mode="before")
    @classmethod
    def validate_opening_capacity_type(cls, value: Any) -> Any:
        if isinstance(value, bool) or (value is not None and not isinstance(value, (int, float))):
            raise ValueError("opening capacity must be numeric")
        return value

    @model_validator(mode="after")
    def validate_execution_point(self) -> Bar:
        if self.execution_point is None:
            if self.opening_capacity is not None:
                raise ValueError("opening capacity requires an opening point")
            return self
        if (
            self.volume != 0
            or not isfinite(self.open)
            or not (self.open == self.high == self.low == self.close)
        ):
            raise ValueError("execution points require finite equal prices and zero volume")
        if self.execution_point == "open":
            if (
                self.opening_capacity is None
                or not isfinite(self.opening_capacity)
                or self.opening_capacity <= 0
                or self.open_time != self.timestamp
            ):
                raise ValueError("opening point requires positive capacity and its opening time")
        elif self.opening_capacity is not None:
            raise ValueError("valuation point cannot carry opening capacity")
        return self

    @field_validator("high")
    @classmethod
    def validate_high(cls, v: float, info: ValidationInfo) -> float:
        """Ensure high >= low, open, close."""
        if "low" in info.data and v < info.data["low"]:
            raise ValueError(f"high ({v}) must be >= low ({info.data['low']})")
        if "open" in info.data and v < info.data["open"]:
            raise ValueError(f"high ({v}) must be >= open ({info.data['open']})")
        if "close" in info.data and v < info.data["close"]:
            raise ValueError(f"high ({v}) must be >= close ({info.data['close']})")
        return v

    @field_validator("low")
    @classmethod
    def validate_low(cls, v: float, info: ValidationInfo) -> float:
        """Ensure low <= high, open, close."""
        if "open" in info.data and v > info.data["open"]:
            raise ValueError(f"low ({v}) must be <= open ({info.data['open']})")
        if "close" in info.data and v > info.data["close"]:
            raise ValueError(f"low ({v}) must be <= close ({info.data['close']})")
        return v

    @classmethod
    def from_dataclass(cls, bar_data: BarData) -> Bar:
        """Create Bar from BarData dataclass.

        Use this when you need to convert a lightweight BarData instance
        to a validated Pydantic Bar model for API boundaries.

        Args:
            bar_data: BarData instance to convert

        Returns:
            Bar: Validated Pydantic model instance
        """
        # Convert to internal symbol format if needed
        symbol = bar_data.symbol
        if "." not in symbol:
            symbol = format_internal_symbol(bar_data.exchange, symbol)

        return cls(
            timestamp=bar_data.timestamp,
            symbol=symbol,
            open_time=bar_data.open_time,
            trading_date=bar_data.trading_date,
            open=bar_data.open,
            high=bar_data.high,
            low=bar_data.low,
            close=bar_data.close,
            settle=bar_data.settle,
            volume=bar_data.volume,
            open_interest=bar_data.open_interest,
            limit_up=bar_data.limit_up,
            limit_down=bar_data.limit_down,
            execution_point=bar_data.execution_point,
            opening_capacity=bar_data.opening_capacity,
        )

    def to_dataclass(self) -> BarData:
        """Convert to lightweight BarData dataclass for hot paths.

        Use this when you need a memory-efficient representation for
        performance-critical operations during backtesting.

        Returns:
            BarData: Lightweight dataclass instance (no validation)
        """
        return BarData(
            timestamp=self.timestamp,
            symbol=self.symbol,
            exchange=self.exchange,
            open_time=self.open_time,
            trading_date=self.trading_date,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            settle=self.settle,
            volume=self.volume,
            open_interest=self.open_interest,
            limit_up=self.limit_up,
            limit_down=self.limit_down,
            execution_point=self.execution_point,
            opening_capacity=self.opening_capacity,
        )


class _SpotMinuteBar(Bar):
    """A qualified completed spot observation, carried only on the decision path."""

    model_config = {"allow_inf_nan": False}
    instrument: Any

    @field_validator("symbol")
    @classmethod
    def _validate_symbol_format(cls, value: str) -> str:
        validate_symbol_contract(value)
        return value

    @model_validator(mode="after")
    def _validate_spot_identity(self) -> _SpotMinuteBar:
        instrument_type = getattr(joseph_api, "CryptoInstrument", None)
        if instrument_type is None or not isinstance(self.instrument, instrument_type):
            raise ValueError("expected a qualified CryptoInstrument")
        instrument = instrument_type.model_validate(self.instrument)
        if instrument.product != "SPOT" or self.symbol != instrument.symbol:
            raise ValueError("spot minute instrument and bar symbol must agree")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def exchange_symbol(self) -> str:
        return str(self.instrument.exchange_symbol)


class Order(ExecutionEvent):
    """Order event.

    Note: Unlike other events, Order is MUTABLE (frozen=False) because
    order status changes after submission (PENDING → FILLED, etc.).

    This is a pragmatic decision for MVP - post-MVP could use immutable
    OrderSubmitted/OrderFilled/OrderCancelled events instead.

    Order Types:
        - MARKET: Execute at current market price. `price` is optional (ignored by Matcher).
        - LIMIT: Execute only if market price meets limit price. `price` is required.
    """

    order_id: str = Field(..., min_length=1, description="Unique order identifier")
    order_type: Literal["MARKET", "LIMIT"] = Field(
        default="MARKET",
        description="Order type: MARKET executes at current price, LIMIT at specified price",
    )
    price: float | None = Field(
        default=None,
        gt=0,
        description="Limit price (required for LIMIT orders, optional for MARKET)",
    )
    quantity: float = Field(..., gt=0, description="Order quantity (supports fractional)")
    status: Literal["PENDING", "FILLED", "PARTIAL", "CANCELLED"] = Field(
        default="PENDING", description="Order status"
    )
    filled_quantity: float = Field(default=0.0, ge=0, description="Filled quantity")
    target_leg: TargetLeg | None = Field(
        default=None, description="Intended leg to modify under hedged execution"
    )
    intent_kind: IntentKind | None = Field(
        default=None, description="High-level execution intent for routing/audit"
    )
    intent_source: IntentSource | None = Field(
        default=None, description="Originating authority for execution intent"
    )
    origin_order_id: str | None = Field(
        default=None, description="Original order lineage identifier for residual/reversal flows"
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Order lineage metadata")

    model_config = {"frozen": False}  # MUTABLE - status can change

    @model_validator(mode="after")
    def validate_price_for_order_type(self) -> Order:
        """Ensure LIMIT orders have a price."""
        if self.order_type == "LIMIT" and self.price is None:
            raise ValueError("LIMIT orders must have a price")
        return self

    @field_validator("filled_quantity")
    @classmethod
    def validate_filled_quantity(cls, v: float, info: ValidationInfo) -> float:
        """Ensure filled_quantity <= quantity."""
        if "quantity" in info.data and v > info.data["quantity"]:
            raise ValueError(
                f"filled_quantity ({v}) cannot exceed quantity ({info.data['quantity']})"
            )
        return v


class Fill(ExecutionEvent):
    """Fill event (order execution report).

    Represents a completed or partial order execution.
    Immutable record of what was executed.

    The actual fee is supplied by the execution report when available.
    """

    fill_id: str = Field(..., min_length=1, description="Unique fill identifier")
    trading_date: date | None = Field(
        default=None, description="Declared venue/runtime trading day; absent in legacy records"
    )
    order_id: str = Field(..., min_length=1, description="Parent order ID")
    fill_price: float = Field(..., gt=0, description="Execution price")
    fill_quantity: float = Field(..., gt=0, description="Executed quantity")
    fee: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, description="Actual fill fee"
    )
    reference_bar_open: float | None = Field(
        default=None, description="Reference bar open price used for fill calculation"
    )


class Position(InternalSymbolMixin, BaseModel):
    """Current position in a contract.

    Position is DERIVED STATE, NOT persisted as primary model:
    - Backtest: Computed from Fill event history at runtime
    - Live: Computed from fills + validated against exchange API

    Position is mutable because:
    - Quantity/avg_price change as fills execute
    - Unrealized P&L updates as market moves
    - Margin recalculated on price changes

    See DATA_MODELING.md for event sourcing rationale.
    """

    symbol: str = Field(..., min_length=1, description="Contract symbol")
    direction: Literal["LONG", "SHORT"] = Field(..., description="Position direction")
    quantity: float = Field(..., ge=0, description="Position quantity (supports fractional)")
    td_quantity: float = Field(default=0.0, ge=0, description="Today's position quantity")
    yd_quantity: float = Field(default=0.0, ge=0, description="Yesterday's position quantity")
    avg_price: float = Field(
        ...,
        gt=0,
        description="Average cost price. In daily settlement (逐日盯市) mode, "
        "resets to settlement price at day-end. See entry_price for original cost.",
    )
    entry_price: float | None = Field(
        default=None,
        description="Original entry price (immutable reference). "
        "In daily settlement (逐日盯市) mode, avg_price resets to settlement price "
        "daily while entry_price preserves the original cost basis. "
        "Defaults to avg_price if not explicitly set.",
    )
    open_trading_date: date = Field(..., description="Date position was opened")
    margin: float = Field(..., ge=0, description="Margin occupied by this position")
    unrealized_pnl: float = Field(default=0.0, description="Unrealized P&L (mark-to-market)")

    model_config = {"frozen": False}  # Mutable state

    @model_validator(mode="after")
    def validate_td_yd_quantities(self) -> Position:
        """Ensure quantity equals td_quantity + yd_quantity."""
        if abs(self.quantity - (self.td_quantity + self.yd_quantity)) > 1e-10:
            raise ValueError(
                f"Position quantity ({self.quantity}) must equal "
                f"td_quantity ({self.td_quantity}) + yd_quantity ({self.yd_quantity})"
            )
        return self

    @model_validator(mode="after")
    def _default_entry_price(self) -> Position:
        """Default entry_price to avg_price if not explicitly set."""
        if self.entry_price is None:
            object.__setattr__(self, "entry_price", self.avg_price)
        return self

    def update_pnl(self, current_price: float, multiplier: float = 1.0) -> None:
        """Update unrealized P&L based on current market price.

        Args:
            current_price: Current market price for this contract
            multiplier: Contract multiplier (default 1.0 for stocks/crypto)

        Updates:
            self.unrealized_pnl with the calculated P&L
        """
        price_diff = current_price - self.avg_price
        direction_multiplier = 1.0 if self.direction == "LONG" else -1.0
        self.unrealized_pnl = price_diff * self.quantity * multiplier * direction_multiplier


class PhysicalAccount(BaseModel):
    """Physical trading account state.

    Maps to actual exchange account (1:1).
    Core low-level layer providing stable foundation.

    Design decisions:
    - available_cash is computed property (not stored) to ensure consistency
    - frozen_cash field reserved for limit order support (live trading)
    - MVP: Simple balance tracking
    - Post-MVP: Reconciliation with exchange API, multi-currency support

    Balance equation:
        balance = available_cash + frozen_margin + frozen_cash
    """

    # Account identification
    account_id: str = Field(default="default", description="Account identifier")

    # Core balance (MVP essential)
    balance: float = Field(..., description="Total account balance")
    frozen_margin: float = Field(default=0.0, ge=0, description="Margin locked in positions")
    frozen_cash: float = Field(
        default=0.0,
        ge=0,
        description="Cash frozen for pending orders (reserved for live trading)",
    )

    model_config = {"frozen": False}  # Mutable state

    @computed_field  # type: ignore[prop-decorator]
    @property
    def available_cash(self) -> float:
        """Available cash for trading.

        Computed as: balance - frozen_margin - frozen_cash

        Returns:
            Available cash amount
        """
        return self.balance - self.frozen_margin - self.frozen_cash

    def update_balance(self, amount: float) -> None:
        """Update account balance (deposit/withdrawal).

        Args:
            amount: Amount to add (positive) or remove (negative)
        """
        self.balance += amount

    def freeze_margin(self, amount: float) -> None:
        """Freeze margin for a new position.

        Args:
            amount: Margin amount to freeze (positive)

        Raises:
            ValueError: If insufficient available cash
        """
        if amount < 0:
            raise ValueError(f"Cannot freeze negative margin: {amount}")
        if self.available_cash < amount:
            raise ValueError(f"Insufficient available cash: {self.available_cash} < {amount}")
        self.frozen_margin += amount

    def release_margin(self, amount: float) -> None:
        """Release margin from a closed position.

        Args:
            amount: Margin amount to release (positive)

        Raises:
            ValueError: If amount exceeds frozen margin
        """
        if amount < 0:
            raise ValueError(f"Cannot release negative margin: {amount}")
        if amount > self.frozen_margin:
            raise ValueError(
                f"Cannot release more than frozen margin: {amount} > {self.frozen_margin}"
            )
        self.frozen_margin -= amount

    def freeze_cash_for_order(self, amount: float) -> None:
        """Freeze cash for a pending limit order.

        Reserved for live trading support (not used in MVP backtest).

        Args:
            amount: Cash amount to freeze

        Raises:
            ValueError: If insufficient available cash
        """
        if amount < 0:
            raise ValueError(f"Cannot freeze negative cash: {amount}")
        if self.available_cash < amount:
            raise ValueError(f"Insufficient available cash: {self.available_cash} < {amount}")
        self.frozen_cash += amount

    def release_cash_for_order(self, amount: float) -> None:
        """Release frozen cash from cancelled/filled order.

        Reserved for live trading support.

        Args:
            amount: Cash amount to release

        Raises:
            ValueError: If amount exceeds frozen cash
        """
        if amount < 0:
            raise ValueError(f"Cannot release negative cash: {amount}")
        if amount > self.frozen_cash:
            raise ValueError(f"Cannot release more than frozen cash: {amount} > {self.frozen_cash}")
        self.frozen_cash -= amount


def require_fixed_quantity(quantity: float | None) -> float:
    if quantity is None:
        raise ValueError("fixed quantity required")
    return quantity
