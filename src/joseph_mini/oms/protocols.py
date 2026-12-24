from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

from joseph_api.execution import (
    ExecutionReport,
    LogicalOrder,
    OrderBookSnapshot,
    OrderCommand,
    PhysicalOrder,
)

OWNER_ENTRY_POINT_GROUP = "joseph_oms.owners"
OWNER_FEATURES = frozenset({"stepping", "deadline-cancel", "bar", "tick"})
BATCH_OWNER_FEATURES = frozenset({"direct-quantity", "weight-target"})
ALGO_FEATURES = frozenset({"single-physical", "split", "gap-fill"})
LogicalOrderStatus = Literal["PENDING", "ACCEPTED", "PARTIAL", "FILLED", "CANCELLED", "REJECTED"]
PlanningTrigger = Literal["decision", "wakeup", "delta"]


@runtime_checkable
class CheckedSessionPort(Protocol):
    def submit(self, command: OrderCommand) -> None: ...

    def cancel(self, order_id: str) -> None: ...

    def reports(self) -> Iterator[ExecutionReport]: ...


@dataclass(frozen=True, slots=True)
class PlanningState:
    logical_order_id: str
    requested_quantity: float
    filled_quantity: float
    remaining_quantity: float
    in_flight_orders: tuple[PhysicalOrder, ...]
    admitted_reports: tuple[ExecutionReport, ...]


@dataclass(frozen=True, slots=True)
class PlanResult:
    orders: tuple[PhysicalOrder, ...] = ()
    next_wakeup: datetime | None = None


@runtime_checkable
class PlanningPort(Protocol):
    algo_id: str
    features: tuple[str, ...]
    owner_needs: tuple[str, ...]

    def plan(
        self,
        order: LogicalOrder,
        *,
        trigger: PlanningTrigger,
        at: datetime,
        state: PlanningState | None = None,
        remainder: float | None = None,
    ) -> PlanResult: ...


@dataclass(frozen=True, slots=True)
class PhysicalRefusal:
    order_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class AdmissionResult:
    admitted: tuple[PhysicalOrder, ...] = ()
    refused: tuple[PhysicalRefusal, ...] = ()


@dataclass(frozen=True, slots=True)
class OrderOwnerAction:
    trading_date: date
    timestamp: datetime
    order_id: str
    decision_id: str | None
    action: str
    reason: str
    required_margin: float | None = None
    available_margin: float | None = None


@dataclass(frozen=True, slots=True)
class RemainderRecord:
    logical_order_id: str
    physical_order_id: str
    ended_quantity: float
    chased_quantity: float
    abandoned_quantity: float
    reason: str


@dataclass(frozen=True, slots=True)
class LogicalOrderSummary:
    logical_order_id: str
    decision_id: str
    requested_quantity: float
    filled_quantity: float
    remaining_quantity: float
    in_flight_quantity: float
    average_fill_price: float | None
    status: LogicalOrderStatus
    terminal_reason: str | None
    physical_order_count: int


@dataclass(frozen=True, slots=True)
class OrderPlacement:
    order_id: str
    placed_at: datetime


@dataclass(frozen=True, slots=True)
class StepResult:
    actions: tuple[OrderOwnerAction, ...] = ()
    remainders: tuple[RemainderRecord, ...] = ()
    fills: tuple[ExecutionReport, ...] = ()
    snapshot: OrderBookSnapshot | None = None
    refused: tuple[PhysicalRefusal, ...] = ()
    placed: tuple[OrderPlacement, ...] = ()


@dataclass(frozen=True, slots=True)
class WeightTarget:
    opportunity_index: int
    symbol: str
    quantity: float
    managed_symbols: tuple[str, ...]
    trading_day: date | None = None


@dataclass(frozen=True, slots=True)
class WeightAdmission:
    opportunity_index: int
    admitted_quantity: float | None
    reason: str | None = None


@runtime_checkable
class WeightTargetOwner(Protocol):
    def admit_weight_targets(
        self, targets: tuple[WeightTarget, ...], *, marks: Mapping[str, float], at: datetime
    ) -> tuple[WeightAdmission, ...]: ...


@dataclass(frozen=True, slots=True)
class BatchPosition:
    symbol: str
    long_quantity: float
    short_quantity: float


@dataclass(frozen=True, slots=True)
class BatchContractEconomics:
    multiplier: float
    margin_rate_long: float
    margin_rate_short: float
    opening_fee_rate: float
    opening_fee_fixed_per_lot: float


@dataclass(frozen=True, slots=True)
class BatchAccountSnapshot:
    cash_balance: float
    positions: tuple[BatchPosition, ...]
    economics: Mapping[str, BatchContractEconomics]

    def __post_init__(self) -> None:
        object.__setattr__(self, "economics", MappingProxyType(dict(self.economics)))


@runtime_checkable
class BatchAccountView(Protocol):
    def snapshot(self, at: datetime) -> BatchAccountSnapshot: ...


@runtime_checkable
class OrderOwner(Protocol):
    owner_id: str
    features: tuple[str, ...]
    admitted_gateways: tuple[str, ...]

    def submit_logical(
        self, order: LogicalOrder, *, marks: Mapping[str, float], at: datetime
    ) -> AdmissionResult: ...

    def submit_physical(
        self, order: PhysicalOrder, *, marks: Mapping[str, float], at: datetime
    ) -> AdmissionResult: ...

    def cancel_order(self, order_id: str, *, reason: str, at: datetime) -> None: ...

    def step(
        self, *, at: datetime, marks: Mapping[str, float], window_end: bool = False
    ) -> StepResult: ...

    def snapshot(self) -> OrderBookSnapshot: ...

    def logical_status(self, logical_order_id: str) -> LogicalOrderSummary: ...

    def has_open_order(self, symbol: str) -> bool: ...

    def checkpoint(self) -> object: ...

    def restore(self, checkpoint: object) -> None: ...
