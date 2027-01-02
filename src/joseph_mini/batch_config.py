"""Configuration shared by the JSON and YAML batch entry points."""

import json
import os
import re
from collections.abc import Mapping
from contextvars import ContextVar
from datetime import date, datetime, time
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal, Self, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import joseph_exec
import joseph_trading_gw
import yaml
from joseph_api.enums import Exchange
from joseph_api.symbol_utils import extract_variety_and_date, validate_symbol_contract
from joseph_dal import (
    ManifestRef,
    UniverseItem,
    UniverseSymbolsConfig,
    is_selector,
    parse_selector,
    validate_admission_config,
    validate_capability_id,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    StringConstraints,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from joseph_mini.batch_tick_admission import (
    OmsAutoConfig,
    TickHostCapabilities,
    TickReplayConfig,
    reject_submicrosecond,
    validate_tick_admission,
)
from joseph_mini.capabilities import (
    EXECUTION_COSTS,
    EXECUTION_TERMS,
    FUTURE_BAR,
    FUTURE_CONTRACT_CATALOG,
    SPOT_BAR,
    TRADING_CALENDAR,
    plugin_declarations,
)
from joseph_mini.oms import (
    BATCH_OWNER_FEATURES,
    OrderOwnerError,
    SessionWindow,
    TimerReplayError,
    TimerSubscription,
    TradingSessions,
    discover_order_owners,
    open_order_owner,
    subscription_from_record,
    validate_compatibility,
)

DEFAULT_BAR_GATEWAY = "NaiveBarGateway"
PUBLIC_BAR_GATEWAY = "joseph_trading_gw_bar.BarGateway"
_DECLARED_CAPABILITIES: ContextVar[dict[str, Any] | None] = ContextVar(
    "joseph_mini_declared_capabilities", default=None
)


def _gateway_registration(name: str) -> str:
    if name != PUBLIC_BAR_GATEWAY:
        return name
    factory = joseph_trading_gw.discover_gateways().get(DEFAULT_BAR_GATEWAY)
    if (getattr(factory, "__module__", None), getattr(factory, "__name__", None)) != (
        "joseph_trading_gw_bar",
        "BarGateway",
    ):
        raise ConfigError("registered bar gateway does not match its public path")
    return DEFAULT_BAR_GATEWAY


Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", strict=True)]


def _speculative(value: Any) -> bool:
    return bool(value == "speculative")


def _unset(value: Any) -> bool:
    """Leave composed-only fields out of recorded configurations that never used them."""
    return value is None or value == []


def canonical_physical_product(symbol: Any) -> str | None:
    """Return the canonical product of a canonical physical contract, or None."""
    if not isinstance(symbol, str) or not symbol or symbol.strip() != symbol or is_selector(symbol):
        return None
    try:
        exchange, suffix = validate_symbol_contract(symbol)
    except ValueError:
        return None
    if exchange == Exchange.UNKNOWN or f"{exchange.value}.{suffix}" != symbol:
        return None
    try:
        variety, _ = extract_variety_and_date(suffix)
    except ValueError:
        return None
    return f"{exchange.value}.{variety}" if variety else None


def is_canonical_product_symbol(symbol: Any) -> bool:
    if not isinstance(symbol, str) or "." not in symbol or is_selector(symbol):
        return False
    try:
        exchange, suffix = validate_symbol_contract(symbol)
    except ValueError:
        return False
    if exchange == Exchange.UNKNOWN or f"{exchange.value}.{suffix}" != symbol:
        return False
    try:
        extract_variety_and_date(suffix)
    except ValueError:
        return True
    return False


ModuleName = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z_][A-Za-z_0-9]*(\.[A-Za-z_][A-Za-z_0-9]*)*$", strict=True),
]


FUTURES_COSTS_MIGRATION_ERROR = (
    "futures costs require execution-terms; migrate futures rate and directional margin to "
    "execution-terms (legacy replay: original lock SHA + original YAML)"
)
CONTRACT_OBSERVATION_MIGRATION_ERROR = (
    "contract-observation is retired in V2; use future-bar daily rows for Universe selection "
    "(legacy replay: original lock SHA + original YAML)"
)


class ConfigError(ValueError):
    """A configuration error whose message is safe to show at the command boundary."""


def open_configured_execution(config: Any) -> Any:
    try:
        return joseph_exec.open_execution(config.execution, **config.execution_params)
    except Exception:  # noqa: BLE001
        raise ConfigError(
            f"invalid execution parameters for algorithm {config.execution!r}"
        ) from None


class _ProbeSession:
    def submit(self, command: Any) -> None:
        raise RuntimeError("probe session cannot submit")

    def cancel(self, order_id: str) -> None:
        raise RuntimeError("probe session cannot cancel")

    def reports(self) -> Any:
        return iter(())


def validate_execution_config(
    config: Any,
    *,
    decision_timing: str | None = None,
    weights: bool = False,
    owners: Any = None,
    execution: Any = None,
) -> None:
    if owners is None:
        owners = discover_order_owners()
    algorithms = joseph_exec.discover_execution_algos()
    if not isinstance(config.order_owner, str) or config.order_owner not in owners:
        raise ConfigError("unknown order owner")
    if not isinstance(config.execution, str) or config.execution not in algorithms:
        raise ConfigError("unknown execution algorithm")
    if (
        not isinstance(config.gateway, str)
        or config.gateway not in joseph_trading_gw.discover_gateways()
    ):
        raise ConfigError("unknown gateway")
    required = config.required_execution_features
    execution_params = getattr(config, "execution_params", {})
    if not isinstance(execution_params, dict):
        raise ConfigError("invalid execution parameters: expected a mapping")
    for key in execution_params:
        if not isinstance(key, str):
            raise ConfigError("invalid execution parameters: keys must be strings")
        lowered = key.lower()
        if "capital" in lowered or "commission" in lowered or lowered == "fixed_per_lot":
            raise ConfigError(f"invalid execution parameters: {key!r} belongs to the portfolio")
    if not isinstance(required, (tuple, list)):
        raise ConfigError("invalid required execution features")
    seen: set[str] = set()
    for feature in required:
        if not isinstance(feature, str) or feature not in joseph_exec.ALGO_FEATURES:
            raise ConfigError(f"unknown required execution feature {feature!r}")
        if feature in seen:
            raise ConfigError(f"duplicate required execution feature {feature!r}")
        seen.add(feature)
    try:
        algo_factory = algorithms[config.execution]
        declared = getattr(algo_factory, "features", None)
        if execution is None:
            if declared is None or execution_params:
                execution = open_configured_execution(config)
            else:
                execution = SimpleNamespace(
                    algo_id=getattr(algo_factory, "algo_id", config.execution),
                    features=declared,
                    owner_needs=getattr(algo_factory, "owner_needs", ()),
                )
        joseph_exec.validate_declaration(cast(Any, execution))
        factory = owners[config.order_owner]
        features = getattr(factory, "features", None)
        gateways = getattr(factory, "admitted_gateways", None)
        batch_features = getattr(factory, "batch_features", ())
        if (
            type(batch_features) is not tuple
            or any(item not in BATCH_OWNER_FEATURES for item in batch_features)
            or len(set(batch_features)) != len(batch_features)
        ):
            raise ConfigError(f"order owner {config.order_owner!r} has invalid batch features")
        if features is None or gateways is None:
            owner = open_order_owner(config.order_owner, session=_ProbeSession(), planner=None)
        else:
            owner = cast(
                Any,
                SimpleNamespace(
                    owner_id=config.order_owner,
                    features=features,
                    admitted_gateways=gateways,
                    batch_features=getattr(factory, "batch_features", ()),
                ),
            )
        if batch_features != getattr(owner, "batch_features", ()):
            raise ConfigError(
                f"order owner {config.order_owner!r} batch features must be declared on its factory"
            )
        if batch_features:
            probe = (
                factory(session=_ProbeSession(), planner=None)
                if isinstance(owner, SimpleNamespace)
                else owner
            )
            if batch_features != getattr(probe, "batch_features", ()):
                raise ConfigError(
                    f"order owner {config.order_owner!r} batch features differ on its instance"
                )
            if "weight-target" in batch_features and not callable(
                getattr(probe, "admit_weight_targets", None)
            ):
                raise ConfigError(f"owner {config.order_owner!r} requires admit_weight_targets")
            if not callable(getattr(probe, "bind_batch_account", None)) or not callable(
                getattr(probe, "unbind_batch_account", None)
            ):
                raise ConfigError(
                    f"order owner {config.order_owner!r} batch binding requires "
                    "bind_batch_account and unbind_batch_account"
                )
        validate_compatibility(
            owner=owner,
            gateway_id=config.gateway,
            algo_id=execution.algo_id,
            algo_features=execution.features,
            algo_owner_needs=execution.owner_needs,
            required_features=tuple(required),
            decision_timing=decision_timing,
        )
        if not batch_features:
            # Legacy factories may wrap the built-in day-context owner.
            probe = factory
            if not isinstance(factory, type):
                probe = (
                    factory(session=_ProbeSession(), planner=None)
                    if isinstance(owner, SimpleNamespace)
                    else owner
                )
            if not callable(getattr(probe, "begin_day", None)):
                raise ConfigError(
                    f"joseph batch does not yet support account economics for order owner "
                    f"{config.order_owner!r}; use mini-reference or a batch-account owner"
                )
        if (weights or decision_timing is not None) and "weight-target" not in batch_features:
            reference = owners.get("mini-reference")
            if (
                batch_features
                or not isinstance(reference, type)
                or not issubclass(probe if isinstance(probe, type) else type(probe), reference)
            ):
                raise ConfigError(
                    f"order owner {config.order_owner!r} requires weight-target batch support"
                )
    except (joseph_exec.ExecutionError, OrderOwnerError) as exc:
        raise ConfigError(str(exc)) from None


class ComponentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    klass: Name
    params: dict[str, Any] = Field(default_factory=dict)


class SubscriptionConfig(BaseModel):
    """One declared input of a composed role: daily bars, the session clock or snapshots."""

    model_config = ConfigDict(extra="forbid")

    event: Literal["bar", "clock", "snapshot"]
    instruments: list[str] | None = None
    interval: str | None = None
    schedule: Literal["session_close", "month_last_close"] | None = None
    every_sessions: int | None = None
    once_when_ready: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def check_shape(self) -> Self:
        if self.event != "clock" and self.once_when_ready:
            raise ConfigError("once_when_ready belongs to a clock subscription")
        if self.event == "bar":
            if (
                self.instruments is None
                or self.interval != "1d"
                or self.schedule is not None
                or self.every_sessions is not None
            ):
                raise ConfigError("a bar subscription declares 1d bars for explicit instruments")
            _check_instruments(self.instruments, None, "bar subscription")
        elif self.event == "clock":
            monthly = self.schedule == "month_last_close"
            counted = type(self.every_sessions) is int and self.every_sessions >= 1
            if (
                self.instruments is not None
                or self.interval is not None
                or (self.schedule == "session_close") != counted
                or not (monthly or counted)
            ):
                raise ConfigError(
                    "a clock subscription declares session_close with every_sessions "
                    "or month_last_close alone"
                )
        elif (
            any(
                value is not None
                for value in (self.instruments, self.interval, self.every_sessions)
            )
            or self.schedule is not None
        ):
            raise ConfigError("a snapshot subscription declares no further fields")
        return self


def _check_instruments(values: list[str], universe: list[str] | None, label: str) -> None:
    if (
        not values
        or any(not v or v.strip() != v for v in values)
        or len(set(values)) != len(values)
    ):
        raise ConfigError(f"{label} requires unique nonempty instruments")
    if universe is not None and not set(values) <= set(universe):
        raise ConfigError(f"{label} names an instrument outside the universe")


class FactorConfig(ComponentConfig):
    inputs: list[Literal["adj_close"]] | None = Field(default=None, exclude_if=lambda v: v is None)
    # month_end samples the exchange calendar's complete month-end closes instead
    # of every session; the window length stays the factor's lookback.
    sampling: Literal["month_end"] | None = Field(default=None, exclude_if=_unset)

    @field_validator("inputs", mode="before")
    @classmethod
    def check_inputs(cls, value: Any) -> Any:
        if value != ["adj_close"]:
            raise ValueError("factor inputs must be [adj_close]")
        return value

    instruments: list[str] = Field(default_factory=list, exclude_if=_unset)
    subscriptions: list[SubscriptionConfig] = Field(default_factory=list, exclude_if=_unset)


class SignalGeneratorConfig(ComponentConfig):
    instruments: list[str] = Field(default_factory=list, exclude_if=_unset)
    factors: list[str] = Field(min_length=1, max_length=1)
    subscriptions: list[SubscriptionConfig] = Field(default_factory=list)


FUTURES_PORTFOLIOS = {"joseph_alpha.components.EqualWeight", "joseph_alpha.exposure.FixedBudget"}


class PortfolioConfig(ComponentConfig):
    subscriptions: list[SubscriptionConfig] = Field(default_factory=list, exclude_if=_unset)


class StrategySchedule(BaseModel):
    """Review cadence at session closes, expressed without transport subscriptions.

    `month_last_close` reviews at each complete month-end of the admitted exchange
    calendar; the final session of a calendar never closes a month.
    """

    model_config = ConfigDict(extra="forbid")

    at: Literal["trading_day_close", "month_last_close"]
    every_trading_days: int | None = Field(default=None, gt=0, strict=True)
    once_when_ready: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def check_cadence(self) -> Self:
        if (self.at == "month_last_close") != (self.every_trading_days is None):
            raise ConfigError(
                "trading_day_close requires every_trading_days; month_last_close takes none"
            )
        return self


class TimerRequirementConfig(BaseModel):
    """A completed bar a configured timer requires: one symbol at an ISO 8601 interval."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1)
    interval: str


class TimerConfig(BaseModel):
    """A timer declared for one strategy instance, with the fields of ``TimerSubscription``.

    Durations are ISO 8601 (``PT30M``, ``-PT5M``) and instants must be timezone-aware.
    ``replace: true`` replaces the strategy's timer with the same id in place.
    """

    model_config = ConfigDict(extra="forbid")

    id: Name
    kind: Literal["once", "periodic", "session_relative"]
    at: str | None = Field(default=None, exclude_if=_unset)
    every: str | None = Field(default=None, exclude_if=_unset)
    anchor: Literal["open", "close"] | None = Field(default=None, exclude_if=_unset)
    offset: str | None = Field(default=None, exclude_if=_unset)
    include_open: bool | None = Field(default=None, strict=True, exclude_if=_unset)
    include_close: bool = Field(default=True, strict=True)
    fire_in_breaks: bool = Field(default=False, strict=True)
    requires: list[TimerRequirementConfig] = Field(default_factory=list, exclude_if=_unset)
    on_missing_input: Literal["fail", "skip"] = "fail"
    expires_at: str | None = Field(default=None, exclude_if=_unset)
    scope: list[str] = Field(default_factory=list, exclude_if=_unset)
    replace: bool = Field(default=False, strict=True)

    @field_validator("at", "expires_at", mode="before")
    @classmethod
    def aware_instant(cls, value: Any) -> str | None:
        # YAML reads an unquoted ISO timestamp as a datetime.
        if value is None:
            return None
        if not isinstance(value, (str, datetime)):
            raise ConfigError("timer instants must be ISO 8601 strings")
        try:
            stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
        except ValueError as exc:
            raise ConfigError(f"timer instants must be ISO 8601: {exc}") from None
        if stamp.utcoffset() is None:
            raise ConfigError("timer instants must be timezone-aware")
        return stamp.isoformat()

    def subscription(self) -> TimerSubscription:
        values = self.model_dump(exclude={"replace"})
        try:
            return subscription_from_record(values)
        except TimerReplayError as exc:
            raise ConfigError(f"invalid timer {self.id}: {exc}") from None

    @model_validator(mode="after")
    def check_subscription(self) -> Self:
        self.subscription()
        return self


class StrategyConfig(ComponentConfig):
    portfolio: str = Field(min_length=1)
    accounts: list[str] = Field(min_length=1)
    signals: list[str] = Field(default_factory=list, exclude_if=_unset)
    # Read-only columns of a consumed signal, by signal ID. They widen the data
    # demand and the snapshot handed to the strategy, never its trading scope.
    auxiliary_signals: dict[Name, Annotated[list[Name], Field(min_length=1)]] | None = Field(
        default=None, exclude_if=_unset
    )
    schedule: StrategySchedule | None = Field(default=None, exclude_if=_unset)
    instruments: list[str] = Field(default_factory=list, exclude_if=_unset)
    subscriptions: list[SubscriptionConfig] = Field(default_factory=list, exclude_if=_unset)
    prepare_coverage: list[str] = Field(default_factory=list, exclude_if=_unset)
    timers: list[TimerConfig] = Field(default_factory=list, exclude_if=_unset)

    @field_validator("timers")
    @classmethod
    def unique_timers(cls, value: list[TimerConfig]) -> list[TimerConfig]:
        names = [item.id for item in value]
        if duplicate := next((n for n in names if names.count(n) > 1), None):
            raise ConfigError(f"duplicate configured timer id {duplicate}")
        return value

    @field_validator("prepare_coverage")
    @classmethod
    def check_prepare_coverage(cls, value: list[str]) -> list[str]:
        if any(canonical_physical_product(item) is None for item in value):
            raise ConfigError("prepare_coverage requires canonical physical contract symbols")
        return sorted(set(value))

    def clock_subscription(self) -> SubscriptionConfig:
        if self.schedule is not None:
            return SubscriptionConfig(
                event="clock",
                schedule=(
                    "month_last_close"
                    if self.schedule.at == "month_last_close"
                    else "session_close"
                ),
                every_sessions=self.schedule.every_trading_days,
                once_when_ready=self.schedule.once_when_ready,
            )
        return next(sub for sub in self.subscriptions if sub.event == "clock")

    @property
    def account(self) -> str:
        return self.accounts[0]

    @field_validator("accounts")
    @classmethod
    def unique_accounts(cls, value: list[str]) -> list[str]:
        if any(not item or item.strip() != item for item in value) or len(set(value)) != len(value):
            raise ValueError("invalid or duplicate strategy account reference")
        return value

    @field_validator("portfolio", mode="before")
    @classmethod
    def reject_inline(cls, value: Any) -> Any:
        if not isinstance(value, str):
            raise ConfigError("strategy portfolio must reference portfolios[].id")
        return value

    @field_validator("params")
    @classmethod
    def reject_money(cls, value: dict[str, Any]) -> dict[str, Any]:
        if "product" in value:
            raise ConfigError("product is no longer supported; use primary_instrument")
        if any(
            "capital" in key.lower()
            or "commission" in key.lower()
            or key.lower() == "fixed_per_lot"
            for key in value
        ):
            raise ConfigError(
                "capital and fees belong in accounts[].initial_capital and trading_gateway.params"
            )
        return value


class AccountConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    initial_capital: float = Field(ge=0, strict=True)
    fractional_diagnostic: bool = Field(default=False, strict=True)
    margin_class: Literal["speculative", "hedging"] = Field(
        default="speculative", exclude_if=_speculative
    )
    leverage_limit: float | None = Field(default=None, gt=0, strict=True)
    lot_size: int | None = Field(default=None, gt=0, strict=True, exclude_if=_unset)
    resize_cash_buys: bool = Field(default=True, strict=True, exclude_if=lambda v: v is True)
    funding_policy: Literal["sell_and_buy", "sell_then_buy"] | None = Field(
        default=None, exclude_if=_unset
    )
    kind: Literal["virtual", "physical"] = "virtual"

    @model_validator(mode="before")
    @classmethod
    def reject_commission(cls, value: Any) -> Any:
        if (
            isinstance(value, dict)
            and "funding_policy" in value
            and value["funding_policy"] is None
        ):
            raise ConfigError("account funding_policy must be sell_and_buy or sell_then_buy")
        if isinstance(value, dict) and "commission" in value:
            raise ConfigError(
                "account commission is no longer supported; use trading_gateway.params or DAL execution-costs"
            )
        return value


class GatewayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    _effective: dict[str, Any] = PrivateAttr(default_factory=dict)
    klass: str = DEFAULT_BAR_GATEWAY
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def effective(self) -> dict[str, Any]:
        return self._effective.copy()

    _capacity_mode: bool | None = PrivateAttr(default=None)

    def record_execution(self, capacity: bool, effective: dict[str, Any]) -> None:
        """One run record cannot represent both opening and ordinary feeds."""
        if self._capacity_mode is not None and (
            capacity != self._capacity_mode or (capacity and effective != self._effective)
        ):
            raise ConfigError("mixed opening execution bindings require separate runs")
        self._capacity_mode = capacity
        if capacity:
            self._effective = effective.copy()

    def validate_pricing(self) -> None:
        self._capacity_mode = None
        if (
            self.params.get("bar_class") == "opening_point"
            or "accepts_opening_capacity" in self.params
        ):
            raise ConfigError("opening execution is established by the host")
        try:
            self._effective = joseph_trading_gw.validate_gateway_params(
                _gateway_registration(self.klass), self.params
            )
        except Exception:  # noqa: BLE001 - untrusted plugin boundary
            # Plugin exceptions can contain private configuration values.
            raise ConfigError("invalid trading_gateway.params") from None

    @model_validator(mode="before")
    @classmethod
    def reject_nested_costs(cls, value: Any) -> Any:
        if isinstance(value, dict) and "execution_costs" in value:
            raise ConfigError("move execution_costs into trading_gateway.params")
        return value


def _check_universe_filters(filters: dict[str, dict[str, Any]]) -> None:
    for options in filters.values():
        for key in (
            "min_volume",
            "min_open_interest",
            "min_days_before_expiry",
            "min_sessions_before_expiry",
        ):
            if (
                key == "min_sessions_before_expiry"
                and key in options
                and type(options[key]) is not int
            ):
                raise ValueError("min_sessions_before_expiry must be a non-negative integer")
            if key in options and (
                type(options[key]) not in (int, float)
                or options[key] < 0
                or (type(options[key]) is float and not isfinite(options[key]))
            ):
                raise ValueError(f"{key} must be a non-negative number")


class UniverseConfig(BaseModel):
    """Explicitly activated Universe plugins and their filter options."""

    model_config = ConfigDict(extra="forbid")

    plugins: list[Name] = Field(min_length=1)
    filters: dict[Name, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_plugins(self) -> Self:
        if len(self.plugins) != len(set(self.plugins)):
            raise ValueError("duplicate Universe plugin activation")
        if self.filters.keys() - set(self.plugins):
            raise ValueError("filters require an activated Universe plugin")
        _check_universe_filters(self.filters)
        return self


class CorporateActionsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)

    @field_validator("source")
    @classmethod
    def canonical_source(cls, value: str) -> str:
        canonical = validate_capability_id(value)
        if canonical != SPOT_BAR:
            raise ValueError(f"corporate actions require {SPOT_BAR}")
        return canonical


class ManifestConfig(BaseModel):
    """A local bundle authenticated by a separately configured byte digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    path: Path
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$", strict=True)]

    def reference(self) -> ManifestRef:
        return ManifestRef(path=self.path, sha256=self.sha256)

    @model_validator(mode="before")
    @classmethod
    def check_path(cls, data: Any) -> Any:
        if isinstance(data, dict) and not str(data.get("path", "")).strip():
            raise ConfigError("dal.manifest requires a nonempty path")
        return data


class ResearchInputsConfig(BaseModel):
    """Caller declaration bound to one fixed input bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    scope: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    manifest_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$", strict=True)]

    def warning(self) -> dict[str, Any]:
        return {"code": "research_inputs_low_quality", "quality": "low", **self.model_dump()}


class DalConfig(BaseModel):
    memory_future_bars: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    model_config = ConfigDict(extra="forbid")

    manifest: ManifestConfig | None = Field(default=None, exclude_if=lambda v: v is None)
    research_inputs: ResearchInputsConfig | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    research_settlement: ManifestConfig | None = Field(default=None, exclude_if=lambda v: v is None)
    research_futures_catalog: bool = Field(default=False, strict=True, exclude_if=lambda v: not v)
    sources: dict[Name, Annotated[list[Name], Field(min_length=1)]] = Field(min_length=1)
    future_bar_roles: dict[str, Name] | None = Field(default=None, exclude_if=lambda v: v is None)
    cache_dir: Path | None = None
    corporate_actions: CorporateActionsConfig | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    revisions: dict[Name, Annotated[list[Path], Field(min_length=1)]] = Field(default_factory=dict)
    replay_manifests: dict[Name, Path] = Field(default_factory=dict)
    expected_records: dict[Name, Path] = Field(default_factory=dict)
    providers: dict[Name, dict[str, Any]] = Field(default_factory=dict, exclude_if=lambda v: not v)

    @model_validator(mode="before")
    @classmethod
    def reject_removed_memory(cls, data: Any) -> Any:
        if isinstance(data, dict) and "memory" in data:
            raise ConfigError("dal.memory was removed; move dal.memory.providers to dal.providers")
        return data

    @model_validator(mode="after")
    def check_sources(self) -> Self:
        if self.future_bar_roles is not None:
            roles = self.future_bar_roles
            if set(roles) != {"decision", "execution"} or roles["decision"] == roles["execution"]:
                raise ConfigError(
                    "future-bar roles require distinct decision and execution sources"
                )
            configured = self.sources.get(FUTURE_BAR, [])
            if len(configured) != 2 or set(configured) != set(roles.values()):
                raise ConfigError("future-bar roles must uniquely match configured sources")
            if (
                self.manifest is not None
                or self.revisions
                or self.replay_manifests
                or self.expected_records
            ):
                raise ConfigError("dual-source future-bar pins require role-bound manifests")
        if self.research_settlement is not None and (
            self.research_inputs is None or self.manifest is None or FUTURE_BAR not in self.sources
        ):
            raise ConfigError(
                "dal.research_settlement requires a research input manifest with future-bar"
            )
        if self.research_futures_catalog and (
            self.manifest is None or self.research_inputs is None
        ):
            raise ConfigError(
                "dal.research_futures_catalog requires a bound research input manifest"
            )
        if self.research_inputs is not None and (
            self.manifest is None
            or self.research_inputs.manifest_sha256.lower() != self.manifest.sha256.lower()
        ):
            raise ConfigError("dal.research_inputs requires matching dal.manifest sha256")
        if "contract-observation" in self.sources:
            raise ConfigError(CONTRACT_OBSERVATION_MIGRATION_ERROR)
        if (
            EXECUTION_COSTS in self.sources
            and EXECUTION_TERMS not in self.sources
            and (
                FUTURE_CONTRACT_CATALOG in self.sources
                or (FUTURE_BAR in self.sources and SPOT_BAR not in self.sources)
            )
        ):
            raise ConfigError(FUTURES_COSTS_MIGRATION_ERROR)
        if self.manifest is not None and self.corporate_actions is not None:
            raise ConfigError("dal.manifest cannot be combined with legacy corporate actions")
        if self.manifest is not None and any(
            (self.revisions, self.expected_records, self.replay_manifests)
        ):
            raise ConfigError("dal.manifest cannot be combined with other fixed inputs")
        declared = _DECLARED_CAPABILITIES.get()
        try:
            validate_admission_config(
                sources=self.sources,
                manifest=self.manifest.reference() if self.manifest else None,
                revisions=self.revisions,
                replay_manifests=self.replay_manifests,
                expected_records=self.expected_records,
                cache_dir=self.cache_dir,
                corporate_actions=self.corporate_actions is not None,
                declared=declared,
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        selected = {name for names in self.sources.values() for name in names}
        for name, settings in self.providers.items():
            if name not in selected:
                raise ConfigError(f"dal.providers.{name} is not a configured source")
            if "cache" in settings and type(settings["cache"]) is not bool:
                raise ConfigError(f"dal.providers.{name}.cache must be a boolean")
        return self


WallClock = Annotated[str, StringConstraints(pattern=r"^[0-2][0-9]:[0-5][0-9]$", strict=True)]


class SessionWindowConfig(BaseModel):
    """One continuous trading window, as quoted ``HH:MM`` exchange-local wall times."""

    model_config = ConfigDict(extra="forbid")

    start: WallClock
    end: WallClock
    previous_evening: bool = Field(default=False, strict=True)


class TradingSessionsConfig(BaseModel):
    """Session template used by timer subscriptions on every admitted trading day."""

    model_config = ConfigDict(extra="forbid")

    timezone: str
    windows: list[SessionWindowConfig] = Field(min_length=1)

    def template(self) -> TradingSessions:
        try:
            return TradingSessions(
                self.timezone,
                tuple(
                    SessionWindow(
                        time.fromisoformat(item.start),
                        time.fromisoformat(item.end),
                        item.previous_evening,
                    )
                    for item in self.windows
                ),
            )
        except (TimerReplayError, ValueError, ZoneInfoNotFoundError) as exc:
            raise ConfigError(f"invalid trading_sessions: {exc}") from None

    @model_validator(mode="after")
    def check_template(self) -> Self:
        self.template()
        return self


def tick_universe_selector(config: Any) -> str | None:
    """Read the single selector declared for a Tick host."""
    profile = config.tick_replay
    universe = config.universe
    if profile is None or universe is None:
        return None
    if not isinstance(universe, UniverseSymbolsConfig):
        raise ConfigError("tick Universe requires a symbols declaration")
    symbols = tuple(item.symbol for item in universe.symbols)
    if profile.contracts and any(map(is_selector, symbols)):
        raise ConfigError("tick Universe selector conflicts with explicit tick_replay.contracts")
    if len(symbols) != 1 or not is_selector(symbols[0]):
        raise ConfigError("tick Universe requires one futures selector")
    if universe_filter_plugins(config) != ["futures"]:
        raise ConfigError("tick Universe requires the built-in futures filter")
    return symbols[0]


def validate_tick_selection(config: Any) -> None:
    """Validate fixed or selector Tick declarations without admitting any data."""
    profile = config.tick_replay
    checked_id = config.checked_gateway_id
    auto = getattr(config, "oms_auto", None)
    if auto is not None and profile is None:
        raise ConfigError("automatic offsets require checked tick replay")
    if profile is None:
        if checked_id is not None:
            raise ConfigError("checked gateway requires tick replay")
        return
    selector = tick_universe_selector(config)
    if selector is None and not profile.contracts:
        raise ConfigError("tick replay requires explicit physical contracts")
    if selector is not None:
        if any((profile.revision, profile.terms_file, profile.terms_sha256, profile.fee_revision)):
            raise ConfigError("tick Universe cannot declare a fixed tick revision or terms")
        if any(
            name in strategy.params
            for strategy in config.strategies
            for name in ("symbol", "primary_instrument", "additional_instruments", "products")
        ) or any(
            isinstance(strategy.params.get("rule_params"), Mapping)
            and "symbol" in strategy.params["rule_params"]
            for strategy in config.strategies
        ):
            raise ConfigError("tick Universe strategy cannot declare a physical contract")
    if (
        type(checked_id) is not str
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", checked_id) is None
    ):
        raise ConfigError("tick replay requires an explicit checked gateway id")
    if checked_id != config.trading_gateway.klass:
        raise ConfigError("checked gateway id must match the selected gateway")
    try:
        from datetime import timedelta

        profile = TickReplayConfig.model_validate(profile.model_dump())
        if selector is None and (
            profile.revision is None
            or profile.window_start is None
            or profile.window_end is None
            or profile.terms_file is None
            or profile.terms_sha256 is None
            or profile.fee_revision is None
        ):
            # A legacy or incomplete Tick profile has no host binding.
            validate_tick_admission(profile, TickHostCapabilities())
        if (
            profile.mode != "tick"
            or profile.resolution not in ("microsecond", "nanosecond")
            or profile.policy not in ("current_book", "next_fresh_tick")
            or profile.window_start is None
            or profile.window_end is None
            or profile.window_start.utcoffset() != timedelta(0)
            or profile.window_end.utcoffset() != timedelta(0)
            or profile.window_start > profile.window_end
            or any(canonical_physical_product(c) is None for c in profile.contracts)
            or len(set(profile.contracts)) != len(profile.contracts)
        ):
            raise ValueError("invalid tick replay scope or window")
    except (TypeError, ValueError, AttributeError) as exc:
        raise ConfigError(str(exc)) from None


class BatchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plugins: list[ModuleName] = Field(default_factory=list)
    start: date | None = None
    end: date | None = None
    tick_replay: TickReplayConfig | None = Field(default=None, exclude_if=_unset)
    checked_gateway_id: Name | None = Field(default=None, exclude_if=_unset)
    oms_auto: OmsAutoConfig | None = Field(default=None, exclude_if=_unset)
    decision_path: Literal["composed"] | None = Field(default=None, exclude_if=_unset)
    mode: Literal["event", "hybrid"] | None = Field(default=None, exclude_if=_unset)
    timezone: str | None = Field(default=None, exclude_if=_unset)
    verify_clock_grid: bool = Field(default=True, strict=True, exclude_if=lambda v: v is True)
    portfolios: list[PortfolioConfig] = Field(min_length=1)
    factors: list[FactorConfig] = Field(default_factory=list)
    signal_generators: list[SignalGeneratorConfig] = Field(default_factory=list, exclude_if=_unset)
    accounts: list[AccountConfig] = Field(min_length=1)
    strategies: list[StrategyConfig] = Field(min_length=1)
    dal: DalConfig
    universe: UniverseSymbolsConfig | UniverseConfig | list[UniverseItem] | None = None
    trading_gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    execution: str = "immediate"
    execution_params: dict[str, Any] = Field(default_factory=dict)
    order_owner: str = "mini-reference"
    required_execution_features: tuple[str, ...] = ()
    close_confirmation_cutoffs: dict[date, datetime] | None = Field(default=None, exclude_if=_unset)
    decision_cutoffs: dict[date, datetime] | None = Field(default=None, exclude_if=_unset)
    settlement_cutoffs: dict[date, datetime] | None = None
    session_close: dict[date, datetime] | None = None
    trading_sessions: TradingSessionsConfig | None = Field(default=None, exclude_if=_unset)

    @model_serializer(mode="wrap")
    def serialize_tick_defaults(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, Any]:
        """Preserve which unsupported Tick settings were actually supplied."""
        data = cast(dict[str, Any], handler(self))
        if self.tick_replay is not None:
            names = (
                "execution",
                "settlement_cutoffs",
                "decision_cutoffs",
                "close_confirmation_cutoffs",
                "session_close",
            )
            for name in names:
                if name not in self.model_fields_set:
                    data.pop(name, None)
                elif (
                    name in ("decision_cutoffs", "close_confirmation_cutoffs")
                    and name not in data
                    and not info.exclude_none
                    and not info.exclude_defaults
                    and (info.exclude is None or name not in info.exclude)
                    and (info.include is None or name in info.include)
                ):
                    data[name] = None
        return data

    @property
    def gateway(self) -> str:
        return _gateway_registration(self.trading_gateway.klass)

    @property
    def filters(self) -> UniverseSymbolsConfig | UniverseConfig | None:
        if isinstance(self.universe, (UniverseSymbolsConfig, UniverseConfig)):
            return self.universe
        return None

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_shape(cls, value: Any) -> Any:
        if isinstance(value, dict):
            cutoffs = value.get("decision_cutoffs")
            if value.get("tick_replay") is not None and isinstance(cutoffs, Mapping):
                for stamp in cutoffs.values():
                    reject_submicrosecond(stamp)
            for key, replacement in (
                ("portfolio", "portfolios and accounts"),
                ("account", "accounts"),
                ("gateway", "trading_gateway.klass"),
                ("execution_costs", "trading_gateway.params"),
                ("batch", "one batch configuration without batch.mode"),
                ("batch.mode", "one batch configuration without batch.mode"),
            ):
                if key in value:
                    raise ConfigError(f"unsupported {key}, use {replacement}")
        return value

    @model_validator(mode="wrap")
    @classmethod
    def declare_plugins(cls, data: Any, handler: Any) -> Self:
        raw = data.get("plugins") if isinstance(data, Mapping) else None
        names = [name for name in raw if isinstance(name, str)] if isinstance(raw, list) else []
        declared = plugin_declarations(names)
        token = _DECLARED_CAPABILITIES.set(declared)
        try:
            return cast(Self, handler(data))
        finally:
            _DECLARED_CAPABILITIES.reset(token)

    @field_validator(
        "close_confirmation_cutoffs", "decision_cutoffs", "settlement_cutoffs", "session_close"
    )
    @classmethod
    def check_settlement_cutoffs(
        cls, value: dict[date, datetime] | None
    ) -> dict[date, datetime] | None:
        if value is not None and any(stamp.utcoffset() is None for stamp in value.values()):
            raise ValueError(
                "decision and settlement cutoffs and session closes must be timezone-aware"
            )
        return value

    @field_validator("start", "end", mode="before")
    @classmethod
    def check_date_format(cls, value: object) -> date | None:
        if value is None or type(value) is date:
            return value
        if isinstance(value, str):
            parsed = date.fromisoformat(value)
            if parsed.isoformat() == value:
                return parsed
        raise ValueError("expected a date in YYYY-MM-DD format")

    @model_validator(mode="after")
    def check_window(self) -> Self:
        validate_tick_selection(self)
        for name, items in (
            ("strategy", self.strategies),
            ("account", self.accounts),
            ("portfolio", self.portfolios),
            ("factor", self.factors),
            ("signal generator", self.signal_generators),
        ):
            ids = [item.id for item in items]
            if len(set(ids)) != len(ids) or any(not item or item.strip() != item for item in ids):
                raise ConfigError(f"duplicate or invalid {name} ID")
        if self.decision_path is None:
            self.check_legacy_extension()
        else:
            self.check_composed()
        accounts = {a.id for a in self.accounts}
        portfolios = {p.id for p in self.portfolios}
        for strategy in self.strategies:
            if strategy.portfolio not in portfolios:
                raise ConfigError("unknown strategy portfolio reference")
            if any(account not in accounts for account in strategy.accounts):
                raise ConfigError("each strategy must reference a declared account")
            if len(strategy.accounts) > 1:
                raise NotImplementedError("multiple accounts per strategy are not implemented")
        for portfolio in self.portfolios:
            if any(
                "capital" in k.lower()
                or "commission" in k.lower()
                or k.lower() in {"fixed_per_lot", "slippage_bp"}
                for k in portfolio.params
            ):
                raise ConfigError(
                    "put capital in accounts[].initial_capital and fees in trading_gateway.params"
                )
        if self.gateway not in joseph_trading_gw.discover_gateways():
            raise ConfigError("unknown gateway")
        if isinstance(self.universe, list):
            if (
                not self.dal.sources.get(SPOT_BAR)
                or not self.dal.sources.get(TRADING_CALENDAR)
                or not (
                    self.dal.sources.get(EXECUTION_COSTS)
                    or (
                        self.gateway == DEFAULT_BAR_GATEWAY
                        and "commission_bp" in self.trading_gateway.params
                    )
                )
            ):
                raise ConfigError(
                    f"universe list requires {SPOT_BAR}, {TRADING_CALENDAR} and "
                    f"{EXECUTION_COSTS} or an explicit commission_bp"
                )
            symbols = [item.symbol for item in self.universe]
            if (
                not symbols
                or len(set(symbols)) != len(symbols)
                or any(not s.strip() for s in symbols)
            ):
                raise ConfigError("empty or duplicate universe symbol")
            if any(a.fractional_diagnostic for a in self.accounts):
                raise ConfigError("daily securities accounts do not support fractional_diagnostic")
            if any(a.leverage_limit is not None for a in self.accounts):
                raise ConfigError("daily securities accounts do not support leverage_limit")
            if any(a.initial_capital <= 0 for a in self.accounts):
                raise ConfigError("daily securities accounts require positive capital")
        for strategy in self.strategies:
            if not valid_instance_id(strategy.id):
                raise ConfigError("invalid strategy ID for result directory")
        policies = {p.id: p.klass for p in self.portfolios}
        if self.decision_path is None and any(
            (
                set(p.params) - {"gross", "conflict"}
                if p.klass in FUTURES_PORTFOLIOS
                else p.klass not in ("EqualNotional", "ActiveEqualNotional") or p.params
            )
            for p in self.portfolios
        ):
            raise ConfigError("unknown futures allocation or unexpected portfolio parameters")
        for account in accounts:
            if (
                self.decision_path is None
                and any(p.klass in FUTURES_PORTFOLIOS for p in self.portfolios)
                and (
                    len({s.portfolio for s in self.strategies if s.account == account}) != 1
                    or any(
                        p.klass not in FUTURES_PORTFOLIOS or not valid_instance_id(p.id)
                        for p in self.portfolios
                    )
                    or self.factors
                )
            ):
                raise ConfigError("expected one synchronous futures portfolio per account")
            if len({policies[s.portfolio] for s in self.strategies if s.account == account}) > 1:
                raise ConfigError("an account must use a single allocation policy")
        validate_execution_config(self)
        if (
            self.tick_replay is None
            and self.order_owner != "mini-reference"
            and any(
                not a.fractional_diagnostic or a.leverage_limit is not None for a in self.accounts
            )
        ):
            raise ConfigError("whole-lot sizing and leverage require the reference owner")
        self.trading_gateway.validate_pricing()
        self.validate_routes()
        if len(self.plugins) != len(set(self.plugins)):
            raise ValueError("plugins contains a duplicate module name")
        for strategy in self.strategies:
            if isinstance(self.universe, UniverseSymbolsConfig):
                repeated = sorted(
                    key
                    for key in ("primary_instrument", "additional_instruments", "products")
                    if key in strategy.params
                )
                if repeated:
                    raise ConfigError(
                        "universe.symbols supplies instruments; remove strategy params "
                        + ", ".join(repeated)
                    )
            primary = strategy.params.get("primary_instrument")
            additional = strategy.params.get("additional_instruments", ())
            if not isinstance(additional, (tuple, list)) or any(
                not isinstance(item, str) or not item or item.strip() != item for item in additional
            ):
                raise ValueError("additional_instruments must be a sequence of instruments")
            names = ([primary] if isinstance(primary, str) else []) + list(additional)
            if len(names) != len(set(names)):
                raise ValueError("instrument declarations must be unique")
            if self.universe is None and any(is_selector(value) for value in names):
                raise ValueError("selector requires an activated Universe plugin")
        if self.start is None or self.end is None:
            raise ValueError("start and end dates are required")
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        return self

    def check_legacy_extension(self) -> None:
        """Keep composed roles out of the ordinary path instead of accepting and ignoring them."""
        if self.model_fields_set & {"decision_path", "mode", "timezone", "signal_generators"}:
            raise ConfigError("signal generators, mode and timezone require decision_path")
        if any("lot_size" in account.model_fields_set for account in self.accounts):
            raise ConfigError("account lot_size requires decision_path")
        for strategy in self.strategies:
            if strategy.model_fields_set & {
                "signals",
                "instruments",
                "subscriptions",
                "schedule",
                "auxiliary_signals",
            }:
                raise ConfigError(
                    "strategy signals, instruments and subscriptions need decision_path"
                )
        for factor in self.factors:
            if factor.model_fields_set & {"instruments", "subscriptions", "inputs", "sampling"}:
                raise ConfigError("factor instruments and subscriptions require decision_path")
        if any("subscriptions" in portfolio.model_fields_set for portfolio in self.portfolios):
            raise ConfigError("portfolio subscriptions require decision_path")

    def check_composed(self) -> None:
        """Bind each composed role to declared references before any plugin or data loads."""
        if self.mode != "event":
            raise NotImplementedError("only the Event composed mode is implemented")
        if not isinstance(self.universe, list):
            raise ConfigError("composed decisions require an explicit daily universe")
        if self.timezone is None:
            raise ConfigError("composed decisions require a timezone")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise ConfigError("composed timezone is unknown") from None
        universe = [item.symbol for item in self.universe]
        factors = {factor.id: factor for factor in self.factors}
        signals = {signal.id: signal for signal in self.signal_generators}
        for components in (self.factors, self.signal_generators, self.strategies):
            for component in components:
                if "instruments" not in component.model_fields_set:
                    component.instruments = list(universe)
        for factor in self.factors:
            _check_instruments(factor.instruments, universe, f"factor {factor.id}")
            if any(
                sub.event != "bar" or not set(sub.instruments or ()) <= set(factor.instruments)
                for sub in factor.subscriptions
            ):
                raise ConfigError(f"factor {factor.id} subscribes outside its instruments")
        for signal in self.signal_generators:
            _check_instruments(signal.instruments, universe, f"signal generator {signal.id}")
            if signal.factors[0] not in factors:
                raise ConfigError("unknown signal generator factor reference")
            if not set(signal.instruments) <= set(factors[signal.factors[0]].instruments):
                raise ConfigError("signal generator instruments exceed their factor")
            if any(
                sub.event != "bar" or not set(sub.instruments or ()) <= set(signal.instruments)
                for sub in signal.subscriptions
            ):
                raise ConfigError(
                    f"signal generator {signal.id} subscribes outside its instruments"
                )
        portfolios: dict[str, str] = {}
        owners: dict[str, str] = {}
        accounts = {account.id: account for account in self.accounts}
        for strategy in self.strategies:
            if len(strategy.signals) > 1:
                raise ConfigError("a composed strategy consumes at most one signal")
            if strategy.signals and strategy.signals[0] not in signals:
                raise ConfigError("unknown strategy signal reference")
            if len(strategy.accounts) != 1:
                raise ConfigError("a composed strategy binds exactly one account")
            if strategy.accounts[0] not in accounts:
                raise ConfigError("each strategy must reference a declared account")
            if accounts[strategy.accounts[0]].lot_size is None:
                raise ConfigError("a composed strategy requires an account lot_size")
            _check_instruments(strategy.instruments, universe, f"strategy {strategy.id}")
            if strategy.signals and not set(strategy.instruments) <= set(
                signals[strategy.signals[0]].instruments
            ):
                raise ConfigError("the signal does not cover the strategy instruments")
            if strategy.auxiliary_signals is not None and not strategy.auxiliary_signals:
                raise ConfigError("auxiliary_signals must declare at least one column")
            auxiliary: set[str] = set()
            for signal_id, columns in (strategy.auxiliary_signals or {}).items():
                if signal_id not in strategy.signals:
                    raise ConfigError("auxiliary signals must name a signal the strategy consumes")
                _check_instruments(
                    columns, universe, f"auxiliary signals of strategy {strategy.id}"
                )
                if not set(columns) <= set(signals[signal_id].instruments):
                    raise ConfigError("the signal does not cover a declared auxiliary instrument")
                auxiliary.update(columns)
            if auxiliary & set(strategy.instruments):
                raise ConfigError("an auxiliary instrument cannot also be a trading target")
            clocks = [sub for sub in strategy.subscriptions if sub.event == "clock"]
            if strategy.schedule is not None:
                if "subscriptions" in strategy.model_fields_set:
                    raise ConfigError("strategy schedule conflicts with subscriptions")
            elif len(strategy.subscriptions) != 1 or len(clocks) != 1:
                raise ConfigError("a composed strategy declares exactly one clock")
            if portfolios.setdefault(strategy.portfolio, strategy.id) != strategy.id:
                raise NotImplementedError(
                    "several strategies on one composed portfolio are not implemented"
                )
            if owners.setdefault(strategy.accounts[0], strategy.id) != strategy.id:
                raise NotImplementedError(
                    "several composed strategies on one account are not implemented"
                )
        if any(
            len(portfolio.subscriptions) > 1
            or any(sub.event != "snapshot" for sub in portfolio.subscriptions)
            for portfolio in self.portfolios
        ):
            raise ConfigError("a portfolio subscribes only to snapshots")

    def validate_routes(self) -> dict[str, str]:
        """Bind each physical account to its own local simulator, never a broker."""
        physical = {a.id for a in self.accounts if a.kind == "physical"}
        if any(a.id in physical and a.fractional_diagnostic for a in self.accounts):
            raise ConfigError("fractional_diagnostic is restricted to virtual accounts")
        keys = {a.id: f"virtual:{a.id}" for a in self.accounts}
        if not physical:
            return keys
        try:
            routes = json.loads(
                os.environ.get("JOSEPH_MINI_SIMULATED_ROUTES", "{}"),
                object_pairs_hook=_unique_pairs,
            )
            if not isinstance(routes, dict):
                raise TypeError
            assigned = [routes[key] for key in physical]
            if any(
                not isinstance(r, str) or not r.strip() or r.strip() != r for r in assigned
            ) or len(set(assigned)) != len(assigned):
                raise ValueError
        except (KeyError, ValueError, TypeError):
            raise ConfigError("physical accounts require unique simulated routes") from None
        keys.update({key: f"physical:{routes[key]}" for key in physical})
        return keys


def universe_filter_plugins(config: BatchConfig) -> list[str] | None:
    filters = config.filters
    if filters is None:
        return None
    names = list(filters.plugins)
    if (
        isinstance(config.universe, UniverseSymbolsConfig)
        and (
            "futures" in config.universe.filters
            or any(is_selector(item.symbol) for item in config.universe.symbols)
        )
        and "futures" not in names
    ):
        names.append("futures")
    return names


def bind_universe_symbols(strategy: Any, config: BatchConfig) -> None:
    if not isinstance(config.universe, UniverseSymbolsConfig):
        return
    symbols = tuple(item.symbol for item in config.universe.symbols)
    if not symbols:
        raise ConfigError("universe symbols must not be empty")
    strategy.primary_instrument = symbols[0]
    strategy.additional_instruments = symbols[1:]
    products = []
    for symbol in symbols:
        if is_selector(symbol):
            products.append(parse_selector(symbol)[0])
            continue
        exchange, suffix = validate_symbol_contract(symbol)
        try:
            variety, _ = extract_variety_and_date(suffix)
        except ValueError:
            products.append(symbol)
        else:
            products.append(
                f"{exchange.value}.{variety}"
                if exchange != Exchange.UNKNOWN and variety
                else symbol
            )
    strategy.products = tuple(products)


def valid_instance_id(value: str) -> bool:
    return bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value)) and value.lower() not in {
        "run.json",
        "manifest.json",
    }


def _unique_pairs(pairs: list[tuple[Any, Any]]) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate configuration key: {key}")
        result[key] = value
    return result


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        self.flatten_mapping(node)
        return _unique_pairs(self.construct_pairs(node, deep=deep))


def _tick_yaml_timestamps(text: str) -> None:
    """Inspect Tick YAML scalar text before SafeLoader can truncate timestamps."""
    root = yaml.compose(text, Loader=_UniqueLoader)

    def declares_tick(node: Any, seen: set[int]) -> bool:
        if id(node) in seen:
            return False
        seen.add(id(node))
        if isinstance(node, yaml.SequenceNode):
            return any(declares_tick(child, seen) for child in node.value)
        if not isinstance(node, yaml.MappingNode):
            return False
        for key, value in node.value:
            if isinstance(key, yaml.ScalarNode) and key.value == "tick_replay":
                return True
            if (
                isinstance(key, yaml.ScalarNode)
                and key.tag == "tag:yaml.org,2002:merge"
                and declares_tick(value, seen)
            ):
                return True
        return False

    def inspect(node: Any, seen: set[int]) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, yaml.ScalarNode):
            if node.tag == "tag:yaml.org,2002:timestamp":
                reject_submicrosecond(node.value)
        elif isinstance(node, yaml.SequenceNode):
            for child in node.value:
                inspect(child, seen)
        elif isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                inspect(key, seen)
                inspect(value, seen)

    if declares_tick(root, set()):
        inspect(root, set())


def read_config(path: Path, *, start: str | None = None, end: str | None = None) -> Any:
    """Read a batch document, bind its bundle path and apply date overrides."""
    suffix = path.suffix.lower()
    if suffix not in {".yaml", ".yml", ".json"}:
        raise ValueError("expected a YAML or JSON configuration")
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(text, object_pairs_hook=_unique_pairs)
    else:
        _tick_yaml_timestamps(text)
        data = yaml.load(text, Loader=_UniqueLoader)
    if (start is None) != (end is None):
        raise ValueError("start and end must be supplied together")
    if start is not None and isinstance(data, dict):
        data = {**data, "start": start, "end": end}
    if isinstance(data, dict) and isinstance(dal := data.get("dal"), dict):
        manifest = dal.get("manifest")
        if (
            isinstance(manifest, dict)
            and isinstance(raw_path := manifest.get("path"), str)
            and raw_path.strip()
        ):
            bundle = Path(raw_path)
            if bundle != Path(".") and not bundle.is_absolute():
                data["dal"] = {
                    **dal,
                    "manifest": {**manifest, "path": str(path.absolute().parent / bundle)},
                }
    return data


def validate_batch_config(data: Any) -> BatchConfig:
    """Validate a parsed batch document."""
    config_error: ConfigError | None = None
    try:
        return BatchConfig.model_validate(data)
    except ValidationError as exc:
        missing_limits = sorted(
            str(error["loc"][-1])
            for error in exc.errors()
            if error.get("type") == "missing" and error["loc"][:2] == ("oms_auto", "limits")
        )
        if missing_limits:
            raise ConfigError(
                "missing automatic offset limits: " + ", ".join(missing_limits)
            ) from None
        for error in exc.errors():
            loc = error.get("loc", ())
            if error.get("type") == "extra_forbidden" and loc[:1] == ("dal",):
                config_error = ConfigError(
                    f"unsupported dal option {loc[-1]!r}; removed futures inputs are replaced "
                    "by dal.manifest (path and sha256); legacy replay: original lock SHA + original YAML"
                )
                break
            if error.get("loc", ())[:2] == ("dal", "manifest"):
                config_error = ConfigError("invalid dal.manifest path or sha256")
                break
            cause = error.get("ctx", {}).get("error")
            if isinstance(cause, ConfigError):
                config_error = cause
                break
            if (
                error.get("loc", ())[:2]
                == ("universe", "function-after[check_symbols(), UniverseSymbolsConfig]")
                and isinstance(cause, ValueError)
                and (
                    str(cause).startswith("duplicate futures product ")
                    or str(cause) == "filters.spot is not implemented"
                )
            ):
                config_error = ConfigError(str(cause))
                break
            if (
                error.get("loc", ())[:1] == ("universe",)
                and isinstance(cause, ValueError)
                and str(cause).startswith("invalid selector: ")
            ):
                config_error = ConfigError(str(cause))
                break
        if config_error is None:
            raise
    raise ConfigError(str(config_error))


def load_config(path: Path, *, start: str | None = None, end: str | None = None) -> BatchConfig:
    """Read and validate a batch configuration."""
    return validate_batch_config(read_config(path, start=start, end=end))
