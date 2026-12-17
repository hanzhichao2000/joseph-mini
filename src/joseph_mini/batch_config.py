"""Configuration shared by the JSON and YAML batch entry points."""

import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal, Self, cast

import joseph_exec
import joseph_trading_gw
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from joseph_mini.oms import (
    BATCH_OWNER_FEATURES,
    OrderOwnerError,
    discover_order_owners,
    open_order_owner,
    validate_compatibility,
)

Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", strict=True)]


ModuleName = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z_][A-Za-z_0-9]*(\.[A-Za-z_][A-Za-z_0-9]*)*$", strict=True),
]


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
    config: Any, *, decision_timing: str | None = None, owners: Any = None, execution: Any = None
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
        if decision_timing is not None and "weight-target" not in batch_features:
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


class StrategyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    klass: Name
    params: dict[str, Any] = Field(default_factory=dict)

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
            raise ConfigError("capital and commission belong in the portfolio")
        return value


class AccountConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    initial_capital: float = Field(ge=0)
    kind: Literal["virtual", "physical"] = "virtual"

    @model_validator(mode="before")
    @classmethod
    def reject_commission(cls, value: Any) -> Any:
        if isinstance(value, dict) and "commission" in value:
            raise ConfigError("portfolio commission is no longer supported; use execution-costs")
        return value


class PortfolioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accounts: list[AccountConfig] = Field(min_length=1)
    allocation: Literal["equal_notional"]

    @model_validator(mode="after")
    def check_accounts(self) -> Self:
        if len(self.accounts) != 1:
            raise ConfigError(
                f"exactly one account is supported in a portfolio, got {len(self.accounts)}"
            )
        return self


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
        for options in self.filters.values():
            for key in ("min_volume", "min_open_interest", "min_days_before_expiry"):
                if key in options and (type(options[key]) not in (int, float) or options[key] < 0):
                    raise ValueError(f"{key} must be a non-negative number")
        return self


class DalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: dict[Name, Annotated[list[Name], Field(min_length=1)]] = Field(min_length=1)
    cache_dir: Path | None = None
    revisions: dict[Name, Annotated[list[Path], Field(min_length=1)]] = Field(default_factory=dict)
    replay_manifests: dict[Name, Path] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_sources(self) -> Self:
        pinned = self.revisions.keys() | self.replay_manifests.keys()
        if self.revisions.keys() & self.replay_manifests.keys():
            raise ValueError("revisions and replay manifests are mutually exclusive")
        authority = "contract-authority"
        if authority in self.replay_manifests:
            raise ValueError("use dal.revisions to pin contract-authority")
        if authority in self.revisions and (
            authority not in self.sources or len(self.revisions[authority]) != 1
        ):
            raise ValueError("contract-authority requires one source and one revision directory")
        if authority in self.sources and len(self.sources[authority]) != 1:
            raise ValueError("contract-authority requires one provider")
        market_pins = pinned - {authority}
        if market_pins and (
            market_pins != self.sources.keys() - {authority} or self.cache_dir is not None
        ):
            raise ValueError("explicit replay requires pins for all sources and no cache_dir")
        for capability, providers in self.sources.items():
            if len(providers) != len(set(providers)):
                raise ValueError("source priorities contain a duplicate")
            if capability in pinned and len(providers) != 1:
                raise ValueError("explicit replay requires one provider per demand")
        return self


class BatchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plugins: list[ModuleName] = Field(min_length=1)
    start: date | None = None
    end: date | None = None
    portfolio: PortfolioConfig
    strategies: list[StrategyConfig] = Field(min_length=1)
    dal: DalConfig
    universe: UniverseConfig | None = None
    gateway: str = "gw-bar"
    execution: str = "immediate"
    execution_params: dict[str, Any] = Field(default_factory=dict)
    order_owner: str = "mini-reference"
    required_execution_features: tuple[str, ...] = ()
    settlement_cutoffs: dict[date, datetime] | None = None
    session_close: dict[date, datetime] | None = None

    @field_validator("settlement_cutoffs", "session_close")
    @classmethod
    def check_settlement_cutoffs(
        cls, value: dict[date, datetime] | None
    ) -> dict[date, datetime] | None:
        if value is not None and any(stamp.utcoffset() is None for stamp in value.values()):
            raise ValueError("settlement cutoffs and session closes must be timezone-aware")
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
        validate_execution_config(self)
        if len(self.plugins) != len(set(self.plugins)):
            raise ValueError("plugins contains a duplicate module name")
        for strategy in self.strategies:
            primary = strategy.params.get("primary_instrument")
            if (
                isinstance(primary, str)
                and any(marker in primary for marker in ("*", "%"))
                and self.universe is None
            ):
                raise ValueError("selector requires an activated Universe plugin")
        if self.start is None or self.end is None:
            raise ValueError("start and end dates are required")
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        return self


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


def read_config(path: Path, *, start: str | None = None, end: str | None = None) -> Any:
    """Read one YAML or JSON document and apply optional date overrides."""
    suffix = path.suffix.lower()
    if suffix not in {".yaml", ".yml", ".json"}:
        raise ValueError("expected a YAML or JSON configuration")
    text = path.read_text(encoding="utf-8")
    data = (
        json.loads(text, object_pairs_hook=_unique_pairs)
        if suffix == ".json"
        else yaml.load(text, Loader=_UniqueLoader)
    )
    if (start is None) != (end is None):
        raise ValueError("start and end must be supplied together")
    if start is not None and isinstance(data, dict):
        data = {**data, "start": start, "end": end}
    return data


def validate_batch_config(data: Any) -> BatchConfig:
    """Validate a parsed futures batch document."""
    config_error: ConfigError | None = None
    try:
        return BatchConfig.model_validate(data)
    except ValidationError as exc:
        for error in exc.errors():
            cause = error.get("ctx", {}).get("error")
            if isinstance(cause, ConfigError):
                config_error = cause
                break
        if config_error is None:
            raise
    raise ConfigError(str(config_error))


def load_config(path: Path, *, start: str | None = None, end: str | None = None) -> BatchConfig:
    """Read and validate a futures batch configuration."""
    return validate_batch_config(read_config(path, start=start, end=end))
