"""Configuration shared by the JSON and YAML batch entry points."""

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import joseph_trading_gw  # type: ignore[import-untyped]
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

Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", strict=True)]


ModuleName = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z_][A-Za-z_0-9]*(\.[A-Za-z_][A-Za-z_0-9]*)*$", strict=True),
]


class ConfigError(ValueError):
    """A configuration error whose message is safe to show at the command boundary."""


class StrategyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    klass: Name
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def reject_money(cls, value: dict[str, Any]) -> dict[str, Any]:
        if any(
            "capital" in key.lower()
            or "commission" in key.lower()
            or key.lower() == "fixed_per_lot"
            for key in value
        ):
            raise ConfigError("capital and commission belong in the portfolio")
        return value


class CommissionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rate: float = Field(default=0, ge=0)
    fixed_per_lot: float = Field(default=0, ge=0)


class AccountConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    initial_capital: float = Field(ge=0)
    kind: Literal["virtual", "physical"] = "virtual"
    commission: CommissionConfig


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


class RuleConfig(BaseModel):
    """The consumer's main-contract selection rule; DAL chooses no rule."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: Name
    version: Name
    min_open_interest: float | None = Field(default=None, ge=0)
    min_volume: float | None = Field(default=None, ge=0)
    min_days_before_expiry: int | None = Field(default=None, ge=0)
    metric: Literal["open_interest", "volume"]
    ratio: float | None = Field(default=None, gt=0)


class UniverseConfig(BaseModel):
    """The consumer's main-contract rule and, when no earlier history exists, its initial state."""

    model_config = ConfigDict(extra="forbid")

    rule: RuleConfig
    initial: dict[Name, Name] = Field(default_factory=dict)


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
        if pinned and (pinned != self.sources.keys() or self.cache_dir is not None):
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
        if self.gateway not in joseph_trading_gw.discover_gateways():
            raise ConfigError("unknown gateway")
        if len(self.plugins) != len(set(self.plugins)):
            raise ValueError("plugins contains a duplicate module name")
        if self.start is None or self.end is None:
            raise ValueError("start and end dates are required")
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        return self


def load_config(path: Path, *, start: str | None = None, end: str | None = None) -> BatchConfig:
    suffix = path.suffix.lower()
    if suffix not in {".yaml", ".yml", ".json"}:
        raise ValueError("expected a YAML or JSON configuration")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if suffix == ".json" else yaml.safe_load(text)
    if (start is None) != (end is None):
        raise ValueError("start and end must be supplied together")
    if start is not None and isinstance(data, dict):
        data = {**data, "start": start, "end": end}
    try:
        return BatchConfig.model_validate(data)
    except ValidationError as exc:
        for error in exc.errors():
            cause = error.get("ctx", {}).get("error")
            if isinstance(cause, ConfigError):
                raise cause from exc
        raise
