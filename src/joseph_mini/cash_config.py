"""Composable configuration and explicit plugin registries for cash replay."""

import importlib
from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from joseph_mini.batch_config import ModuleName


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Component(Model):
    id: str = Field(min_length=1)
    klass: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class Portfolio(Model):
    klass: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class Strategy(Component):
    portfolio: Portfolio


class UniverseItem(Model):
    symbol: str = Field(min_length=1)
    name: str = Field(min_length=1)
    index: str | None = None
    role: str | None = None


class Dal(Model):
    sources: dict[str, list[str]]


class Account(Model):
    initial_capital: float = Field(gt=0, allow_inf_nan=False)


class Gateway(Model):
    klass: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    execution_costs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_costs(self) -> "Gateway":
        cost_keys = {"commission_bp", "slippage_bp"}
        if cost_keys.intersection(self.params) or set(self.execution_costs) - cost_keys:
            raise ValueError("execution costs must be declared in execution_costs")
        for value in self.execution_costs.values():
            if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
                raise ValueError("execution costs must be numeric")  # noqa: TRY004
            rate = Decimal(str(value))
            if not rate.is_finite() or not 0 <= rate < 10000:
                raise ValueError("execution costs must be finite and below 10000 bp")
        return self


class CashConfig(Model):
    start: date
    end: date
    plugins: list[ModuleName] = Field(min_length=1)
    dal: Dal
    universe: list[UniverseItem] = Field(min_length=1)
    factors: list[Component]
    strategies: list[Strategy] = Field(min_length=1)
    account: Account
    trading_gateway: Gateway

    @model_validator(mode="after")
    def validate_structure(self) -> "CashConfig":
        if self.start > self.end:
            raise ValueError("invalid date window")
        if len(set(self.plugins)) != len(self.plugins):
            raise ValueError("duplicate plugin")
        if not self.dal.sources.get("daily_bars") or any(
            not values
            or any(not isinstance(v, str) or not v.strip() for v in values)
            or len(values) != len(set(values))
            for values in self.dal.sources.values()
        ):
            raise ValueError("invalid DAL sources")
        for entries in (self.factors, self.strategies, self.universe):
            ids = [getattr(entry, "id", getattr(entry, "symbol", None)) for entry in entries]
            if len(ids) != len(set(ids)) or any(
                not isinstance(x, str) or not x.strip() for x in ids
            ):
                raise ValueError("duplicate or empty id")
        return self


def instantiate(
    config: CashConfig,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Any, Any]:
    registries: dict[str, dict[str, Any]] = {
        name: {}
        for name in ("FACTORS", "STRATEGIES", "PORTFOLIOS", "CASH_GATEWAYS", "DAILY_INPUTS")
    }
    for module_name in config.plugins:
        module = importlib.import_module(module_name)
        for name, registry in registries.items():
            entries = getattr(module, name, {})
            if not isinstance(entries, dict):
                raise TypeError(f"invalid {name} registry")
            for key, value in entries.items():
                if (
                    not isinstance(key, str)
                    or not key.strip()
                    or not callable(value)
                    or key in registry
                ):
                    raise ValueError(f"invalid or duplicate {name} registration")
                registry[key] = value

    def create(registry: str, klass: str, params: dict[str, Any]) -> Any:
        if klass not in registries[registry]:
            raise ValueError(f"unknown {registry} class: {klass}")
        return registries[registry][klass](**params)

    factors = {item.id: create("FACTORS", item.klass, item.params) for item in config.factors}
    strategies = {}
    portfolios = {}
    for item in config.strategies:
        for params in (item.params, item.portfolio.params):
            if "factor" in params and (
                not isinstance(params["factor"], str) or params["factor"] not in factors
            ):
                raise ValueError("unknown factor reference")
        strategies[item.id] = create("STRATEGIES", item.klass, item.params)
        portfolios[item.id] = create("PORTFOLIOS", item.portfolio.klass, item.portfolio.params)
    gateway = config.trading_gateway
    if set(gateway.params) & set(gateway.execution_costs):
        raise ValueError("duplicate gateway parameter")
    instance = create("CASH_GATEWAYS", gateway.klass, {**gateway.params, **gateway.execution_costs})
    provider = config.dal.sources["daily_bars"][0]
    if provider not in registries["DAILY_INPUTS"]:
        raise ValueError("unknown daily inputs provider")
    return factors, strategies, portfolios, instance, registries["DAILY_INPUTS"][provider]
