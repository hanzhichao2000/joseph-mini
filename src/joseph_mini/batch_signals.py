"""Resolve declared factors before data planning. Training is never part of this path."""

import importlib
import logging
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

from joseph_dal import CoverageCell

from joseph_mini.batch_config import BatchConfig, ConfigError, StrategyConfig

_LOG = logging.getLogger(__name__)


def register(registries: dict[str, dict[str, Any]], name: str, module: Any) -> bool:
    registered = False
    for kind, registry in registries.items():
        items = getattr(module, kind, {})
        if not isinstance(items, dict):
            raise ConfigError(f"invalid {kind} registry")
        for key, factory in items.items():
            if (
                not isinstance(key, str)
                or not key.strip()
                or not callable(factory)
                or key in registry
            ):
                raise ConfigError(f"invalid or duplicate {kind} registration")
            registry[key] = factory
            registered = True
            _LOG.info("registered %s from %s", kind, name)
    return registered


def build_factors(config: BatchConfig, factories: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    specs = {f.id: f for f in config.factors}
    active: set[str] = set()
    resolved: dict[str, Any] = {}

    def resolve(key: str) -> None:
        if key in resolved:
            return
        if key in active or key not in specs:
            raise ConfigError("cycle or unknown reference in factor dependencies")
        active.add(key)
        spec = specs[key]
        if spec.klass not in factories:
            raise ConfigError("unknown factor class")
        params = dict(spec.params)
        if spec.klass == "CompositeFactor":
            if not isinstance(params.get("weights"), dict):
                raise ConfigError("expected composite factor weights")
            for child in params["weights"]:
                resolve(child)
        if spec.klass == "ExternalForecast":
            if not isinstance(params.get("path"), str) or not params["path"]:
                raise ConfigError("expected a forecast file")
            params["path"] = base_dir / params["path"]
        resolved[key] = factories[spec.klass](**params)
        active.remove(key)

    for key in specs:
        resolve(key)
    return resolved


def prepare_signals(config: BatchConfig, base_dir: Path) -> Callable[[Any, StrategyConfig], None]:
    factories: dict[str, Any] = {}
    if config.factors:
        for name in ["joseph_alpha.components", *config.plugins]:
            register({"FACTORS": factories}, name, importlib.import_module(name))
    for entry in config.strategies:
        if "factor" in entry.params and entry.params["factor"] not in {
            f.id for f in config.factors
        }:
            raise ConfigError("unknown strategy factor")
    factors = build_factors(config, factories, base_dir)

    def bind(strategy: Any, entry: StrategyConfig) -> None:
        _bind_factors(strategy, factors, entry)

    return bind


def _bind_factors(strategy: Any, factors: Mapping[str, Any], entry: StrategyConfig) -> None:
    hook: Any = getattr(strategy, "bind_factors", None)
    defines = [cls for cls in type(strategy).__mro__ if "bind_factors" in vars(cls)]
    is_base_default = (
        len(defines) == 1
        and defines[0].__module__ == "joseph_alpha.strategy"
        and defines[0].__name__ == "Strategy"
    )
    overrides = callable(hook) and not is_base_default
    if "factor" in entry.params:
        if not overrides:
            raise ConfigError("strategy must implement bind_factors")
        try:
            hook(dict(factors))
        except NotImplementedError:
            raise ConfigError("strategy must implement bind_factors") from None
    elif overrides:
        hook(dict(factors))


def _demand_cells(strategy: Any, start: date, end: date) -> list[CoverageCell]:
    """Normalize strategy.demands() items into CoverageCell records once."""
    cells: list[CoverageCell] = []
    for item in strategy.demands(start, end):
        if isinstance(item, CoverageCell):
            cells.append(item)
            continue
        try:
            clock = item.clock
            day = item.day
            product = item.product
        except AttributeError:
            raise ValueError("expected dated coverage cells") from None
        if (
            not isinstance(clock, str)
            or not clock
            or not isinstance(day, date)
            or not isinstance(product, str)
            or not product
        ):
            raise ValueError("expected dated coverage cells")
        try:
            cells.append(CoverageCell(clock, day, product))
        except (TypeError, ValueError) as exc:
            raise ValueError("expected dated coverage cells") from exc
    return cells
