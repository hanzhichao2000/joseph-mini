"""Resolve cash components from the shared batch schema before opening a data source."""

import importlib
import inspect
import logging
from pathlib import Path
from types import ModuleType
from typing import Any

import joseph_trading_gw

from joseph_mini.batch_config import BatchConfig, ComponentConfig, ConfigError
from joseph_mini.batch_signals import build_factors, register
from joseph_mini.plugin_registration import RegistrationConflict, registration_conflict


class CashUniverseAdmissionError(ConfigError):
    """The selected daily input did not admit the configured universe."""


def instantiate(
    config: BatchConfig,
    base_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Any, Any]:
    routes = config.validate_routes()
    registries: dict[str, dict[str, Any]] = {
        kind: {}
        for kind in ("FACTORS", "STRATEGIES", "PORTFOLIOS", "DAILY_INPUTS", "DAL_PROVIDERS")
    }
    registries["CASH_GATEWAYS"] = dict(joseph_trading_gw.discover_cash_gateways())
    modules: list[ModuleType] = []
    for module_name in ["joseph_alpha.components", *config.plugins]:
        module = importlib.import_module(module_name)
        if conflict := registration_conflict(modules, module):
            raise RegistrationConflict(conflict)
        if not register(registries, module_name, module):
            raise ConfigError("plugin exports no supported registry")
        modules.append(module)
    if config.dal.revisions or config.dal.replay_manifests or config.dal.cache_dir is not None:
        raise ConfigError("daily input adapters do not support cache or replay overrides")
    providers = config.dal.sources["daily_bars"]
    if len(providers) != 1 or providers[0] not in registries["DAILY_INPUTS"]:
        raise ConfigError("expected a single registered daily input adapter")
    gateway = config.trading_gateway
    if gateway.klass not in registries["CASH_GATEWAYS"]:
        raise ConfigError("unknown cash gateway")

    adapter = registries["DAILY_INPUTS"][providers[0]]
    admitted = False
    try:
        check = getattr(adapter, "validate_cash_universe", None)
        if callable(check) and not inspect.iscoroutinefunction(check):
            result = check(config.model_dump())
            if inspect.iscoroutine(result):
                result.close()
            else:
                admitted = result is True
    except Exception:  # noqa: BLE001 - adapter failures must not expose their details
        admitted = False
    if not admitted:
        raise CashUniverseAdmissionError(
            f"daily input {providers[0]!r} must provide a synchronous "
            "validate_cash_universe(config) that returns True for the configured universe"
        ) from None

    def open_gateway() -> Any:
        instance = registries["CASH_GATEWAYS"][gateway.klass](**gateway.params)
        if not isinstance(instance.effective_params, dict) or not callable(instance.quote):
            raise ConfigError("invalid cash gateway")
        return instance

    channels = {route: open_gateway() for route in routes.values()}
    if len({id(g) for g in channels.values()}) != len(routes):
        raise ConfigError("cash routes require independent gateway instances")
    by_account = {key: channels[route] for key, route in routes.items()}
    instance = next(iter(channels.values()))
    logging.getLogger(__name__).info(
        "cash gateway %s via %s", gateway.klass, type(instance).__module__
    )
    factors = build_factors(config, registries["FACTORS"], base_dir or Path.cwd())

    def create(kind: str, klass: str, params: dict[str, Any]) -> Any:
        if klass not in registries[kind]:
            raise ConfigError(f"unknown {kind} class")
        if "factor" in params and (
            not isinstance(params["factor"], str) or params["factor"] not in factors
        ):
            raise ConfigError("unknown factor reference")
        return registries[kind][klass](**params)

    strategies = {s.id: create("STRATEGIES", s.klass, s.params) for s in config.strategies}
    specs: dict[str, ComponentConfig] = {p.id: p for p in config.portfolios}
    portfolios = {}
    for strategy in config.strategies:
        spec = specs[strategy.portfolio]
        portfolios[strategy.id] = create("PORTFOLIOS", spec.klass, spec.params)
    for key in specs.keys() - {s.portfolio for s in config.strategies}:
        create("PORTFOLIOS", specs[key].klass, specs[key].params)
    return (
        factors,
        strategies,
        portfolios,
        (by_account, open_gateway),
        adapter,
    )
