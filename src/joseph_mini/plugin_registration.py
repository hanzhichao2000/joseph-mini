"""Merge plugin role registrations and reject conflicts before providers or data are touched."""

import logging
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType
from typing import Any

from joseph_mini.batch_config import ConfigError

LEGACY_KINDS = ("STRATEGIES", "DAL_PROVIDERS", "DAILY_INPUTS")
COMPOSED_KINDS = ("SIGNAL_GENERATORS", "PORTFOLIOS")


class RegistrationConflict(ValueError):
    """Two declared plugin modules export the same registration ID."""


def registration_conflict(
    modules: Sequence[ModuleType], module: ModuleType, *, composed: bool = False
) -> str | None:
    for kind in (*LEGACY_KINDS, *(COMPOSED_KINDS if composed else ())):
        current = vars(module).get(kind, {})
        if not isinstance(current, Mapping):
            continue
        for previous in modules:
            entries = vars(previous).get(kind, {})
            if not isinstance(entries, Mapping):
                continue
            for name in current:
                if name in entries:
                    return "duplicate plugin registration"
    return None


def load_plugins(
    names: Sequence[str],
    *,
    composed: bool,
    importer: Callable[[str], ModuleType],
    error_type: type[ValueError],
) -> tuple[list[ModuleType], dict[str, type[Any]]]:
    """Import each plugin once and merge its registrations by role and name.

    Every path registers ``STRATEGIES``, ``DAL_PROVIDERS`` and ``FACTORS``. Only the
    composed decision path also registers ``SIGNAL_GENERATORS`` and ``PORTFOLIOS``; a
    module exporting only those roles is rejected elsewhere, while a legacy plugin that
    additionally exports them keeps resolving by its legacy roles.
    """
    modules: list[ModuleType] = []
    strategies: dict[str, type[Any]] = {}
    factors: dict[str, Any] = {}
    composed_registries: dict[str, dict[str, Any]] = {kind: {} for kind in COMPOSED_KINDS}
    for name in names:
        try:
            module = importer(name)
        except Exception as exc:
            raise error_type(f"cannot import plugin {name}") from exc
        if conflict := registration_conflict(modules, module, composed=composed):
            raise error_type(conflict)
        exports = vars(module)
        legacy = ("STRATEGIES", "DAL_PROVIDERS", "FACTORS")
        roles = (*legacy, *(COMPOSED_KINDS if composed else ()))
        if (
            not composed
            and any(exports.get(kind) for kind in COMPOSED_KINDS)
            and not any(kind in exports for kind in legacy)
        ):
            raise error_type(f"plugin {name} declares composed roles outside decision_path")
        if not any(kind in exports for kind in roles):
            raise error_type(f"plugin {name} declares neither strategies nor providers")
        if composed and any(kind in exports for kind in COMPOSED_KINDS):
            from joseph_mini.batch_signals import register

            for kind in COMPOSED_KINDS:
                if kind in exports and not exports[kind]:
                    raise error_type(f"empty {kind} registry")
            try:
                register(composed_registries, name, module)
            except ConfigError as exc:
                raise error_type(str(exc)) from None
        if composed:
            for kind in ("FACTORS", "STRATEGIES"):
                if kind in exports and not exports[kind]:
                    raise error_type(f"empty {kind} registry")
        if "FACTORS" in exports:
            from joseph_mini.batch_signals import register

            try:
                found = register({"FACTORS": factors}, name, module)
            except ConfigError as exc:
                raise error_type(str(exc)) from None
            if not found and not any(
                exports.get(kind) for kind in (*legacy[:2], *(COMPOSED_KINDS if composed else ()))
            ):
                raise error_type("empty FACTORS registry")
        registrations = exports.get("STRATEGIES", {})
        if not isinstance(registrations, Mapping):
            raise error_type(f"invalid strategy registrations in plugin {name}")
        for key, strategy in registrations.items():
            if not isinstance(key, str) or not key or not isinstance(strategy, type):
                raise error_type(f"invalid strategy registration in plugin {name}")
            if key in strategies:
                raise error_type(f"duplicate strategy registration in plugin {name}")
            strategies[key] = strategy
            logging.getLogger(__name__).info("Registered strategy from %s", name)
        logging.getLogger(__name__).info("Loaded batch plugin %s", name)
        modules.append(module)
    return modules, strategies
