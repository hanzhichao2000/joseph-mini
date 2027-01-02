"""DAL-owned capability identities and descriptor helpers used by Mini."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import import_module
from importlib.metadata import entry_points
from typing import Any

from joseph_dal import (
    CONTRACT_OBSERVATION,
    CORPORATE_ACTION,
    CUSTOMIZED_DATA,
    EXECUTION_COSTS,
    FUTURE_BAR,
    FUTURE_BAR_MINUTE,
    FUTURE_CONTRACT_AUTHORITY,
    FUTURE_CONTRACT_CATALOG,
    FUTURE_MEMBER_POSITIONS,
    FUTURES_OPEN,
    INDEX_CONSTITUENTS,
    PROVIDER_ENTRY_POINT_GROUP,
    SECURITY_STATUS,
    SPOT_BAR,
    SPOT_BAR_MINUTE,
    TRADING_CALENDAR,
    ProviderPolicyFlags,
    capability_descriptor,
    collect_capability_declarations,
)
from joseph_dal.capability_ids import EXECUTION_TERMS

__all__ = [
    "CONTRACT_OBSERVATION",
    "CORPORATE_ACTION",
    "CUSTOMIZED_DATA",
    "EXECUTION_COSTS",
    "EXECUTION_TERMS",
    "FUTURES_OPEN",
    "FUTURE_BAR",
    "FUTURE_BAR_MINUTE",
    "FUTURE_BAR_MINUTE_INTERVAL",
    "FUTURE_CONTRACT_AUTHORITY",
    "FUTURE_CONTRACT_CATALOG",
    "FUTURE_MEMBER_POSITIONS",
    "INDEX_CONSTITUENTS",
    "SECURITY_STATUS",
    "SPOT_BAR",
    "SPOT_BAR_MINUTE",
    "TRADING_CALENDAR",
    "capability_descriptor",
    "plugin_declarations",
    "provider_declarations",
    "provider_policy_flags",
]


def securities_manifest_roles() -> frozenset[str]:
    """Required roles shared by daily admission and fixed input selection."""
    required = {SPOT_BAR}
    required.add(TRADING_CALENDAR)
    required.add(CORPORATE_ACTION)
    required.add(SECURITY_STATUS)
    return frozenset(required)


def minute_interval(capability: str, *, declared: Mapping[str, Any] | None = None) -> int:
    descriptor = capability_descriptor(capability, declared=declared)
    value = descriptor.minute_interval
    if type(value) is not int or value <= 0:
        raise ValueError(f"capability {capability!r} has no positive minute interval")
    return value


FUTURE_BAR_MINUTE_INTERVAL = minute_interval(FUTURE_BAR_MINUTE)


def future_bar_minute_cell(
    capability: str, day: Any, symbol: Any, interval: int | None = None
) -> Any:
    from joseph_dal import CoverageCell

    if interval is None:
        interval = capability_descriptor(capability).declared_interval(capability)
    return CoverageCell(capability, day, symbol, interval)


def _safe_declarations(source: Any) -> dict[str, Any]:
    try:
        return collect_capability_declarations(source)
    except Exception:  # noqa: BLE001 - incomplete plugin declarations are reported at load
        return {}


def _module_declarations(module: Any) -> dict[str, Any]:
    entries = vars(module).get("DAL_PROVIDERS", {})
    if not isinstance(entries, Mapping):
        return {}
    declared: dict[str, Any] = {}
    for provider in entries.values():
        declared.update(_safe_declarations(provider))
    return declared


def provider_declarations(providers: Any) -> dict[str, Any]:
    """Collect capability declarations from discovered provider registrations."""
    declared: dict[str, Any] = {}
    items = providers.values() if isinstance(providers, Mapping) else providers
    for provider in items:
        declared.update(_safe_declarations(provider))
    return declared


def plugin_declarations(plugins: Sequence[str]) -> dict[str, Any]:
    """Import configured plugin modules and installed providers without data access."""
    declared: dict[str, Any] = {}
    for name in plugins:
        if not isinstance(name, str) or not name:
            continue
        try:
            module = import_module(name)
        except Exception:  # noqa: BLE001 - unavailable plugins are reported when loaded
            module = None
        if module is not None:
            declared.update(_module_declarations(module))
    installed: Any
    try:
        installed = entry_points(group=PROVIDER_ENTRY_POINT_GROUP)
    except Exception:  # noqa: BLE001 - an unreadable metadata directory declares nothing
        installed = ()
    for entry in installed:
        try:
            provider = entry.load()
        except Exception:  # noqa: BLE001 - unavailable installed plugins are not configured
            provider = None
        if provider is not None:
            declared.update(_safe_declarations(provider))
    return declared


def provider_policy_flags(registration: Any) -> ProviderPolicyFlags:
    """Read a provider's declarative policy flags without capability-name branches."""
    declared = getattr(
        getattr(registration, "provider", registration), "provider_policy_flags", None
    )
    if declared is None:
        return ProviderPolicyFlags()
    if isinstance(declared, ProviderPolicyFlags):
        return declared
    if isinstance(declared, Mapping):
        return ProviderPolicyFlags(declared=declared)
    if isinstance(declared, (tuple, list, frozenset)):
        return ProviderPolicyFlags(declared={name: True for name in declared})
    raise ValueError("invalid provider policy flags")
