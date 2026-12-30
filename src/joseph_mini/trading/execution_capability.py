"""Fail-closed execution preflight for a selected gateway and declared data."""

from collections.abc import Collection, Mapping
from typing import Any

import joseph_trading_gw


def validate_execution_capability(
    factory: Any,
    params: Mapping[str, Any],
    *,
    bar_class: str,
    declared_capabilities: Collection[str],
    required_capabilities: Collection[str],
    observation: str | None = None,
    session: Any = None,
    require_linked_open: bool = False,
    require_opening_fee: bool = False,
) -> dict[str, Any]:
    """Check declared inputs and the selected plugin before admitting execution.

    The caller supplies the declarations and all required data capability IDs. Optional
    session checks use the existing gateway hooks; they do not open a session or prove
    that a particular fee quote or fill will be available.
    """
    missing = set(required_capabilities) - set(declared_capabilities)
    if missing:
        raise ValueError(f"undeclared required capabilities: {sorted(missing)}")
    resolved, _ = resolve_execution(factory, params, bar_class, observation)
    if require_linked_open:
        if (
            observation is not None
            or bar_class != "daily"
            or resolved.get("fill_timing") != "next_open"
        ):
            raise ValueError("linked-open requires daily next_open")
        if not supports_linked_open(session):
            raise ValueError("linked-open gateway support is required")
    if require_opening_fee and not supports_opening_fee(session):
        raise ValueError("opening fee review support is required")
    return resolved


def resolve_execution(
    factory: Any, params: Mapping[str, Any], bar_class: str, observation: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use Core's factory binding. Never downgrade independent openings."""
    resolve = getattr(joseph_trading_gw, "resolve_gateway_execution", None)
    if callable(resolve):
        binding = resolve(
            factory, dict(params), bar_class=bar_class, observation=observation, require_hooks=True
        )
        return binding.params, binding.effective
    # Older cores support registered ordinary bar feeds only.
    if observation is not None or bar_class not in ("daily", "minute"):
        raise ValueError("gateway lacks opening execution support")
    if not callable(getattr(factory, "validate_params", None)) or not callable(
        getattr(factory, "validate_execution", None)
    ):
        raise TypeError("gateway does not declare execution validation")
    if bar_class == "minute" and params.get("fill_timing") == "next_close":
        raise ValueError("minute next_close is unsupported")
    for name, registered in joseph_trading_gw.discover_gateways().items():
        if registered is factory:
            resolved = joseph_trading_gw.validate_gateway_execution(
                name, dict(params), bar_class=bar_class
            )
            if resolved.get("bar_class") not in (None, bar_class):
                raise ValueError("unexpected execution class")
            return resolved, {}
    raise ValueError("unregistered execution factory on legacy gateway")


def supports_linked_open(session: Any) -> bool:
    supports = getattr(session, "supports_linked_open", None)
    submit = getattr(session, "submit_linked_open", None)
    return callable(supports) and callable(submit) and supports() is True


def supports_opening_fee(session: Any) -> bool:
    supports = getattr(session, "supports_purchase_review", None)
    estimate = getattr(session, "estimate_opening_fee", None)
    return callable(supports) and callable(estimate) and supports() is True
