"""Fail-closed execution preflight for a selected gateway and declared data."""

from collections.abc import Collection, Mapping
from typing import Any


def validate_execution_capability(
    factory: Any,
    params: Mapping[str, Any],
    *,
    bar_class: str,
    declared_capabilities: Collection[str],
    required_capabilities: Collection[str],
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
    if bar_class not in ("daily", "minute"):
        raise ValueError("execution bar class must be daily or minute")
    if bar_class == "minute" and params.get("fill_timing") == "next_close":
        raise ValueError("minute next_close is unsupported")
    validate_params = getattr(factory, "validate_params", None)
    validate_execution = getattr(factory, "validate_execution", None)
    if not callable(validate_params) or not callable(validate_execution):
        raise TypeError("gateway does not declare execution validation")
    validate_params(dict(params))
    resolved = validate_execution(dict(params), bar_class=bar_class)
    if not isinstance(resolved, dict):
        raise TypeError("invalid execution validation result")
    validate_params(resolved.copy())
    if require_linked_open:
        if bar_class != "daily" or resolved.get("fill_timing") != "next_open":
            raise ValueError("linked-open requires daily next_open")
        if not supports_linked_open(session):
            raise ValueError("linked-open gateway support is required")
    if require_opening_fee and not supports_opening_fee(session):
        raise ValueError("opening fee review support is required")
    return resolved


def supports_linked_open(session: Any) -> bool:
    supports = getattr(session, "supports_linked_open", None)
    submit = getattr(session, "submit_linked_open", None)
    return callable(supports) and callable(submit) and supports() is True


def supports_opening_fee(session: Any) -> bool:
    supports = getattr(session, "supports_purchase_review", None)
    estimate = getattr(session, "estimate_opening_fee", None)
    return callable(supports) and callable(estimate) and supports() is True
