"""Offline metadata adapter for explicitly selected execution preflight inputs.

This module describes an observation; it does not change admission or execute orders.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

from joseph_mini.trading.execution_capability import validate_execution_capability


def validate_extension(data: Any) -> None:
    """Validate the Mini 1.0 extension without coercion or extra fields."""
    if not isinstance(data, dict) or set(data) != {
        "bar_class",
        "fill_timing",
        "gateway",
        "gateway_version",
        "preflight",
        "linked_open_required",
        "opening_fee_required",
        "settlement_feedback",
        "declared_capabilities",
        "required_capabilities",
    }:
        raise ValueError("invalid mini extension")
    if (
        data["bar_class"] not in ("daily", "minute")
        or data["fill_timing"] not in ("same_close", "next_open", "next_close")
        or not all(
            isinstance(data[k], str) and data[k].strip() for k in ("gateway", "gateway_version")
        )
        or data["preflight"] not in ("pass", "fail")
        or data["settlement_feedback"] != "unknown"
        or any(type(data[k]) is not bool for k in ("linked_open_required", "opening_fee_required"))
        or any(
            not isinstance(data[k], list)
            or any(not isinstance(v, str) or not v.strip() for v in data[k])
            or data[k] != sorted(set(data[k]))
            for k in ("declared_capabilities", "required_capabilities")
        )
    ):
        raise ValueError("invalid mini extension")


def observe_preflight(
    *,
    source: Mapping[str, str],
    factory: Any,
    gateway: str,
    gateway_version: str,
    bar_class: str,
    fill_timing: str,
    declared_capabilities: Collection[str],
    required_capabilities: Collection[str],
    session: Any = None,
    require_linked_open: bool = False,
    require_opening_fee: bool = False,
) -> dict[str, Any]:
    """Return one protocol document for a specific offline preflight observation.

    The caller must bind and verify source and dependency provenance independently.
    Results are observations, not verifiable evidence: opaque session and gateway
    implementations are not bound. A rejection is scoped to these inputs.
    """
    if (
        set(source) != {"domain", "repository", "commit", "version", "schema_version"}
        or source["domain"] != "mini"
        or source["schema_version"] != "1.0"
        or not re.fullmatch(r"[0-9a-f]{40}", source["commit"])
        or not source["repository"]
        or not source["version"]
    ):
        raise ValueError("invalid source")
    data = {
        "bar_class": bar_class,
        "fill_timing": fill_timing,
        "gateway": gateway,
        "gateway_version": gateway_version,
        "preflight": "pass",
        "linked_open_required": require_linked_open,
        "opening_fee_required": require_opening_fee,
        "settlement_feedback": "unknown",
        "declared_capabilities": sorted(declared_capabilities),
        "required_capabilities": sorted(required_capabilities),
    }
    validate_extension(data)
    try:
        validate_execution_capability(
            factory,
            {"fill_timing": fill_timing},
            bar_class=bar_class,
            declared_capabilities=declared_capabilities,
            required_capabilities=required_capabilities,
            session=session,
            require_linked_open=require_linked_open,
            require_opening_fee=require_opening_fee,
        )
    except (ValueError, TypeError):
        data["preflight"] = "fail"
    record_id = f"{bar_class}-{fill_timing.replace('_', '-')}"
    scope = {
        "asset": None,
        "frequency": bar_class,
        "timing": fill_timing,
        "backend": gateway,
        "environment": "offline",
        "reason": "Asset is unspecified.",
    }
    record = {
        "id": record_id,
        "domain": "mini",
        "source_ref": source["commit"],
        "schema_version": "1.0",
        "status": "unknown",
        "conditions": [],
        "reason": "This observation does not establish general support or execution.",
        "scope": scope,
        "limitations": [
            "Preflight does not prove a fill or settlement feedback.",
            "The observation lacks bound gateway and session implementation provenance.",
        ],
        "references": [],
        "evidence_refs": [],
        "visibility": "public",
        "extensions": {"mini": {"version": "1.0", "data": data}},
    }
    return {
        "protocol": "1.0",
        "source": dict(source),
        "records": [record],
        "evidence": [],
        "combinations": [],
    }
