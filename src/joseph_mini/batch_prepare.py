"""Construct the read-only Batch preparation report from admitted evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import TYPE_CHECKING, Any

from joseph_dal import CoverageCell
from joseph_dal.lake_admission import provider_evidence_type
from joseph_dal.pit_availability import summarize_pit_availability
from joseph_dal.preflight import GapError, PreflightResult

from joseph_mini.batch_admission import AdmissionState, _merge_source_counters, scope_rows
from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_providers import BatchError
from joseph_mini.capabilities import FUTURE_BAR

if TYPE_CHECKING:
    from joseph_mini.batch import _PlannedStrategy


def _pit_availability_summary(
    capability: str, results: Sequence[PreflightResult]
) -> dict[str, int] | None:
    summary = summarize_pit_availability(capability, results)
    return None if summary is None else summary.get("availability_convention")


def _lake_capabilities(config: BatchConfig, providers: Mapping[str, Any]) -> set[str]:
    capabilities: set[str] = set()
    for capability, names in config.dal.sources.items():
        if len(names) != 1 or names[0] not in providers:
            continue
        registration = providers[names[0]]
        spec = getattr(registration.provider, "row_spec", None)
        if provider_evidence_type(registration, spec) == "snapshot":
            capabilities.add(capability)
    return capabilities


def _lake_prepare_advice(
    config: BatchConfig,
    providers: Mapping[str, Any],
    instances: Sequence[_PlannedStrategy],
    error: BatchError | None,
) -> dict[str, Any] | None:
    """Expose only already-planned cells and DAL-reported gaps for explicit Lake sources."""
    lake_caps = _lake_capabilities(config, providers)
    if not lake_caps:
        return None
    planned: list[dict[str, Any]] = []
    for index, instance in enumerate(instances):
        for capability, cells in sorted(instance.demands.items()):
            if capability not in lake_caps:
                continue
            # Different intervals require separate Lake requests. Keep instances separate:
            # their cutoffs and field requirements need not be the same.
            intervals = {cell.interval for cell in cells}
            for interval in sorted(intervals, key=lambda value: (value is not None, value or 0)):
                group = {cell for cell in cells if cell.interval == interval}
                entry: dict[str, Any] = {
                    "instance_index": index,
                    "capability": capability,
                }
                if interval is not None:
                    entry["interval"] = interval
                if all(cell.day is not None for cell in group):
                    entry["request"] = {"capability": capability, "cells": scope_rows(group)}
                    if interval is not None:
                        entry["request"]["interval"] = interval
                else:
                    entry["cells"] = scope_rows(group)
                planned.append(entry)
    gaps: set[CoverageCell] = set()
    seen: set[int] = set()
    cause: BaseException | None = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, GapError):
            gaps.update(cell for cell in cause.gaps if cell.capability_id in lake_caps)
        cause = cause.__cause__
    gap_requests: list[dict[str, Any]] = []
    for capability in sorted({cell.capability_id for cell in gaps}):
        cap_gaps = {cell for cell in gaps if cell.capability_id == capability}
        intervals = {cell.interval for cell in cap_gaps}
        for interval in sorted(intervals, key=lambda value: (value is not None, value or 0)):
            group = {cell for cell in cap_gaps if cell.interval == interval}
            if all(cell.day is not None for cell in group):
                request: dict[str, Any] = {"capability": capability, "cells": scope_rows(group)}
                if interval is not None:
                    request["interval"] = interval
                gap_requests.append({"request": request})
    reported = scope_rows(gaps)
    return {
        **({"status": "ERROR: Lake coverage gap; preflight stopped"} if gaps else {}),
        "gap_providers": {
            cell.capability_id: config.dal.sources[cell.capability_id][0] for cell in gaps
        },
        "planned": planned,
        "reported_gap_cells": reported,
        "gap_requests": gap_requests,
        "limitations": (
            "Only cells already planned and gaps carried by the DAL error are shown; "
            "other demands and missing coverage may be unresolved. A reported gap may "
            "also reflect fixed-scope or field evidence, not missing Lake data."
        ),
        "request_fields_needed": [
            "source_family",
            "market",
            "exchange",
            "source",
            "provider",
            "timezone",
            "units",
            "transform",
            "symbol_mapping",
            "dal.providers",
            "dal.sources.trading-calendar",
        ],
        "instructions": (
            "Export REPORT, GROUP, INDEX, LIBRARY, REQUEST, PLAN and TARGET as shell variables. "
            "Set GROUP to planned or gap_requests and extract an entry request using the "
            "command below for dated entries. Add the listed "
            "explicit source and layout fields and any required calendar or "
            "capability-specific settings, including session_open for minute data. "
            "Use backfill-plan to review coverage; preflight does not automatically acquire data. "
            "Do not guess missing values; verify eligibility and source before acquisition. "
            "Strict-local can return success with missing cells. Inspect its output. "
            "Only with separate acquisition approval, set TARGET to the exact approved "
            "leaf LIBRARY/source_family/market/exchange/capability (append /Nm for interval N)."
        ),
        "commands": [
            'python -c \'import json,os; print(json.dumps(json.load(open(os.environ["REPORT"]))["lake"][os.environ["GROUP"]][int(os.environ["INDEX"])]["request"], indent=2))\' > "$REQUEST"',
            'joseph-dal-lake "$LIBRARY" backfill-plan "$REQUEST" > "$PLAN"',
            'joseph-dal-lake "$LIBRARY" backfill-execute "$PLAN" --strict-local',
            'joseph-dal-lake "$LIBRARY" backfill-execute "$PLAN" --authorize-acquisition --authorize-target "$TARGET"',
        ],
        "command_parameters": ["REPORT", "GROUP", "INDEX", "LIBRARY", "REQUEST", "PLAN", "TARGET"],
    }


def _build_prepare_report(
    *,
    config: BatchConfig,
    start: date,
    end: date,
    admission_cache: AdmissionState,
    instances: Sequence[_PlannedStrategy],
    stage_order: Sequence[str],
    stage_statuses: Mapping[str, str],
    current_stage: str | None,
    error: BatchError | None = None,
) -> dict[str, Any]:
    cells_by_capability: dict[str, set[CoverageCell]] = {}
    revisions_by_capability: dict[str, set[str]] = {}
    statuses: dict[str, set[str]] = {}
    policies: set[str] = set()
    results_by_capability: dict[str, list[PreflightResult]] = {}
    counters_by_capability: dict[str, list[Mapping[str, Any]]] = {}
    all_source_counters: list[Mapping[str, Any]] = []
    cache_provenance: dict[str, Any] | None = None
    for capability, _, admitted in admission_cache.admitted_results:
        cells = cells_by_capability.setdefault(capability, set())
        for scoped in admitted.revisions:
            cells.update(scoped.scope)
        revisions = revisions_by_capability.setdefault(capability, set())
        for row in admitted.manifest.get("revisions", ()):
            revisions.add(row["record"]["revision_id"])
        statuses.setdefault(capability, set()).add(admitted.manifest.get("status", "success"))
        results_by_capability.setdefault(capability, []).append(admitted)
        source_counters = admitted.manifest.get("source_counters")
        if isinstance(source_counters, Mapping) and source_counters:
            counters_by_capability.setdefault(capability, []).append(source_counters)
            all_source_counters.append(source_counters)
        policy = admitted.manifest.get("read_policy")
        if isinstance(policy, str):
            policies.add(policy)
        if cache_provenance is None and "cache" in admitted.manifest:
            cache_provenance = dict(admitted.manifest["cache"])
    for failed_capability, summary in getattr(admission_cache, "failed_source_counters", ()):
        if not (isinstance(summary, Mapping) and summary):
            continue
        all_source_counters.append(summary)
        if isinstance(failed_capability, str):
            counters_by_capability.setdefault(failed_capability, []).append(summary)

    capabilities: dict[str, Any] = {}
    for capability in sorted(cells_by_capability):
        entry_status = "completed" if statuses[capability] == {"success"} else "partial"
        entry: dict[str, Any] = {
            "cells": len(cells_by_capability[capability]),
            "revisions": sorted(revisions_by_capability[capability]),
            "status": entry_status,
        }
        if counters_by_capability.get(capability):
            entry["source_counters"] = _merge_source_counters(counters_by_capability[capability])
        pit = _pit_availability_summary(capability, results_by_capability[capability])
        if pit is not None:
            entry["pit_availability"] = pit
        capabilities[capability] = entry

    observation_available = (
        FUTURE_BAR in config.dal.sources
        or FUTURE_BAR in admission_cache.pinned
        or FUTURE_BAR in admission_cache.windows
    )
    deferred: list[dict[str, Any]] = []

    stages: list[dict[str, str]] = []
    for name in stage_order:
        if name == "observation-admission":
            status = stage_statuses.get(name, "unresolved")
            if status == "completed" and (error is not None or not observation_available):
                status = "unresolved"
            if status not in {"completed", "failed", "unresolved"}:
                status = "unresolved"
        elif name in stage_statuses:
            status = stage_statuses[name]
        elif error is not None:
            status = "failed" if name == current_stage else "unresolved"
        else:
            status = "skipped"
        stages.append({"name": name, "status": status})

    top_status = "prepared"
    if error is not None or any(stage["status"] in {"failed", "unresolved"} for stage in stages):
        has_completed = any(value == "completed" for value in stage_statuses.values())
        top_status = "partial" if has_completed else "failed"
    report_dict: dict[str, Any] = {
        "status": top_status,
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "stages": stages,
        "capabilities": capabilities,
        "deferred": deferred,
        "read_policy": next(iter(policies)) if len(policies) == 1 else None,
    }
    if (research := getattr(config.dal, "research_inputs", None)) is not None:
        report_dict["warnings"] = [research.warning()]
        for instance in instances:
            for warning in getattr(instance, "warnings", ()):
                if (
                    warning.get("code") == "research_execution_terms_clock_assumed"
                    and warning not in report_dict["warnings"]
                ):
                    report_dict["warnings"].append(warning)
    if all_source_counters:
        report_dict["source_counters"] = _merge_source_counters(all_source_counters)
    if cache_provenance is not None:
        report_dict["cache"] = cache_provenance
    if error is not None:
        report_dict["error"] = str(error)
    advice = _lake_prepare_advice(
        config, getattr(admission_cache, "providers", {}), instances, error
    )
    if advice is not None:
        report_dict["lake"] = advice
    return report_dict
