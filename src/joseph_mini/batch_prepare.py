"""Construct the read-only Batch preparation report from admitted evidence."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import TYPE_CHECKING, Any

from joseph_dal import CoverageCell
from joseph_dal.pit_availability import summarize_pit_availability
from joseph_dal.preflight import PreflightResult

from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_providers import BatchError
from joseph_mini.capabilities import FUTURE_BAR

if TYPE_CHECKING:
    from joseph_mini.batch import _PlannedStrategy


def _merge_source_counters(summaries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    total: dict[str, Any] = {
        "attempts": 0,
        "by_outcome": {"ok": 0, "failed": 0},
        "by_endpoint": {},
        "pages": 0,
        "retries": 0,
        "initial": 0,
        "batch_sizes": {"min": 0, "max": 0, "sum": 0},
        "live_client_constructions": 0,
        "dispatches": 0,
        "observed_dispatches": 0,
        "measured": True,
    }
    minimums: list[int] = []
    measured_all = True
    for summary in summaries:
        measured_all = measured_all and bool(summary.get("measured", True))
        for key in (
            "attempts",
            "pages",
            "retries",
            "initial",
            "live_client_constructions",
            "dispatches",
            "observed_dispatches",
        ):
            total[key] += int(summary.get(key, 0))
        outcome = summary.get("by_outcome") or {}
        total["by_outcome"]["ok"] += int(outcome.get("ok", 0))
        total["by_outcome"]["failed"] += int(outcome.get("failed", 0))
        for endpoint, count in (summary.get("by_endpoint") or {}).items():
            by_endpoint = total["by_endpoint"]
            by_endpoint[endpoint] = by_endpoint.get(endpoint, 0) + int(count)
        sizes = summary.get("batch_sizes") or {}
        total["batch_sizes"]["sum"] += int(sizes.get("sum", 0))
        if int(summary.get("attempts", 0)) > 0:
            minimums.append(int(sizes.get("min", 0)))
        maximum = int(sizes.get("max", 0))
        total["batch_sizes"]["max"] = max(total["batch_sizes"]["max"], maximum)
    if minimums:
        total["batch_sizes"]["min"] = min(minimums)
    total["measured"] = measured_all and total["observed_dispatches"] == total["dispatches"]
    return total


def _pit_availability_summary(
    capability: str, results: Sequence[PreflightResult]
) -> dict[str, int] | None:
    summary = summarize_pit_availability(capability, results)
    return None if summary is None else summary.get("availability_convention")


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
    if all_source_counters:
        report_dict["source_counters"] = _merge_source_counters(all_source_counters)
    if cache_provenance is not None:
        report_dict["cache"] = cache_provenance
    if error is not None:
        report_dict["error"] = str(error)
    return report_dict
