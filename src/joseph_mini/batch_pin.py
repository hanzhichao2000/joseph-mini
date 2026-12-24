"""Preserve the published provenance shape for admitted batch demands."""

from collections.abc import Mapping
from typing import Any

from joseph_dal.pit_availability import summarize_pit_availability
from joseph_dal.preflight import PreflightResult


def _provenance(capability: str, provider: str, result: PreflightResult) -> dict[str, Any]:
    revisions: list[dict[str, Any]] = []
    for row in sorted(
        result.manifest["revisions"],
        key=lambda row: (row["record"]["revision_id"], repr(row["scope"])),
    ):
        record = row["record"]
        revisions.append(
            {
                "source": record["source"],
                "revision_id": record["revision_id"],
                "content_digest": record["content_digest"],
                "scope": row["scope"],
            }
        )
    entry: dict[str, Any] = {
        "capability": capability,
        "provider": provider,
        "revisions": revisions,
    }
    # Preserve published file manifests for the implicit cached default.
    if result.manifest.get("cache", {}).get("source", "default") != "default":
        entry["cache"] = result.manifest["cache"]
    if result.manifest.get("mode") == "memory":
        # The rows never left this process. The availability label names the assumption
        # behind each arrival instant; it is not a receipt and must not be read as one.
        entry["mode"] = "memory"
        entry["availability"] = result.manifest.get("availability")
        entry["rows"] = result.manifest.get("rows")
    # Counts come from preflight manifests only; provenance never decodes rows.
    pit = summarize_pit_availability(capability, [result], decode_missing=False)
    if pit is not None:
        entry["pit_availability"] = pit
    catalog_binding = result.manifest.get("catalog_binding")
    if isinstance(catalog_binding, Mapping):
        entry["catalog_binding"] = {
            key: (
                {
                    field: value
                    for field, value in item.items()
                    if field not in ("host_counters", "pass_counts", "source_counters")
                }
                if key == "catalog" and isinstance(item, Mapping)
                else item
            )
            for key, item in catalog_binding.items()
        }
    return entry
