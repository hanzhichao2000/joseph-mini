"""Validate independent expected records for pinned data revisions."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from joseph_api import RevisionRecord
from joseph_dal.preflight import PreflightResult


def read_expected_record(
    path: Path,
    revisions: Sequence[Path],
    provider_ids: Sequence[str],
    providers: Mapping[str, Any],
) -> RevisionRecord:
    """Reject a revision-local expectation or an alias of its provider receipt."""
    expected = path.resolve(strict=True)
    for revision in revisions:
        root = revision.resolve(strict=True)
        if expected.is_relative_to(root):
            raise ValueError("expected record must be outside its revision")
        for provider_id in provider_ids:
            registration = providers[provider_id]
            receipt_name = getattr(registration.provider, "receipt_name", "receipt.json")
            if expected.samefile(root / receipt_name):
                raise ValueError("expected record must be independent of the receipt")
    return RevisionRecord.model_validate_json(expected.read_text())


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
    return entry
