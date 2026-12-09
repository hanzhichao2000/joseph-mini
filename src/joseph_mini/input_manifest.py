"""Build strict replay inputs from retained, verified cache receipts."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

from joseph_dal import CoverageCell
from joseph_dal.batch import BatchProviderRegistration, _BatchSource
from joseph_dal.preflight import _check_cache_overlap
from joseph_dal.verify import AdmittedRevision, admit_receipt_file


def _cells(cells: Iterable[CoverageCell]) -> list[dict[str, str | None]]:
    rows = [
        {
            "capability_id": c.capability_id,
            "day": c.day.isoformat() if c.day else None,
            "symbol": c.symbol,
        }
        for c in cells
    ]
    return sorted(rows, key=lambda c: (c["capability_id"] or "", c["day"] or "", c["symbol"] or ""))


def build_input_manifest(
    cache_dir: Path,
    provider_id: str,
    capability: str,
    demand: Iterable[CoverageCell],
    *,
    work_dir: Path,
    providers: Mapping[str, BatchProviderRegistration],
) -> dict[str, Any]:
    """Scan retained receipts once; never acquire or rewrite their pin identities."""
    requested = frozenset(demand)
    if not requested or any(c.capability_id != capability for c in requested):
        raise ValueError("demand must be nonempty and match the capability")
    registration = providers[provider_id]
    declaration = registration.capabilities[capability]
    namespace = cache_dir / f"provider-{sha256(provider_id.encode('ascii')).hexdigest()}"
    if namespace.is_symlink() or not namespace.is_dir():
        raise ValueError("provider cache namespace must be a real directory")
    source = _BatchSource(registration, declaration, "strict_local", work_dir, work_dir)
    source._check_offline_methods(cached=False)
    candidates: list[tuple[Path, AdmittedRevision, frozenset[CoverageCell]]] = []
    for root in sorted(namespace.iterdir()):
        if root.is_symlink() or not root.is_dir() or root.name.startswith("."):
            continue
        revision = admit_receipt_file(root, source.receipt_name)
        record = revision.record
        if (record.source, record.schema_version, record.capability_id) != (
            declaration.source,
            declaration.schema_version,
            capability,
        ):
            continue
        if not source.compatible(revision):
            continue
        coverage = source.coverage(revision)
        eligible = coverage.cells & requested if coverage.supported else frozenset()
        if eligible:
            for _, previous, previous_cells in candidates:
                if overlap := eligible & previous_cells:
                    _check_cache_overlap(source, previous, revision, overlap)
            candidates.append((root.resolve(), revision, eligible))
    remaining = set(requested)
    rows = []
    for root, revision, eligible in candidates:
        scope = eligible & remaining
        if scope:
            rows.append(
                {
                    "root": str(root),
                    "record": json.loads(revision.record.to_json()),
                    "scope": _cells(scope),
                }
            )
            remaining.difference_update(scope)
    if remaining:
        raise ValueError(f"uncovered cells: {_cells(remaining)}")
    return {
        "status": "success",
        "source": declaration.source,
        "schema_version": declaration.schema_version,
        "capability_id": capability,
        "demand": _cells(requested),
        "revisions": rows,
    }
