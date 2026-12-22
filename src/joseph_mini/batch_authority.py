"""Select the authority separately from market-data routing and cache discovery."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from joseph_api import RevisionRecord
from joseph_dal._cache_store import retire_corrupt
from joseph_dal.exceptions import RevisionVerificationError
from joseph_dal.preflight import PreflightResult
from joseph_dal.republication import validate_authority
from joseph_dal.verify import AdmittedRevision, admit_receipt_file

from joseph_mini.batch_config import BatchConfig

AUTHORITY = "future-contract-authority"
LOCATION = "JOSEPH_DAL_AUTHORITY"


@dataclass(frozen=True)
class Authority:
    root: Path
    revision: AdmittedRevision
    pinned: bool
    expected_record: RevisionRecord | None = None

    def provenance(self) -> dict[str, Any]:
        return {
            "capability": AUTHORITY,
            "pinned": self.pinned,
            "receipt": self.revision.record.model_dump(mode="json"),
        }


def resolve_authority(
    config: BatchConfig,
    providers: Mapping[str, Any],
    base_dir: Path,
    cache: Path,
    governed: frozenset[str],
) -> Authority | None:
    """Verify the receipt before planning. Only explicitly managed corrupt entries may retire."""
    sources = config.dal.sources
    if AUTHORITY not in sources:
        if any(
            getattr(providers[name].provider, "published_only", False) is True
            for capability in governed.intersection(sources)
            for name in sources[capability]
        ):
            raise ValueError(
                "configure dal.sources.future-contract-authority for published market data"
            )
        return None

    (provider_id,) = sources[AUTHORITY]
    registration = providers[provider_id]
    declaration = registration.capabilities.get(AUTHORITY)
    if declaration is None or registration.transports != ("file",):
        raise ValueError("configure one file provider for contract-authority")
    pins = config.dal.revisions.get(AUTHORITY)
    if pins:
        root = base_dir / pins[0]
    else:
        location = os.environ.get("JOSEPH_DAL_AUTHORITY")
        if not location:
            raise ValueError(f"set dal.revisions.future-contract-authority or {LOCATION}")
        root = cache / location
        if not root.resolve().is_relative_to(cache):
            raise ValueError(f"{LOCATION} must be under the DAL cache root")

    receipt = getattr(registration.provider, "receipt_name", "receipt.json")
    namespace = cache / ("provider-" + sha256(provider_id.encode("ascii")).hexdigest())
    managed_path = (
        root.parent == namespace and not root.name.startswith(".") and root.resolve() == root
    )
    expected = None
    if expected_path := getattr(config.dal, "expected_records", {}).get(AUTHORITY):
        from joseph_mini.batch_pin import read_expected_record

        expected = read_expected_record(base_dir / expected_path, [root], [provider_id], providers)
    before = root.stat(follow_symlinks=False)
    try:
        revision = admit_receipt_file(root, receipt, expected)
    except RevisionVerificationError:
        if managed_path and os.path.samestat(before, root.stat(follow_symlinks=False)):
            # DAL checks its ownership marker and re-verifies corruption under lock.
            retire_corrupt(root, receipt, declaration.source, declaration.schema_version, AUTHORITY)
        raise
    if (revision.record.source, revision.record.schema_version) != (
        declaration.source,
        declaration.schema_version,
    ):
        raise ValueError("authority receipt does not match its provider")
    validate_authority(revision, (), path="lineage.json", expected_record=expected)
    return Authority(root, revision, bool(pins), expected)


def _check_selected_spot_authority(
    config: BatchConfig,
    providers: Mapping[str, Any],
    selected: str,
    result: PreflightResult,
    authority: Authority | None,
    base_dir: Path,
) -> None:
    """Bind selected index data to lineage without governing standalone spot."""
    from joseph_mini.batch import _GOVERNED, _validate_window_authority
    from joseph_mini.batch_pin import read_expected_record
    from joseph_mini.batch_providers import BatchError

    provider = providers[selected].provider
    index_ids = {"index-bars-5m", "index-bar-minute"}
    # File scopes wrap a revision; in-memory revisions carry their own record.
    records = tuple(getattr(item, "revision", item).record for item in result.revisions)
    admitted_ids = {record.capability_id for record in records}
    legacy_id = getattr(provider, "legacy_capability_id", None)
    recorded_index = bool(admitted_ids & index_ids)
    if (recorded_index or legacy_id in index_ids) and (
        len(admitted_ids) != 1 or (legacy_id is not None and admitted_ids != {legacy_id})
    ):
        raise BatchError("index source identity mismatch")
    marker = getattr(provider, "legacy_adapter", None)
    trusted_index = (
        legacy_id in index_ids
        and isinstance(marker, dict)
        and isinstance(marker.get("id"), str)
        and bool(marker["id"])
    )
    futures_window = authority is not None and bool(_GOVERNED.intersection(config.dal.sources))
    if not recorded_index and not futures_window:
        return
    if authority is None:
        raise BatchError("index source requires future-contract-authority")
    if not trusted_index and getattr(provider, "published_only", False) is True:
        revisions = config.dal.revisions.get("spot-bar-minute", ())
        expected_path = config.dal.expected_records.get("spot-bar-minute")
        if len(revisions) != 1 or expected_path is None:
            raise BatchError(
                "ambiguous published spot-bar-minute source in futures authority window"
            )
        root = base_dir / revisions[0]
        expected = read_expected_record(base_dir / expected_path, [root], [selected], providers)
        if expected.capability_id not in index_ids or records != (expected,):
            raise BatchError(
                "ambiguous published spot-bar-minute source in futures authority window"
            )
    _validate_window_authority(
        authority.revision,
        [result],
        lineage_path="lineage.json",
        expected_record=authority.expected_record,
    )
