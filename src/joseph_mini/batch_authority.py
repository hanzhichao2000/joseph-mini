"""Select the authority separately from market-data routing and cache discovery."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from joseph_dal._cache_store import retire_corrupt
from joseph_dal.exceptions import RevisionVerificationError
from joseph_dal.republication import validate_authority
from joseph_dal.verify import AdmittedRevision, admit_receipt_file

from joseph_mini.batch_config import BatchConfig

AUTHORITY = "contract-authority"
LOCATION = "JOSEPH_DAL_AUTHORITY"


@dataclass(frozen=True)
class Authority:
    root: Path
    revision: AdmittedRevision
    pinned: bool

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
            raise ValueError("configure dal.sources.contract-authority for published market data")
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
            raise ValueError(f"set dal.revisions.contract-authority or {LOCATION}")
        root = cache / location
        if not root.resolve().is_relative_to(cache):
            raise ValueError(f"{LOCATION} must be under the DAL cache root")

    receipt = getattr(registration.provider, "receipt_name", "receipt.json")
    namespace = cache / ("provider-" + sha256(provider_id.encode("ascii")).hexdigest())
    managed_path = (
        root.parent == namespace and not root.name.startswith(".") and root.resolve() == root
    )
    before = root.stat(follow_symlinks=False)
    try:
        revision = admit_receipt_file(root, receipt)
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
    validate_authority(revision, (), path="lineage.json")
    return Authority(root, revision, bool(pins))
