"""Validate independent expected records for pinned data revisions."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from joseph_api import RevisionRecord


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
