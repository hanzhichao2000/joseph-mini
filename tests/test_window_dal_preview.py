import inspect
import json
from datetime import UTC, date, datetime, time
from hashlib import sha256
from types import ModuleType

import pytest
from joseph_dal import CapabilityDeclaration, CoverageCell, discover_batch_providers
from joseph_dal.batch import select_preflight
from joseph_dal.coverage import Coverage

from joseph_mini import batch


@pytest.mark.skipif(
    "allow_partial" not in inspect.signature(select_preflight).parameters,
    reason="requires DAL partial admission",
)
def test_window_uses_real_dal_partial_admission_without_acquisition(tmp_path, monkeypatch):
    from joseph_api import RevisionFile, RevisionRecord

    first = CoverageCell("daily", date(2025, 1, 2), "A")
    missing = CoverageCell("daily", date(2025, 1, 3), "A")

    class FileProvider:
        provider_id = "fixture"
        transports = ("file",)
        capabilities = (
            CapabilityDeclaration(
                capability_id="daily", schema_version="1", source="fixture", history_mode="by_date"
            ),
        )

        @staticmethod
        def compatible(revision):
            return True

        @staticmethod
        def closed_week_before():
            return date(2025, 1, 6)

        @staticmethod
        def coverage(revision):
            return Coverage("fixture", "1", frozenset({first}), True)

        @staticmethod
        def iter_events(revision, capability):
            with revision.open_verified("data") as data:
                yield first, datetime.combine(first.day, time(), UTC), json.load(data)

        def acquire(self, demand, *, target_dir):
            pytest.fail("partial selection must not acquire")

    cache = tmp_path / "cache"
    root = cache / f"provider-{sha256(b'fixture').hexdigest()}" / "revision"
    root.mkdir(parents=True)
    payload = b'{"value":1}'
    (root / "data").write_bytes(payload)
    files = (RevisionFile(path="data", size=len(payload), digest=sha256(payload).hexdigest()),)
    record = RevisionRecord(
        capability_id="daily",
        schema_version="1",
        source="fixture",
        revision_id="one",
        files=files,
        content_digest=RevisionRecord.compute_content_digest("daily", "1", "fixture", files),
    )
    (root / "receipt.json").write_text(record.to_json())
    module = ModuleType("fixture")
    module.DAL_PROVIDERS = {"fixture": FileProvider}
    providers = discover_batch_providers([module])
    window = batch._WindowAdmission(
        "daily",
        {first, missing},
        ["fixture"],
        providers,
        work_dir=tmp_path / "work",
        cache_dir=cache,
    )
    provider, result = window.select({first})
    assert provider == "fixture"
    assert [event for _, event in batch._merged_events("daily", result)] == [{"value": 1}]
    with pytest.raises(batch.BatchError, match="required cells missing"):
        window.select({missing})
