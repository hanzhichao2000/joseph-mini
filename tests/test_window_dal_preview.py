import inspect
import json
from datetime import UTC, date, datetime, time
from hashlib import sha256
from types import ModuleType, SimpleNamespace

import pytest
from joseph_dal import (
    AdmissionContext,
    AdmissionRequest,
    CapabilityDeclaration,
    CoverageCell,
    admit_capabilities,
    discover_batch_providers,
)
from joseph_dal.batch import select_preflight
from joseph_dal.coverage import Coverage

from joseph_mini import batch
from joseph_mini.batch_admission import AdmissionState, TrackedWindow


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
    result = admit_capabilities(
        AdmissionRequest(
            demands={"daily": {first, missing}},
            sources={"daily": ["fixture"]},
            providers=providers,
            work_dir=tmp_path / "work",
            base_dir=tmp_path,
            cache_dir=cache,
            allow_partial=True,
            read_policy="local_first",
            context=AdmissionContext(corporate_actions=False),
        )
    )
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={"daily": ["fixture"]},
            revisions={},
            replay_manifests={},
            expected_records={},
            providers={},
            corporate_actions=None,
        )
    )
    state = AdmissionState(
        config=config, providers=providers, base_dir=tmp_path, cache_dir=cache, manifests={}
    )
    state.windows["daily"] = TrackedWindow(state, "daily", result.window("daily"))
    state.window_mode = True
    provider, admitted = state.scope_window("daily", {first})
    assert provider == "fixture"
    assert [event for _, event in batch._merged_events("daily", admitted)] == [{"value": 1}]
    with pytest.raises(batch.BatchError, match="required cells missing"):
        state.scope_window("daily", {missing})
