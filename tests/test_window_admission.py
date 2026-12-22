from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from types import SimpleNamespace

import pytest
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import CoverageCell
from joseph_dal.preflight import PreflightResult
from joseph_dal.republication import authority_lineage
from joseph_dal.streaming import ScopedRevision
from joseph_dal.verify import admit_receipt_file

from joseph_mini import batch


@dataclass(frozen=True)
class Record:
    revision_id: str

    def model_dump(self, *, mode):
        assert mode == "json"
        return {"source": "fixture", "revision_id": self.revision_id, "content_digest": "digest"}


def test_window_selection_defers_gaps_preserves_priority_and_records_selected_receipts(
    tmp_path, monkeypatch
):
    first = CoverageCell("bars", date(2025, 1, 2), "IF")
    second = CoverageCell("bars", date(2025, 1, 3), "IF")
    missing = CoverageCell("bars", date(2025, 1, 4), "IF")
    calls = []

    def select(cells, priority, providers, **kwargs):
        assert kwargs["allow_partial"] is True
        assert set(cells) == {first, second, missing}
        provider = priority[0]
        calls.append(provider)
        covered = {first} if provider == "first" else {first, second}
        revision = SimpleNamespace(record=Record(provider))
        return provider, SimpleNamespace(
            manifest={"cache": {"effective": True, "source": "configuration"}},
            revisions=(ScopedRevision(revision, frozenset(covered), object()),),
            gaps=frozenset(set(cells) - covered),
        )

    monkeypatch.setattr(batch, "select_preflight", select)
    window = batch._WindowAdmission(
        "bars",
        {first, second, missing},
        ["first", "second"],
        {},
        work_dir=tmp_path / "work",
        cache_dir=tmp_path / "cache",
    )
    provider, result = window.select({first})
    assert result.manifest["cache"]["source"] == "configuration"
    assert provider == "first"
    assert result.revisions[0].scope == {first}
    assert batch._provenance("bars", provider, result)["revisions"][0]["revision_id"] == "first"
    assert batch._window_provenance("bars", provider, result, window)["revisions"][0][
        "receipt"
    ] == {
        "source": "fixture",
        "revision_id": "first",
        "content_digest": "digest",
    }
    provider, result = window.select({first, second})
    assert provider == "second"
    assert result.revisions[0].scope == {first, second}
    assert batch._provenance("bars", provider, result)["revisions"][0]["revision_id"] == "second"
    with pytest.raises(batch.BatchError, match="required cells missing"):
        window.select({missing})
    _, first_read = window.select({first})
    _, repeated_read = window.select({first})
    first_revision = first_read.manifest["revisions"][0]
    repeated_revision = repeated_read.manifest["revisions"][0]
    first_provenance = batch._window_provenance("bars", "first", first_read, window)
    repeated_provenance = batch._window_provenance("bars", "first", repeated_read, window)
    receipt = first_provenance["revisions"][0]["receipt"]
    assert receipt is repeated_provenance["revisions"][0]["receipt"]
    assert receipt == first_revision["record"] == repeated_revision["record"]
    assert receipt is not first_revision["record"]
    assert first_revision["record"] is not repeated_revision["record"]
    assert first_revision["scope"] is not repeated_revision["scope"]
    assert calls == ["first", "second"]


def test_window_select_caches_record_dump_without_sharing_manifest_row_dict(tmp_path, monkeypatch):
    first = CoverageCell("bars", date(2025, 1, 2), "IF")
    dump_calls = []

    class CountingRecord(Record):
        def model_dump(self, *, mode):
            dump_calls.append(mode)
            return super().model_dump(mode=mode)

    revision = SimpleNamespace(record=CountingRecord("first"))
    admitted = SimpleNamespace(
        manifest={},
        revisions=(ScopedRevision(revision, frozenset({first}), object()),),
        gaps=frozenset(),
    )
    monkeypatch.setattr(batch, "select_preflight", lambda *args, **kwargs: ("first", admitted))
    window = batch._WindowAdmission(
        "bars", {first}, ["first"], {}, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
    reads = [window.select({first})[1] for _ in range(5)]
    receipt = batch._window_provenance("bars", "first", reads[0], window)["revisions"][0]["receipt"]
    other = batch._window_provenance("bars", "first", reads[1], window)["revisions"][0]["receipt"]
    first_record = reads[0].manifest["revisions"][0]["record"]
    second_record = reads[1].manifest["revisions"][0]["record"]
    assert dump_calls == ["json"]
    assert receipt is other
    assert receipt is not first_record and first_record is not second_record
    assert receipt == first_record == second_record


def test_window_does_not_combine_providers_or_ignore_admission_errors(tmp_path, monkeypatch):
    first = CoverageCell("bars", date(2025, 1, 2), "IF")
    second = CoverageCell("bars", date(2025, 1, 3), "IF")

    def select(cells, priority, providers, **kwargs):
        cell = first if priority[0] == "first" else second
        revision = SimpleNamespace(record=Record(priority[0]))
        return priority[0], SimpleNamespace(
            revisions=(ScopedRevision(revision, frozenset({cell}), object()),),
            gaps=frozenset(set(cells) - {cell}),
        )

    monkeypatch.setattr(batch, "select_preflight", select)
    window = batch._WindowAdmission(
        "bars",
        {first, second},
        ["first", "second"],
        {},
        work_dir=tmp_path / "work",
        cache_dir=tmp_path / "cache",
    )
    with pytest.raises(batch.BatchError, match="required cells missing"):
        window.select({first, second})

    def conflict(*args, **kwargs):
        raise ValueError("overlap conflict")

    monkeypatch.setattr(batch, "select_preflight", conflict)
    with pytest.raises(batch.BatchError, match="data access failed"):
        batch._WindowAdmission(
            "bars",
            {first, second},
            ["first", "second"],
            {},
            work_dir=tmp_path / "work",
            cache_dir=tmp_path / "cache",
        )


def test_window_does_not_admit_shadowed_provider(tmp_path, monkeypatch):
    cell = CoverageCell("bars", date(2025, 1, 2), "IF")
    calls = []

    def select(cells, priority, providers, **kwargs):
        calls.append(priority[0])
        revision = SimpleNamespace(record=Record(priority[0]))
        return priority[0], SimpleNamespace(
            revisions=(ScopedRevision(revision, frozenset(cells), object()),), gaps=frozenset()
        )

    monkeypatch.setattr(batch, "select_preflight", select)
    batch._WindowAdmission(
        "bars",
        {cell},
        ["first", "second"],
        {},
        work_dir=tmp_path / "work",
        cache_dir=tmp_path / "cache",
    )
    assert calls == ["first"]


def test_catalog_projection_reads_each_revision_once_and_uses_the_coverage_cell(tmp_path):
    capability = "future-contract-catalog"
    first = CoverageCell(capability, date(2025, 1, 2), "CFFEX.IF")
    second = CoverageCell(capability, date(2025, 1, 3), "CFFEX.IF")
    empty = CoverageCell(capability, second.day, "CFFEX.IM")
    outside = CoverageCell(capability, date(2025, 1, 4), "CFFEX.IF")
    stamp = datetime(2024, 12, 31, tzinfo=UTC)
    calls = []

    def revision(name):
        root = tmp_path / name
        root.mkdir()
        payload = b"catalog"
        (root / "catalog.json").write_bytes(payload)
        files = (
            RevisionFile(
                path="catalog.json", size=len(payload), digest=sha256(payload).hexdigest()
            ),
        )
        record = RevisionRecord(
            capability_id=capability,
            schema_version="1",
            source="fixture",
            revision_id=name,
            files=files,
            content_digest=RevisionRecord.compute_content_digest(capability, "1", "fixture", files),
        )
        (root / "receipt.json").write_text(record.to_json())
        return admit_receipt_file(root, "receipt.json")

    class ScopedProvider:
        def iter_events_scoped(self, revision, capability, *, cells):
            calls.append((revision.record.revision_id, cells))
            yield first, stamp, {"product": first.symbol, "symbol": "IF2501"}
            yield second, stamp, {"product": second.symbol, "symbol": "IF2502"}

    class FallbackProvider:
        def iter_events(self, revision, capability):
            calls.append((revision.record.revision_id, None))
            yield second, stamp, {"product": second.symbol, "symbol": "IF2503"}
            yield outside, stamp, {"product": outside.symbol, "symbol": "IF2504"}

    window = SimpleNamespace(
        capability=capability,
        candidates=[
            (
                "first",
                PreflightResult(
                    (
                        ScopedRevision(
                            revision("first"), frozenset({first, second, empty}), ScopedProvider()
                        ),
                    ),
                    [],
                    {},
                ),
                frozenset(),
            ),
            (
                "fallback",
                PreflightResult(
                    (
                        ScopedRevision(
                            revision("fallback"), frozenset({second}), FallbackProvider()
                        ),
                    ),
                    [],
                    {},
                ),
                frozenset({first, empty}),
            ),
        ],
    )

    assert batch._catalog_observation_superset(window) == {
        CoverageCell("contract-observation", first.day, "IF2501"),
        CoverageCell("contract-observation", second.day, "IF2502"),
        CoverageCell("contract-observation", second.day, "IF2503"),
    }
    assert calls == [("first", {first, second, empty}), ("fallback", None)]


def test_weight_reads_resolve_each_session_when_requested(tmp_path, monkeypatch):
    first = CoverageCell("bars", date(2025, 1, 2), "IF")
    second = CoverageCell("bars", date(2025, 1, 3), "IF")

    def select(cells, priority, providers, **kwargs):
        covered = {first} if priority[0] == "first" else {second}
        revision = SimpleNamespace(record=Record(priority[0]))
        return priority[0], SimpleNamespace(
            manifest={},
            revisions=(ScopedRevision(revision, frozenset(covered), object()),),
            gaps=frozenset(set(cells) - covered),
        )

    monkeypatch.setattr(batch, "select_preflight", select)
    window = batch._WindowAdmission(
        "bars",
        {first, second},
        ["first", "second"],
        {},
        work_dir=tmp_path / "work",
        cache_dir=tmp_path / "cache",
    )
    inputs = batch._WeightInputs({}, {}, {}, (), {"bars": window}, [])

    def events(capability, result, cells=None):
        for item in result.revisions:
            for cell in item.scope:
                yield cell.day, item.revision.record.revision_id

    monkeypatch.setattr(batch, "_merged_events", events)
    assert list(batch._weight_events(inputs, "bars", {first, second})) == [
        (first.day, "first"),
        (second.day, "second"),
    ]
    assert [item["provider"] for item in inputs.provenance] == ["first", "second"]
    assert [item["revisions"][0]["receipt"]["revision_id"] for item in inputs.provenance] == [
        "first",
        "second",
    ]


def test_optional_weight_gap_is_deferred_until_the_cell_is_required(tmp_path, monkeypatch):
    first = CoverageCell("bars", date(2025, 1, 2), "IF")
    missing = CoverageCell("bars", date(2025, 1, 3), "IF")

    def select(cells, priority, providers, **kwargs):
        revision = SimpleNamespace(record=Record("first"))
        return "first", SimpleNamespace(
            manifest={},
            revisions=(ScopedRevision(revision, frozenset({first}), object()),),
            gaps=frozenset({missing}),
        )

    monkeypatch.setattr(batch, "select_preflight", select)
    window = batch._WindowAdmission(
        "bars",
        {first, missing},
        ["first"],
        {},
        work_dir=tmp_path / "work",
        cache_dir=tmp_path / "cache",
    )
    inputs = batch._WeightInputs({}, {}, {}, (), {"bars": window}, [])

    def events(capability, result, cells=None):
        yield first.day, "available"

    monkeypatch.setattr(batch, "_merged_events", events)
    assert list(batch._weight_events(inputs, "bars", {first, missing}, optional=True)) == [
        (first.day, "available")
    ]
    with pytest.raises(batch.BatchError, match="required cells missing"):
        list(batch._weight_events(inputs, "bars", {missing}))


def test_authority_checks_selected_fragment_records_and_records_receipt(tmp_path, monkeypatch):
    def revision(name, capability, payload):
        root = tmp_path / name
        root.mkdir()
        (root / "lineage.json").write_bytes(payload)
        files = (
            RevisionFile(
                path="lineage.json", size=len(payload), digest=sha256(payload).hexdigest()
            ),
        )
        record = RevisionRecord(
            capability_id=capability,
            schema_version="1",
            source="fixture",
            revision_id=name,
            files=files,
            content_digest=RevisionRecord.compute_content_digest(capability, "1", "fixture", files),
        )
        (root / "receipt.json").write_text(record.to_json())
        return admit_receipt_file(root, "receipt.json")

    first = revision("first", "bars", b"first")
    second = revision("second", "bars", b"second")
    authority = revision(
        "authority", "future-contract-authority", authority_lineage([first.record])
    )
    cell = CoverageCell("bars", date(2025, 1, 2), "IF")

    def selected(*revisions):
        return PreflightResult(
            tuple(ScopedRevision(item, frozenset({cell}), object()) for item in revisions), [], {}
        )

    provenance = batch._validate_window_authority(
        authority, [selected(first)], lineage_path="lineage.json"
    )
    assert provenance["pinned"] is False
    assert provenance["receipt"] == authority.record.model_dump(mode="json")
    with pytest.raises(batch.BatchError, match="invalid contract authority"):
        batch._validate_window_authority(
            authority, [selected(first, second)], lineage_path="lineage.json"
        )

    second_cell = CoverageCell("bars", date(2025, 1, 3), "IF")

    def partial(cells, priority, providers, **kwargs):
        source, scope = (first, {cell}) if priority[0] == "first" else (second, {second_cell})
        return priority[0], SimpleNamespace(
            revisions=(ScopedRevision(source, frozenset(scope), object()),),
            gaps=frozenset(set(cells) - scope),
        )

    monkeypatch.setattr(batch, "select_preflight", partial)
    window = batch._WindowAdmission(
        "bars",
        {cell, second_cell},
        ["first", "second"],
        {},
        work_dir=tmp_path / "work",
        cache_dir=tmp_path / "cache",
    )
    decision_called = False
    with pytest.raises(batch.BatchError, match="invalid contract authority"):
        batch._validate_window_authority(
            authority, [result for _, result, _ in window.candidates], lineage_path="lineage.json"
        )
        decision_called = True
    assert not decision_called
