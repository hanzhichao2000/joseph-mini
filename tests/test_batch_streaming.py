from collections import Counter
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

import pytest
from joseph_dal import CoverageCell, Window, publish_revision
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision, open_stream
from joseph_dal.verify import admit_receipt_file

from joseph_mini.batch import _decode

CAPABILITY = "example-bars"
DAY = date(2025, 1, 2)


@pytest.fixture
def overlapping_revisions(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples" / "batch-fixture")
    )
    from batch_fixture import FixtureProvider, _Rows

    class Decoders:
        def __init__(self):
            self.reads = Counter()
            self.active = set()
            self.fail_on = None

        def iter_events(self, revision, capability):
            revision_id = revision.record.revision_id
            self.active.add(revision_id)
            try:
                if revision_id == self.fail_on:
                    raise ValueError("unreadable revision")
                for item in FixtureProvider.iter_events(revision, capability):
                    self.reads[revision_id] += 1
                    yield item
            finally:
                self.active.remove(revision_id)

    decoders = Decoders()
    revisions = []
    manifest = []
    for subject, rows in (
        ("A", [(0, "a0"), (2, "omit"), (3, "a1"), (3, "a2"), (6, "a3")]),
        ("B", [(1, "b0"), (3, "b1"), (5, "b2")]),
    ):
        records = [
            {
                "day": DAY.isoformat(),
                "timestamp": f"{DAY}T09:{minute:02d}:00+00:00",
                "subject": subject if label != "omit" else "outside-scope",
                "label": label,
            }
            for minute, label in rows
        ]
        root = tmp_path / subject
        publish_revision(
            _Rows(records),
            CAPABILITY,
            Window(start=DAY, end=DAY),
            root,
            receipt_name="receipt.json",
        )
        revision = admit_receipt_file(root, "receipt.json")
        cell = CoverageCell(CAPABILITY, DAY, subject)
        revisions.append(ScopedRevision(revision, frozenset({cell}), decoders))
        manifest.append(
            {
                "record": revision.record.model_dump(mode="json"),
                "scope": [{"capability_id": CAPABILITY, "day": DAY.isoformat(), "symbol": subject}],
            }
        )
    # Make admission order differ from the order used to break equal timestamps.
    revisions.sort(key=lambda item: item.revision.record.revision_id, reverse=True)
    return PreflightResult(tuple(revisions), [], {"revisions": manifest}), decoders


def test_decode_merges_overlapping_scopes_lazily_in_legacy_order(overlapping_revisions):
    admitted, decoders = overlapping_revisions
    events, source = _decode(CAPABILITY, "fixture", admitted)
    assert not decoders.reads, "returning the stream must not decode any rows"
    with closing(events):
        first = next(events)
        assert first["label"] == "a0"
        assert list(decoders.reads.values()) == [1, 1]
        actual = [first, *events]
    assert not decoders.active

    # Reference: drain each scoped revision in ID order, then stable-sort by time.
    legacy = []
    for revision in reversed(admitted.revisions):
        stream = open_stream((revision,), CAPABILITY)
        with closing(stream):
            while stream.peek() is not None:
                legacy.append(stream.next())
    assert actual == sorted(legacy, key=lambda row: datetime.fromisoformat(row["timestamp"]))
    assert Counter(row["label"] for row in actual) == Counter(
        ["a0", "a1", "a2", "a3", "b0", "b1", "b2"]
    )
    assert [row["revision_id"] for row in source["revisions"]] == sorted(decoders.reads)


@pytest.mark.parametrize("error", [None, RuntimeError, KeyboardInterrupt])
def test_decode_releases_all_decoders_when_consumption_stops(overlapping_revisions, error):
    admitted, decoders = overlapping_revisions
    events, _ = _decode(CAPABILITY, "fixture", admitted)

    def consume():
        with closing(events):
            assert next(events)["label"] == "a0"
            assert len(decoders.active) == 2
            if error is not None:
                raise error()

    if error is None:
        consume()
    else:
        with pytest.raises(error):
            consume()
    assert not decoders.active


def test_decode_releases_earlier_decoder_when_later_one_fails(overlapping_revisions):
    admitted, decoders = overlapping_revisions
    decoders.fail_on = admitted.revisions[0].revision.record.revision_id
    events, _ = _decode(CAPABILITY, "fixture", admitted)
    with closing(events), pytest.raises(ValueError, match="unreadable revision"):
        next(events)
    assert not decoders.active
    assert decoders.reads == {admitted.revisions[1].revision.record.revision_id: 1}


def test_decode_empty_admission():
    events, _ = _decode(CAPABILITY, "fixture", PreflightResult((), [], {"revisions": []}))
    with closing(events):
        assert list(events) == []
