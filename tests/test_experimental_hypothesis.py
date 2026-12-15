from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from joseph_mini.experimental.hypothesis import HypothesisRegistry, HypothesisSpec

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def spec():
    return HypothesisSpec(
        "mechanism", ("field",), "positive", "target", "5d", "baseline", ("fail",), ("evidence",)
    )


def test_register_then_score(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    record = registry.register(spec, registered_at=NOW)
    assert (
        registry.record_scoring(record.hypothesis_id, scored_at=NOW).hypothesis_id
        == record.hypothesis_id
    )


def test_score_without_registration_is_refused(tmp_path):
    registry = HypothesisRegistry(tmp_path)
    with pytest.raises(ValueError, match="hypothesis_not_registered:missing"):
        registry.record_scoring("missing", scored_at=NOW)
    assert not (tmp_path / "scoring.jsonl").exists()


def test_registration_after_scoring_is_refused(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    record = registry.register(spec, registered_at=NOW)
    with pytest.raises(
        ValueError, match=f"^hypothesis_registered_after_scoring:{record.hypothesis_id}$"
    ):
        registry.record_scoring(record.hypothesis_id, scored_at=NOW - timedelta(seconds=1))


def test_flipping_direction_creates_a_version(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    original = registry.register(spec, registered_at=NOW)
    revised = registry.revise(
        original.hypothesis_id, replace(spec, direction="negative"), registered_at=NOW
    )
    assert revised.parent == original.hypothesis_id and revised.version == 2
    assert revised.hypothesis_id != original.hypothesis_id
    assert registry.history()[0].spec.direction == "positive"


def test_changing_the_window_creates_a_version(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    original = registry.register(spec, registered_at=NOW)
    registry.revise(original.hypothesis_id, replace(spec, horizon="10d"), registered_at=NOW)
    assert [r.spec.horizon for r in registry.history()] == ["5d", "10d"]


def test_identical_content_is_idempotent(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    assert registry.register(spec, registered_at=NOW) == registry.register(spec, registered_at=NOW)
    assert len(registry.history()) == 1


def test_reversion_preserves_lineage_and_content_identity(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    first = registry.register(spec, registered_at=NOW)
    second = registry.revise(first.record_id, replace(spec, horizon="10d"), registered_at=NOW)
    third = registry.revise(second.record_id, spec, registered_at=NOW)
    assert len(registry.history()) == 3
    assert third.parent == second.record_id and third.version == 3
    assert third.content_id == first.content_id and third.record_id != first.record_id


def test_revision_unknown_parent_rejected_even_if_content_exists(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    registry.register(spec, registered_at=NOW)
    with pytest.raises(ValueError, match="hypothesis_not_registered:missing"):
        registry.revise("missing", spec, registered_at=NOW)


def test_history_survives_revision(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    original = registry.register(spec, registered_at=NOW)
    revised = registry.revise(
        original.hypothesis_id, replace(spec, horizon="10d"), registered_at=NOW
    )
    assert HypothesisRegistry(tmp_path).history() == [original, revised]


def test_identical_revision_across_lineages(tmp_path, spec):
    registry = HypothesisRegistry(tmp_path)
    first = registry.register(spec, registered_at=NOW)
    second = registry.register(replace(spec, mechanism="other"), registered_at=NOW)
    revised = replace(spec, horizon="20d")
    a = registry.revise(first.record_id, revised, registered_at=NOW)
    b = registry.revise(second.record_id, revised, registered_at=NOW)
    assert a.record_id != b.record_id
    assert (a.parent, b.parent) == (first.record_id, second.record_id)
    assert a.content_id == b.content_id
