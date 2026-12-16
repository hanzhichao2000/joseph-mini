import json
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from joseph_mini.experimental._canonical import identity
from joseph_mini.experimental.holdout import (
    DiscoveryView,
    FamilySpec,
    HoldoutError,
    HoldoutRegistry,
    ScopedCache,
    confirmation_namespace,
    drop_cross_boundary_labels,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
START = date(2025, 1, 1)


@pytest.fixture
def setup(tmp_path):
    registry = HoldoutRegistry(tmp_path)
    spec = FamilySpec("goal", "target", "scope", (START, date(2025, 2, 1)), ("history",))
    family = registry.define(spec, run_id="A", defined_at=NOW)
    return registry, spec, family


def freeze(registry, family):
    return registry.freeze(
        family.family_id, ["a"], {"alpha": 0.05}, {"data": "hash"}, frozen_at=NOW
    )


def test_undefined_family_cannot_freeze_or_open(tmp_path):
    registry = HoldoutRegistry(tmp_path)
    with pytest.raises(HoldoutError, match="^holdout_not_defined:missing$"):
        registry.freeze("missing", ["a"], {}, {}, frozen_at=NOW)
    assert not (tmp_path / "families" / "missing").exists()


def test_undefined_family_cannot_open(tmp_path):
    registry = HoldoutRegistry(tmp_path)
    with pytest.raises(HoldoutError, match="^holdout_not_defined:missing$"):
        registry.open("missing", run_id="A", opened_at=NOW)
    assert not (tmp_path / "families" / "missing").exists()


def test_foreign_receipt_is_refused(setup):
    registry, spec, family = setup
    other = registry.define(replace(spec, research_goal="other"), run_id="B", defined_at=NOW)
    freeze(registry, family)
    freeze(registry, other)
    registry.open(other.family_id, run_id="B", opened_at=NOW)
    source = registry.root / "families" / other.family_id / "receipt.json"
    destination = registry.root / "families" / family.family_id / "receipt.json"
    destination.write_bytes(source.read_bytes())
    before = {path.name for path in destination.parent.iterdir()}
    receipt = destination.read_bytes()
    with pytest.raises(HoldoutError, match=f"^holdout_receipt_mismatch:{family.family_id}$"):
        registry.open(family.family_id, run_id="A", opened_at=NOW)
    assert {path.name for path in destination.parent.iterdir()} == before
    assert destination.read_bytes() == receipt == source.read_bytes()


def test_two_run_ids_one_family(setup):
    registry, spec, family = setup
    assert registry.define(spec, run_id="B", defined_at=NOW) == family


def test_different_holdout_window_different_family(setup):
    _, spec, family = setup
    assert (
        replace(spec, holdout_window=(START + timedelta(days=1), date(2025, 2, 1))).family_id
        != family.family_id
    )


def test_overlapping_request_clipped(setup, tmp_path):
    registry, _, family = setup
    calls = []

    def fetch(start, end):
        calls.append((start, end))
        return calls[-1]

    view = DiscoveryView(registry, family, fetch, cache_dir=tmp_path)
    value, receipt = view.fetch(START - timedelta(days=3), START + timedelta(days=2))
    assert receipt.clipped and receipt.served[1] < START
    assert value == calls[0] == receipt.served


def test_request_inside_holdout_refused(setup, tmp_path):
    registry, _, family = setup
    view = DiscoveryView(registry, family, lambda a, b: None, cache_dir=tmp_path)
    with pytest.raises(HoldoutError, match=f"holdout_window_locked:{family.family_id}"):
        view.fetch(START, START)


def test_cache_namespaces_disjoint(setup, tmp_path):
    registry, _, family = setup
    discovery = DiscoveryView(registry, family, lambda a, b: None, cache_dir=tmp_path).cache
    confirmation = ScopedCache(tmp_path, namespace=confirmation_namespace(family.family_id))
    discovery.put("one", b"discovery")
    confirmation.put("two", b"confirmation")
    assert confirmation.get("one") is None and discovery.get("two") is None
    assert discovery.get("one") == b"discovery" and confirmation.get("two") == b"confirmation"


def test_cross_boundary_label_dropped():
    mask, count = drop_cross_boundary_labels(
        [START - timedelta(days=3), START - timedelta(days=1)],
        [timedelta(days=1), timedelta(days=1)],
        START,
    )
    assert mask.tolist() == [True, False] and count == 1


def test_freeze_twice_same_content(setup):
    registry, _, family = setup
    assert freeze(registry, family) == freeze(registry, family)


def test_freeze_changed_candidate_refused(setup):
    registry, _, family = setup
    original = freeze(registry, family)
    with pytest.raises(HoldoutError, match=f"holdout_already_frozen:{family.family_id}"):
        registry.freeze(
            family.family_id, ["a", "b"], {"alpha": 0.05}, {"data": "hash"}, frozen_at=NOW
        )
    assert freeze(registry, family) == original


def test_missing_receipt_recovers_from_log(setup):
    registry, _, family = setup
    freeze(registry, family)
    first = registry.open(family.family_id, run_id="A", opened_at=NOW)
    path = registry.root / "families" / family.family_id / "receipt.json"
    path.unlink()
    recovered = registry.open(family.family_id, run_id="B", opened_at=NOW)
    assert recovered.confirmation_id == first.confirmation_id
    assert recovered.recovered_from_log is True
    assert path.exists()
    assert len((registry.root / "receipts.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("field", ["confirmation_id", "run_id", "opened_at"])
def test_edited_receipt_is_refused_by_every_reader(setup, field):
    registry, _, family = setup
    freeze(registry, family)
    registry.open(family.family_id, run_id="A", opened_at=NOW)
    path = registry.root / "families" / family.family_id / "receipt.json"
    data = json.loads(path.read_text())
    data[field] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(HoldoutError, match=f"^holdout_receipt_mismatch:{family.family_id}$"):
        registry.receipt(family.family_id)
    with pytest.raises(HoldoutError, match=f"^holdout_receipt_mismatch:{family.family_id}$"):
        registry.open(family.family_id, run_id="B", opened_at=NOW)


def test_coherent_receipt_edit_disagrees_with_log(setup):
    registry, _, family = setup
    freeze(registry, family)
    registry.open(family.family_id, run_id="A", opened_at=NOW)
    path = registry.root / "families" / family.family_id / "receipt.json"
    data = json.loads(path.read_text())
    data["run_id"] = "forged"
    data["confirmation_id"] = identity(
        "cfm_", {key: data[key] for key in ("family_id", "manifest_hash", "opened_at", "run_id")}
    )
    path.write_text(json.dumps(data))
    with pytest.raises(HoldoutError, match=f"^holdout_receipt_mismatch:{family.family_id}$"):
        registry.receipt(family.family_id)
    with pytest.raises(HoldoutError, match=f"^holdout_receipt_mismatch:{family.family_id}$"):
        registry.open(family.family_id, run_id="B", opened_at=NOW)


def test_changed_run_id_does_not_reopen(setup):
    registry, _, family = setup
    freeze(registry, family)
    first = registry.open(family.family_id, run_id="A", opened_at=NOW)
    assert registry.open(family.family_id, run_id="B", opened_at=NOW) == first
    assert registry.receipt(family.family_id) == first


def test_concurrent_opens_one_receipt(setup):
    registry, _, family = setup
    freeze(registry, family)
    code = """
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
import json, sys, time
import joseph_mini.experimental.holdout as module
root, family, worker = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
original = module.locked
@contextmanager
def held(*paths):
    with original(*paths):
        (root / ('acquired-' + worker)).touch()
        deadline = time.monotonic() + 15
        while not all((root / ('started-' + str(i))).exists() for i in range(2)):
            if time.monotonic() > deadline: raise RuntimeError('second worker did not start')
            time.sleep(0.01)
        time.sleep(0.2)
        yield
module.locked = held
(root / ('ready-' + worker)).touch()
while not (root / 'go').exists(): time.sleep(0.01)
start = time.monotonic_ns()
(root / ('started-' + worker)).touch()
result = module.HoldoutRegistry(root).open(family, run_id=worker, opened_at=datetime.now(UTC))
end = time.monotonic_ns()
print(json.dumps([result.confirmation_id, start, end]))
"""
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(registry.root), family.family_id, str(i)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(2)
    ]
    try:
        deadline = time.monotonic() + 20
        while not all((registry.root / f"ready-{i}").exists() for i in range(2)):
            assert time.monotonic() < deadline, "workers did not reach barrier"
            time.sleep(0.01)
        (registry.root / "go").touch()
        results = [p.communicate(timeout=20) for p in processes]
        assert all(p.returncode == 0 for p in processes), results
        observations = [json.loads(output) for output, _ in results]
        assert (
            observations[0][0]
            == observations[1][0]
            == registry.receipt(family.family_id).confirmation_id
        )
        assert max(item[1] for item in observations) < min(item[2] for item in observations)
        assert all((registry.root / f"acquired-{i}").exists() for i in range(2))
        assert len(list((registry.root / "families" / family.family_id).glob("receipt.json"))) == 1
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()


def test_crash_before_reply_resumes_same_confirmation(setup):
    registry, _, family = setup
    freeze(registry, family)
    code = """
from pathlib import Path
from datetime import datetime, UTC
import sys, os
import joseph_mini.experimental.holdout as module
original = module.atomic_write
def crash(path, value):
    original(path, value)
    if path.name == 'receipt.json': os._exit(1)
module.atomic_write = crash
module.HoldoutRegistry(Path(sys.argv[1])).open(sys.argv[2], run_id='A', opened_at=datetime.now(UTC))
raise AssertionError('open returned')
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(registry.root), family.family_id],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 1 and result.stdout == ""
    stored = registry.receipt(family.family_id)
    assert stored is not None
    code = "from pathlib import Path; from datetime import datetime, UTC; from joseph_mini.experimental.holdout import HoldoutRegistry; import sys; print(HoldoutRegistry(Path(sys.argv[1])).open(sys.argv[2], run_id='B', opened_at=datetime.now(UTC)).confirmation_id)"
    resumed = subprocess.run(
        [sys.executable, "-c", code, str(registry.root), family.family_id],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    assert resumed.stdout.strip() == stored.confirmation_id


@pytest.mark.parametrize("field", ["candidates", "data_pins", "manifest_hash"])
def test_tampered_manifest_refused(setup, field):
    registry, _, family = setup
    freeze(registry, family)
    path = registry.root / "families" / family.family_id / "frozen.json"
    data = json.loads(path.read_text())
    data[field] = {
        "candidates": ["changed"],
        "data_pins": {"data": "changed"},
        "manifest_hash": "changed",
    }[field]
    path.write_text(json.dumps(data))
    with pytest.raises(HoldoutError, match=f"holdout_manifest_tampered:{family.family_id}"):
        registry.open(family.family_id, run_id="A", opened_at=NOW)
    assert registry.receipt(family.family_id) is None


def test_existing_receipt_hash_mismatch_refused(setup):
    registry, _, family = setup
    freeze(registry, family)
    registry.open(family.family_id, run_id="A", opened_at=NOW)
    path = registry.root / "families" / family.family_id / "receipt.json"
    data = json.loads(path.read_text())
    data["manifest_hash"] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(HoldoutError, match=f"holdout_receipt_mismatch:{family.family_id}"):
        registry.open(family.family_id, run_id="B", opened_at=NOW)


def test_freeze_after_open_refused(setup):
    registry, _, family = setup
    freeze(registry, family)
    registry.open(family.family_id, run_id="A", opened_at=NOW)
    with pytest.raises(HoldoutError, match=f"holdout_already_opened:{family.family_id}"):
        freeze(registry, family)


def test_receipt_without_manifest_invalid(setup):
    registry, _, family = setup
    freeze(registry, family)
    registry.open(family.family_id, run_id="A", opened_at=NOW)
    (registry.root / "families" / family.family_id / "frozen.json").unlink()
    with pytest.raises(HoldoutError, match=f"holdout_state_invalid:{family.family_id}"):
        registry.open(family.family_id, run_id="B", opened_at=NOW)


def test_open_before_freeze_refused(setup):
    registry, _, family = setup
    with pytest.raises(HoldoutError, match=f"holdout_not_frozen:{family.family_id}"):
        registry.open(family.family_id, run_id="A", opened_at=NOW)
