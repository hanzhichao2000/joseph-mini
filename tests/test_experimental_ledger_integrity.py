import subprocess
import sys
from datetime import date

import pytest

from joseph_mini.experimental.hypothesis import HypothesisRegistry
from joseph_mini.experimental.trials import SelectionTask, TrialLedger


def test_concurrent_processes_register_without_lost_records(tmp_path):
    script = """
import sys
from datetime import UTC, datetime
from pathlib import Path
from joseph_mini.experimental.hypothesis import HypothesisRegistry, HypothesisSpec
r = HypothesisRegistry(Path(sys.argv[1]))
for i in range(25):
    s = HypothesisSpec(f"mechanism-{sys.argv[2]}-{i}", ("f",), "positive", "t", "5d", "b", ("f",), ("e",))
    r.register(s, registered_at=datetime(2026, 1, 1, tzinfo=UTC))
"""
    processes = [
        subprocess.Popen([sys.executable, "-c", script, str(tmp_path), str(i)]) for i in range(2)
    ]
    assert [process.wait(timeout=30) for process in processes] == [0, 0]
    assert len(HypothesisRegistry(tmp_path).history()) == 50


def test_truncated_registry_fails_closed(tmp_path):
    from joseph_mini.experimental.hypothesis import LedgerTruncated

    (tmp_path / "hypotheses.jsonl").write_text('{"partial":')
    with pytest.raises(LedgerTruncated, match="hypotheses.jsonl"):
        HypothesisRegistry(tmp_path).history()


def test_truncated_trial_history_fails_closed(tmp_path):
    from joseph_mini.experimental.hypothesis import LedgerTruncated

    registry = HypothesisRegistry(tmp_path / "registry")
    task = SelectionTask("g", "t", "s", (date(2025, 1, 1), date(2025, 2, 1)), (), "s", 1)
    ledger = TrialLedger(tmp_path / "ledgers", task, registry)
    (ledger.root / "trials.jsonl").write_text('{"partial":')
    with pytest.raises(LedgerTruncated, match="trials.jsonl"):
        ledger.selection_count()


def test_new_ledger_file_syncs_parent_directory(tmp_path, monkeypatch):
    import os
    import stat

    from joseph_mini.experimental._ledger import append_jsonl

    original = os.fsync
    synced = []

    def record_sync(fd):
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        original(fd)

    monkeypatch.setattr(os, "fsync", record_sync)
    append_jsonl(tmp_path / "new.jsonl", {"entry": 1})
    # Windows cannot fsync a directory, so only the file is synced there.
    assert synced == ([False] if sys.platform == "win32" else [False, True])


def test_nonblocking_lock_reports_contention(tmp_path):
    from joseph_mini.experimental._locks import LOCK_EX, LOCK_NB, LOCK_UN, flock

    lock_path = tmp_path / "ledger.lock"
    with lock_path.open("a") as first, lock_path.open("a") as second:
        flock(first, LOCK_EX)
        with pytest.raises(BlockingIOError):
            flock(second, LOCK_EX | LOCK_NB)
        flock(first, LOCK_UN)
        flock(second, LOCK_EX | LOCK_NB)
        flock(second, LOCK_UN)


def test_atomic_write_replaces_file(tmp_path):
    import json

    from joseph_mini.experimental._ledger import atomic_write

    target = tmp_path / "record.json"
    atomic_write(target, {"entry": 1})
    atomic_write(target, {"entry": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"entry": 2}
    assert list(tmp_path.iterdir()) == [target]
