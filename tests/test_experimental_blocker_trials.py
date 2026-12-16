import json
from dataclasses import replace
from datetime import UTC, date, datetime

from joseph_mini.experimental.hypothesis import HypothesisRegistry, HypothesisSpec
from joseph_mini.experimental.trials import SelectionTask, Trial, TrialLedger, TrialResult


def test_reopen_lower_budget_preserves_identity_and_history(tmp_path):
    now = datetime(2026, 1, 1, tzinfo=UTC)
    registry = HypothesisRegistry(tmp_path / "registry")
    spec = HypothesisSpec("m", ("f",), "positive", "t", "5d", "b", ("f",), ("e",))
    record = registry.register(spec, registered_at=now)
    task = SelectionTask(
        "goal", "t", "scope", (date(2025, 1, 1), date(2025, 2, 1)), (), "space", 50
    )
    ledger = TrialLedger(tmp_path / "ledgers", task, registry)
    trial = Trial(
        record.hypothesis_id,
        "f",
        "p",
        "positive",
        task.holdout_window,
        "5d",
        "1",
        "A",
        TrialResult(0.1, 2.0, None),
        "t",
    )
    ledger.record(trial, recorded_at=now)
    ledger.raise_budget(150, "expand")
    reopened_task = replace(task, budget=50, search_space="new declaration")
    reopened = TrialLedger(tmp_path / "ledgers", reopened_task, registry)
    assert reopened_task.selection_task_id == task.selection_task_id
    assert reopened.selection_count() == 1
    assert reopened._budget() == 150
    entries = [json.loads(line) for line in reopened.budget_path.read_text().splitlines()]
    assert entries[-1]["attempted_budget"] == 50
    assert entries[-1]["budget"] == 150
    assert all("search_space" in entry for entry in entries)
