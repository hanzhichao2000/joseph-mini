from dataclasses import replace
from datetime import UTC, date, datetime

import pytest

from joseph_mini.experimental.hypothesis import HypothesisError, HypothesisRegistry, HypothesisSpec
from joseph_mini.experimental.trials import SelectionTask, Trial, TrialLedger, TrialResult

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def context(tmp_path):
    registry = HypothesisRegistry(tmp_path / "registry")
    spec = HypothesisSpec(
        "mechanism", ("field",), "positive", "target", "5d", "baseline", ("failure",), ("evidence",)
    )
    hyp = registry.register(spec, registered_at=NOW)
    task = SelectionTask(
        "goal", "target", "scope", (date(2025, 1, 1), date(2025, 2, 1)), ("history",), "space", 3
    )
    ledger = TrialLedger(tmp_path / "ledgers", task, registry)
    trial = Trial(
        hyp.hypothesis_id,
        "formula",
        "params",
        "positive",
        (date(2024, 1, 1), date(2024, 2, 1)),
        "5d",
        "batch",
        "A",
        TrialResult(0.01, 2.0, None),
        "target",
    )
    return ledger, trial, task, registry


def test_mismatched_registered_direction_and_horizon_refused_without_writing(context):
    ledger, trial, _, _ = context
    with pytest.raises(
        ValueError, match=f"^hypothesis_binding_mismatch:{trial.hypothesis_id}:direction$"
    ):
        ledger.record(
            replace(
                trial, direction="negative", horizon="99d", result=TrialResult(1e-5, 2.0, None)
            ),
            recorded_at=NOW,
        )
    assert ledger.selection_count() == 0
    assert ledger.test_set() == []
    assert not (ledger.root / "trials.jsonl").exists()


def test_task_target_must_match_registered_hypothesis(context, tmp_path):
    _, trial, task, registry = context
    original = next(r for r in registry.history() if r.record_id == trial.hypothesis_id)
    registered = registry.register(
        replace(original.spec, prediction_target="forward_return"), registered_at=NOW
    )
    trial = replace(trial, hypothesis_id=registered.record_id, prediction_target="forward_return")
    ledger = TrialLedger(
        tmp_path / "ledgers", replace(task, prediction_target="realized_volatility"), registry
    )
    with pytest.raises(HypothesisError, match=f"^task_target_mismatch:{registered.record_id}$"):
        ledger.record(trial, recorded_at=NOW)
    assert not (ledger.root / "trials.jsonl").exists()
    assert ledger.selection_count() == 0


def test_matching_task_hypothesis_and_trial_targets_are_accepted(context):
    ledger, trial, _, _ = context
    ledger.record(trial, recorded_at=NOW)
    assert ledger.selection_count() == 1


def test_same_trial_submitted_twice(context):
    ledger, trial, _, _ = context
    first = ledger.record(trial, recorded_at=NOW)
    duplicate = ledger.record(replace(trial, run_id="B"), recorded_at=NOW)
    assert ledger.selection_count() == 1
    assert duplicate.duplicate_of == first.trial_key
    assert len(ledger.duplicates()) == 1


def test_budget_exceeded(context):
    ledger, trial, _, _ = context
    for i in range(3):
        ledger.record(replace(trial, params_hash=str(i)), recorded_at=NOW)
    with pytest.raises(
        ValueError, match=f"^search_budget_exhausted:{ledger.selection_task.selection_task_id}$"
    ):
        ledger.record(replace(trial, params_hash="4"), recorded_at=NOW)


def test_budget_raised_with_reason(context):
    ledger, trial, _, _ = context
    for i in range(3):
        ledger.record(replace(trial, params_hash=str(i)), recorded_at=NOW)
    ledger.raise_budget(5, "needed")
    ledger.record(replace(trial, params_hash="4"), recorded_at=NOW)
    assert ledger.selection_count() == 4
    assert '"reason":"needed"' in ledger.budget_path.read_text()
    assert len(ledger.budget_path.read_text().splitlines()) == 2


def test_missing_p_values_excluded_and_counted(context):
    ledger, trial, _, _ = context
    ledger.raise_budget(6, "six trials")
    for i in range(6):
        ledger.record(
            replace(
                trial,
                params_hash=str(i),
                result=None if i == 2 else TrialResult(0.01, 2.0, None),
            ),
            recorded_at=NOW,
        )
    assert len(ledger.test_set()) == 5
    assert [r.trial.params_hash for r in ledger.excluded_from_test()] == ["2"]


def test_unregistered_hypothesis_refused(context):
    ledger, trial, _, _ = context
    with pytest.raises(ValueError, match="hypothesis_not_registered:missing"):
        ledger.record(replace(trial, hypothesis_id="missing"), recorded_at=NOW)


def test_different_selection_task_is_different_ledger(context, tmp_path):
    ledger, trial, task, registry = context
    other = TrialLedger(
        tmp_path / "ledgers",
        replace(task, holdout_window=(date(2025, 1, 2), date(2025, 2, 1))),
        registry,
    )
    ledger.record(trial, recorded_at=NOW)
    other.record(trial, recorded_at=NOW)
    assert ledger.selection_count() == other.selection_count() == 1
    assert task.selection_task_id != other.selection_task.selection_task_id
