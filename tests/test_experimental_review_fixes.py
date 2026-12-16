from dataclasses import replace
from datetime import date, datetime, timedelta

import numpy as np
import pytest
from test_experimental_trials import NOW
from test_experimental_trials import context as trial_context  # noqa: F401

from joseph_mini.experimental.trials import TrialResult, _identity


def test_identity_is_strict_and_distinguishes_dates():
    assert _identity("x_", ("a", "b")) == _identity("x_", ["a", "b"])
    assert len(_identity("x_", date(2024, 1, 1))) == 34
    assert _identity("x_", date(2024, 1, 1)) != _identity("x_", "2024-01-01")
    for invalid in (float("nan"), float("inf"), object(), {1: "bad"}, datetime(2024, 1, 1)):
        with pytest.raises((TypeError, ValueError)):
            _identity("x_", invalid)


def test_completion_survives_reopen(trial_context, tmp_path):  # noqa: F811
    from joseph_mini.experimental.trials import TrialLedger

    ledger, trial, task, registry = trial_context
    first = ledger.record(replace(trial, result=None), recorded_at=NOW)
    when = NOW + timedelta(seconds=1)
    duplicate = ledger.record(
        replace(trial, run_id="B", result=TrialResult(trial.p_value, trial.t_stat, "passed")),
        recorded_at=when,
    )
    reopened = TrialLedger(tmp_path / "ledgers", task, registry)
    completed = reopened.test_set()[0]
    assert completed.trial.p_value == trial.p_value and completed.trial.outcome == "passed"
    assert completed.completed_by == duplicate.submission_id and completed.completed_at == when
    assert duplicate.submission_id != first.submission_id
    assert reopened.selection_count() == 1 and len(reopened.duplicates()) == 1


def test_explicit_lag():
    from joseph_mini.experimental.stats import tsic_regression

    assert tsic_regression(np.arange(10.0), np.arange(10.0) ** 2, lag=1).lag_rule == "explicit"


def test_ids_and_invalid_fields(trial_context):  # noqa: F811
    _ledger, trial, task, registry = trial_context
    assert len(trial.trial_key.removeprefix("trl_")) == 32
    assert len(task.selection_task_id.removeprefix("sel_")) == 32
    record = registry.history()[0]
    assert len(record.record_id.removeprefix("hyp_")) == 32
    assert len(record.content_id.removeprefix("cnt_")) == 32
    for field, value in (
        ("p_value", float("nan")),
        ("p_value", float("inf")),
        ("direction", "wrong"),
        ("window", (date(2025, 1, 1), date(2024, 1, 1))),
        ("outcome", ""),
    ):
        with pytest.raises((TypeError, ValueError)):
            replace(trial, result=replace(trial.result, **{field: value})) if field in (
                "p_value",
                "outcome",
            ) else replace(trial, **{field: value})
    for field, value in (("budget", True), ("research_goal", ""), ("related_history", "bad")):
        with pytest.raises((TypeError, ValueError)):
            replace(task, **{field: value})
    with pytest.raises((TypeError, ValueError)):
        replace(record.spec, field_semantics="bad")
    with pytest.raises((TypeError, ValueError)):
        replace(record.spec, mechanism=("bad",))


def test_record_is_one_durable_scoring_fact(trial_context, tmp_path, monkeypatch):  # noqa: F811
    from joseph_mini.experimental.trials import TrialLedger

    ledger, trial, task, registry = trial_context
    append = ledger._append

    def crash_after_append(path, data):
        append(path, data)
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(ledger, "_append", crash_after_append)
    with pytest.raises(RuntimeError, match="simulated crash"):
        ledger.record(trial, recorded_at=NOW)
    assert not (registry.root / "scoring.jsonl").exists()
    reopened = TrialLedger(tmp_path / "ledgers", task, registry)
    assert reopened.test_set()[0].trial == trial
    assert reopened.test_set()[0].recorded_at == NOW
