import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from joseph_mini.experimental.holdout import drop_cross_boundary_labels
from joseph_mini.experimental.hypothesis import HypothesisRegistry, HypothesisSpec
from joseph_mini.experimental.stats import fdr, select_survivors, tsic_regression
from joseph_mini.experimental.trials import SelectionTask, Trial, TrialLedger, TrialResult

ROOT = Path(__file__).parent
FIXTURES = ROOT / "fixtures" / "experimental" / "research_governance"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def make_ledger(root, one_batch=False, interrupt=False, compute_result=None):
    registry = HypothesisRegistry(root / "registry")
    specs = json.loads((FIXTURES / "hypotheses.json").read_text())
    for spec in specs:
        for key in ("field_semantics", "failure_criteria", "evidence_requirements"):
            spec[key] = tuple(spec[key])
    first = registry.register(HypothesisSpec(**specs[0]), registered_at=NOW)
    second = registry.revise(first.hypothesis_id, HypothesisSpec(**specs[1]), registered_at=NOW)
    task = SelectionTask(
        "goal", "return", "scope", (date(2025, 1, 1), date(2025, 2, 1)), (), "space", 120
    )
    ledger = TrialLedger(root / "ledgers", task, registry)
    interrupted_key = None
    for batch in range(1, 4):
        for data in json.loads((FIXTURES / f"trials_batch{batch}.json").read_text()):
            hypothesis = (first, second)[data.pop("hypothesis")]
            data["window"] = tuple(date.fromisoformat(d) for d in data["window"])
            if data["result"] is not None:
                data["result"] = TrialResult(**data["result"])
            trial = Trial(
                hypothesis_id=hypothesis.hypothesis_id,
                batch="1" if one_batch else str(batch),
                run_id="A" if batch < 3 else "B",
                **data,
            )
            if interrupt and interrupted_key is None and trial.result is not None:
                interrupted_key = trial.trial_key
            if interrupt and trial.trial_key == interrupted_key:
                trial = replace(trial, result=None)
            elif compute_result is not None and trial.result is not None:
                trial = replace(trial, result=compute_result(trial))
            ledger.record(trial, recorded_at=NOW)
    return ledger


@pytest.mark.parametrize(("p_value", "t_stat"), [(0.01, None), (None, 2.0)])
def test_incomplete_result_is_rejected(tmp_path, p_value, t_stat):
    ledger = make_ledger(tmp_path)
    trial = replace(
        ledger.test_set()[0].trial,
        params_hash="incomplete",
        result=TrialResult(p_value, t_stat, None),
    )
    before = ledger.selection_count()
    with pytest.raises(ValueError, match=f"^incomplete_result:{trial.trial_key}$"):
        ledger.record(trial, recorded_at=NOW)
    assert ledger.selection_count() == before


def test_interrupted_result_replay_matches_uninterrupted_fixture(tmp_path):
    # Recompute both populations on this runner. Mixing one local statistic with
    # stored values from another platform can break a tie between identical signals.
    boundary = date(2024, 8, 1)
    with np.load(FIXTURES / "series.npz") as series:
        discovery = series["dates"] < np.datetime64(boundary)
        dates = series["dates"][discovery].astype(object)
        formulas = list(series["formula_hashes"])
        scores = series["scores"][:, discovery]
        returns = series["forward_returns"][discovery]

    def compute_result(trial):
        horizon = timedelta(days=int(trial.horizon.removesuffix("d")))
        mask, _ = drop_cross_boundary_labels(dates, [horizon] * len(dates), boundary)
        result = tsic_regression(scores[formulas.index(trial.formula_hash), mask], returns[mask])
        assert result.p_value == pytest.approx(trial.p_value, rel=1e-9, abs=0)
        assert result.t_stat == pytest.approx(trial.t_stat, rel=1e-9, abs=0)
        return TrialResult(result.p_value, result.t_stat, trial.outcome)

    baseline = make_ledger(tmp_path / "baseline", compute_result=compute_result)
    interrupted = make_ledger(
        tmp_path / "interrupted", interrupt=True, compute_result=compute_result
    )
    original = baseline.test_set()[0].trial
    interrupted = TrialLedger(
        tmp_path / "interrupted" / "ledgers", interrupted.selection_task, interrupted.registry
    )
    assert len(interrupted.test_set()) == 95
    completion = interrupted.record(
        replace(original, run_id="completion", result=compute_result(original)),
        recorded_at=NOW,
    )
    reopened = TrialLedger(
        tmp_path / "interrupted" / "ledgers", interrupted.selection_task, interrupted.registry
    )
    effective = next(item for item in reopened.test_set() if item.trial_key == original.trial_key)
    assert effective.trial.result == completion.trial.result
    expected_results = {r.trial_key: r.trial.result for r in baseline.test_set()}
    assert len(expected_results) == 96
    assert {r.trial_key: r.trial.result for r in reopened.test_set()} == expected_results
    assert effective.completed_by == completion.submission_id
    assert effective.completed_at == completion.recorded_at
    rules = {
        "stage": "discovery_screening",
        "population": "distinct_trials_with_p",
        "alpha": 0.05,
        "method": "bh",
        "min_abs_t": 1.0,
        "dedup_by": "formula_hash",
        "dedup_keep": "max_abs_t",
        "rank_by": "abs_t_desc",
        "tie_break": "trial_key_asc",
        "max_survivors": 5,
    }
    actual = [
        (r.trial_key, r.trial.params_hash) for r in select_survivors(reopened.test_set(), **rules)
    ]
    expected = [
        (r.trial_key, r.trial.params_hash) for r in select_survivors(baseline.test_set(), **rules)
    ]
    assert len(actual) == len(expected) == 5
    assert actual == expected


def test_new_run_does_not_reset_history(tmp_path):
    ledger = make_ledger(tmp_path)
    assert ledger.selection_count() == 105
    assert len(ledger.duplicates()) == 15
    assert {record.trial.run_id for record in ledger._history()} == {"A", "B"}
    reopened = TrialLedger(tmp_path / "ledgers", ledger.selection_task, ledger.registry)
    assert reopened.selection_count() == 105


def assert_fdr_inputs_match(inputs, reference):
    missing = object()
    for key in dict.fromkeys((*inputs, *reference)):
        ledger_value = inputs.get(key, missing)
        reference_value = reference.get(key, missing)
        if ledger_value != reference_value:
            ledger_display = "<missing>" if ledger_value is missing else repr(ledger_value)
            reference_display = "<missing>" if reference_value is missing else repr(reference_value)
            raise AssertionError(
                f"trial_key={key}: ledger p-value={ledger_display}, "
                f"reference p-value={reference_display}"
            )


def test_full_distinct_test_set_and_fdr_reference(tmp_path):
    ledger = make_ledger(tmp_path)
    reference = json.loads(
        (ROOT / "fixtures" / "experimental" / "reference" / "fdr_trials_reference.json").read_text()
    )
    values = [record.trial.p_value for record in ledger.test_set()]
    inputs = {record.trial_key: record.trial.p_value for record in ledger.test_set()}
    assert_fdr_inputs_match(inputs, reference.get("inputs", {}))
    assert len(values) + len(ledger.excluded_from_test()) == 105
    for method in ("bh", "by"):
        result = fdr(values, method=method)
        expected = reference["outputs"][method]
        assert set(expected) == set(inputs)
        for key, reject, adjusted in zip(inputs, result.reject, result.adjusted, strict=True):
            assert bool(reject) == expected[key]["reject"]
            assert adjusted == pytest.approx(expected[key]["adjusted"], rel=0, abs=1e-12)


def test_fdr_input_mismatch_names_trial_key(tmp_path, monkeypatch):
    original_read_text = Path.read_text
    changed = {}

    def read_text(path, *args, **kwargs):
        text = original_read_text(path, *args, **kwargs)
        if path.name == "fdr_trials_reference.json":
            reference = json.loads(text)
            key = next(iter(reference["inputs"]))
            reference["inputs"][key] += 0.1
            changed["key"] = key
            return json.dumps(reference)
        return text

    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(AssertionError) as error:
        test_full_distinct_test_set_and_fdr_reference(tmp_path)
    assert changed["key"] in str(error.value)


@pytest.mark.parametrize(
    ("inputs", "reference", "message"),
    [
        (
            {"first": 0.1, "second": 0.2},
            {"first": 0.3, "second": 0.4},
            "trial_key=first: ledger p-value=0.1, reference p-value=0.3",
        ),
        (
            {"ledger-only": 0.1},
            {},
            "trial_key=ledger-only: ledger p-value=0.1, reference p-value=<missing>",
        ),
        (
            {},
            {"reference-only": 0.2},
            "trial_key=reference-only: ledger p-value=<missing>, reference p-value=0.2",
        ),
    ],
)
def test_fdr_input_comparison_reports_first_mismatch(inputs, reference, message):
    with pytest.raises(AssertionError) as error:
        assert_fdr_inputs_match(inputs, reference)
    assert str(error.value) == message


def test_batch_split_does_not_change_correction(tmp_path):
    first = make_ledger(tmp_path / "split")
    second = make_ledger(tmp_path / "one", one_batch=True)
    for method in ("bh", "by"):
        a = fdr([r.trial.p_value for r in first.test_set()], method=method)
        b = fdr([r.trial.p_value for r in second.test_set()], method=method)
        np.testing.assert_array_equal(a.reject, b.reject)
        np.testing.assert_array_equal(a.adjusted, b.adjusted)


def test_preregistration_timestamp_is_enforced(tmp_path):
    ledger = make_ledger(tmp_path)
    trial = ledger.test_set()[0].trial
    with pytest.raises(
        ValueError, match=f"^hypothesis_registered_after_scoring:{trial.hypothesis_id}$"
    ):
        ledger.record(
            replace(trial, params_hash="early"), recorded_at=datetime(2025, 1, 1, tzinfo=UTC)
        )


def test_fixture_has_aligned_multiple_formulas():
    batches = [json.loads((FIXTURES / f"trials_batch{i}.json").read_text()) for i in range(1, 4)]
    formulas = {trial["formula_hash"] for batch in batches for trial in batch}
    with np.load(FIXTURES / "series.npz") as data:
        assert len(formulas) >= 10
        assert set(data["formula_hashes"]) == formulas
        assert data["scores"].shape == (len(formulas), 240)
        assert data["dates"].shape == data["forward_returns"].shape == (240,)
