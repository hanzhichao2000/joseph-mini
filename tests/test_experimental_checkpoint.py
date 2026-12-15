import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from joseph_mini.experimental import stats
from joseph_mini.experimental.holdout import (
    DiscoveryView,
    FamilySpec,
    HoldoutRegistry,
    drop_cross_boundary_labels,
)
from joseph_mini.experimental.hypothesis import HypothesisRegistry, HypothesisSpec
from joseph_mini.experimental.trials import SelectionTask, Trial, TrialLedger

FIXTURES = Path(__file__).parent / "fixtures" / "experimental" / "research_governance"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def test_fixed_trial_list_checkpoint(tmp_path):
    hypotheses = json.loads((FIXTURES / "hypotheses.json").read_text())

    def spec(data):
        return HypothesisSpec(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
        )

    registry = HypothesisRegistry(tmp_path / "hypotheses")
    first = registry.register(spec(hypotheses[0]), registered_at=NOW)
    revised = registry.revise(first.hypothesis_id, spec(hypotheses[1]), registered_at=NOW)
    window = (date(2024, 8, 1), date(2024, 8, 27))
    task = SelectionTask(
        "goal",
        "return",
        "synthetic",
        window,
        (first.hypothesis_id, revised.hypothesis_id),
        "fixtures",
        120,
    )
    ledger = TrialLedger(tmp_path / "ledger", task, registry)
    for batch in range(1, 4):
        for item in json.loads((FIXTURES / f"trials_batch{batch}.json").read_text()):
            hypothesis = [first.hypothesis_id, revised.hypothesis_id][item.pop("hypothesis")]
            item["window"] = tuple(date.fromisoformat(d) for d in item["window"])
            ledger.record(
                Trial(
                    hypothesis_id=hypothesis,
                    batch=str(batch),
                    run_id="A" if batch < 3 else "B",
                    **item,
                ),
                recorded_at=NOW,
            )
    assert ledger.selection_count() == 105 and len(ledger.duplicates()) == 15
    test_set = ledger.test_set()
    correction = stats.fdr([r.trial.p_value for r in test_set], method="bh", alpha=0.05)
    survivors = {
        r.trial.formula_hash
        for r, rejected in zip(test_set, correction.reject, strict=True)
        if rejected
    }
    assert len(survivors) >= 5
    series_path = FIXTURES / "series.npz"
    with np.load(series_path) as series:
        dates = series["dates"]
        scores = series["scores"]
        returns = series["forward_returns"]
        formulas = series["formula_hashes"]
        discovery = dates < np.datetime64(window[0])
        discovery_dates = dates[discovery].astype(object)
        assert discovery_dates[-1] == window[0] - timedelta(days=1)
        label_mask, dropped = drop_cross_boundary_labels(
            discovery_dates, [timedelta(days=5)] * len(discovery_dates), window[0]
        )
        assert dropped == 5
        results = {
            str(h): stats.tsic_regression(
                scores[i, discovery][label_mask], returns[discovery][label_mask]
            )
            for i, h in enumerate(formulas)
            if str(h) in survivors
        }
        assert set(results) == survivors
        assert all(result.n == len(discovery_dates) - 5 for result in results.values())
        assert all(abs(result.t_stat) >= 1.0 for result in results.values())
        for record in test_set:
            if record.trial.p_value is not None:
                index = list(formulas).index(record.trial.formula_hash)
                result = stats.tsic_regression(
                    scores[index, discovery][label_mask], returns[discovery][label_mask]
                )
                assert record.trial.p_value == result.p_value
        candidates = sorted(survivors, key=lambda h: (-abs(results[h].t_stat), h))[:5]
        assert len(candidates) == 5
        holdout = HoldoutRegistry(tmp_path / "holdout")
        family = holdout.define(
            FamilySpec(
                task.research_goal,
                task.prediction_target,
                task.data_scope,
                window,
                task.related_history,
            ),
            run_id="A",
            defined_at=NOW,
        )
        manifest = holdout.freeze(
            family.family_id,
            candidates,
            {"alpha": 0.05, "min_abs_t": 1.0},
            {"series.npz": hashlib.sha256(series_path.read_bytes()).hexdigest()},
            frozen_at=NOW,
        )
        assert manifest.candidates == candidates
        assert all(
            set(candidate)
            == {
                "record_id",
                "content_id",
                "formula_hash",
                "params_hash",
                "direction",
                "horizon",
                "prediction_target",
                "window",
            }
            for candidate in manifest.candidates
        )
        assert manifest.candidates == [
            "formula-08",
            "formula-04",
            "formula-03",
            "formula-05",
            "formula-02",
        ]
        view = DiscoveryView(
            holdout,
            family,
            lambda start, end: dates[
                (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
            ],
            cache_dir=tmp_path / "cache",
        )
        served, receipt = view.fetch(date(2024, 7, 1), date(2024, 8, 10))
        assert receipt.clipped and len(served) and np.all(served < np.datetime64(window[0]))
    assert holdout.open(family.family_id, run_id="A", opened_at=NOW) == holdout.open(
        family.family_id, run_id="B", opened_at=NOW
    )
