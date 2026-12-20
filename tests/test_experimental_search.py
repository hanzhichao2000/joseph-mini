from dataclasses import replace
from datetime import UTC, date, datetime

import pytest

from joseph_mini.experimental import search
from joseph_mini.experimental.hypothesis import HypothesisRegistry, HypothesisSpec
from joseph_mini.experimental.trials import SelectionTask, Trial, TrialLedger, TrialResult


@pytest.mark.parametrize("args", [(0, 5, 0), (1, 2, 0), (True, 3, 0), (1, 3, -1)])
def test_invalid_search(args):
    rounds, budget, seed = args
    with pytest.raises(ValueError):
        search.search_simulation(rounds=rounds, budget=budget, seed=seed)


def test_replay_and_intervals():
    rows = search.search_simulation(rounds=8, budget=5, seed=42)
    assert rows == search.search_simulation(rounds=8, budget=5, seed=42)
    assert {(r.setting, r.strategy) for r in rows} == {
        (s, m) for s in ("null", "weak") for m in ("fixed", "adaptive")
    }
    for row in rows:
        assert (row.rounds, row.budget, row.seed) == (8, 5, 42)
        assert (row.detection is None) == (row.setting == "null")
        for outcome in (row.false_selection, row.detection):
            if outcome:
                assert 0 <= outcome.lower <= outcome.rate <= outcome.upper <= 1
                assert outcome.rate == outcome.count / row.rounds
    example = search._rate(2, 8)
    assert (example.lower, example.upper) == pytest.approx((0.07147921, 0.59072457))


def test_search_compares_the_same_first_batch_and_counts_mixed_selections(monkeypatch):
    groups = []

    def select(candidates):
        groups.append(candidates)
        # One noise feature and two variants only. Variant truth follows the anchor.
        return [candidates[1], *candidates[3:]]

    monkeypatch.setattr(search, "select_survivors", select)
    rows = search.search_simulation(rounds=1, budget=5, seed=42)
    assert len(groups) == 4
    assert all(len({c.candidate_id for c in group}) == 5 for group in groups)
    for fixed, adaptive in (groups[:2], groups[2:]):
        assert fixed[:3] == adaptive[:3]
        best = max(range(3), key=lambda i: abs(adaptive[i].t_stat))
        assert best == 0
        assert [c.candidate_id for c in adaptive[3:]] == ["variant:0:0", "variant:0:1"]
        assert [c.candidate_id for c in fixed[3:]] == ["variant:1:0", "variant:1:1"]
    assert [r.false_selection.count for r in rows] == [1, 1, 1, 1]
    assert [r.detection.count for r in rows if r.detection] == [0, 1]


def test_adaptive_batches_share_one_budget_across_runs(tmp_path, monkeypatch):
    batches = []
    select = search.select_survivors

    def capture(candidates):
        batches.append(candidates)
        return select(candidates)

    monkeypatch.setattr(search, "select_survivors", capture)
    search.search_simulation(rounds=1, budget=5, seed=42)
    candidates = batches[-1]
    now = datetime(2026, 1, 1, tzinfo=UTC)
    registry = HypothesisRegistry(tmp_path / "registry")
    spec = HypothesisSpec(
        "simulation", ("score",), "positive", "target", "1d", "fixed", ("miss",), ("power",)
    )
    hypothesis = registry.register(spec, registered_at=now)
    task = SelectionTask(
        "search", "target", "synthetic", (date(2025, 1, 1), date(2025, 2, 1)), (), "variants", 5
    )
    for run, group in (("A", candidates[:3]), ("B", candidates[3:])):
        ledger = TrialLedger(tmp_path / "ledger", task, registry)
        for c in group:
            trial = Trial(
                hypothesis.hypothesis_id,
                c.candidate_id,
                "seed42",
                "positive",
                (date(2024, 1, 1), date(2024, 12, 31)),
                "1d",
                f"batch-{run}",
                run,
                TrialResult(c.p_value, c.t_stat, None),
                "target",
            )
            ledger.record(trial, recorded_at=now)
    assert ledger.selection_count() == 5
    assert [r.trial.formula_hash for r in ledger.test_set()] == [c.candidate_id for c in candidates]
    assert [r.trial.run_id for r in ledger.test_set()] == ["A", "A", "A", "B", "B"]
    with pytest.raises(ValueError, match="search_budget_exhausted"):
        ledger.record(replace(trial, formula_hash="extra", run_id="C"), recorded_at=now)


def test_fresh_rescores_original_candidates_without_changing_screen(monkeypatch):
    groups = []
    select = search.select_survivors

    def capture(candidates):
        groups.append(candidates)
        return select(candidates)

    monkeypatch.setattr(search, "select_survivors", capture)
    rows = search.search_simulation(rounds=2, budget=5, seed=42, fresh=True)
    assert rows == search.search_simulation(rounds=2, budget=5, seed=42, fresh=True)
    for screen, fresh in zip(groups[::2], groups[1::2], strict=True):
        assert [x.candidate_id for x in screen] == [x.candidate_id for x in fresh]
        assert screen != fresh
    baseline = search.search_simulation(rounds=2, budget=5, seed=42)
    assert [replace(row, fresh=None) for row in rows] == list(baseline)
    for row in rows:
        assert row.fresh is not None
        assert len(row.fresh.rescored) == 2
        assert all(len(ids) == 5 for ids in row.fresh.rescored)
        assert all(
            set(selected) <= set(ids)
            for ids, selected in zip(row.fresh.rescored, row.fresh.selected, strict=True)
        )


def test_iid_null_calibration():
    pytest.importorskip("scipy")
    result = search.iid_null_calibration(rounds=500, observations=60, seed=7)
    assert result == search.iid_null_calibration(rounds=500, observations=60, seed=7)
    assert 0.015 < result.student.rate < 0.10
    assert 0.015 < result.hac.rate < 0.15


@pytest.mark.parametrize("args", [(0, 10, 0), (1, 2, 0), (1, 10, -1), (True, 10, 0)])
def test_invalid_calibration(args):
    with pytest.raises(ValueError):
        search.iid_null_calibration(rounds=args[0], observations=args[1], seed=args[2])


def test_matched_student_control_uses_same_candidates_and_data(monkeypatch):
    pytest.importorskip("scipy")
    import numpy as np

    hac_seen, student_seen = [], []
    hac_score, student_score = search._score, search._student_score

    def hac(name, x, y):
        hac_seen.append((name, x.copy(), y.copy()))
        return hac_score(name, x, y)

    def student(name, x, y, distribution):
        student_seen.append((name, x.copy(), y.copy()))
        return student_score(name, x, y, distribution)

    monkeypatch.setattr(search, "_score", hac)
    monkeypatch.setattr(search, "_student_score", student)
    rows = search.search_simulation(
        rounds=2, budget=5, seed=42, fresh=True, fresh_seed=20261220, student=True
    )
    assert len(student_seen) == 2 * 2 * 2 * 5
    assert all(
        any(
            name == hname and np.array_equal(x, hx) and np.array_equal(y, hy)
            for hname, hx, hy in hac_seen
        )
        for name, x, y in student_seen
    )
    for row in rows:
        assert row.fresh is not None and row.fresh.seed == 20261220
        if row.setting == "null":
            assert row.student is not None
            assert len(row.student.discovery_selected) == len(row.student.fresh_selected) == 2
            assert all(
                set(s) <= set(ids)
                for s, ids in zip(row.student.fresh_selected, row.fresh.rescored, strict=True)
            )
        else:
            assert row.student is None
    assert rows == search.search_simulation(
        rounds=2, budget=5, seed=42, fresh=True, fresh_seed=20261220, student=True
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"student": True},
        {"fresh_seed": 1},
        {"fresh": True, "fresh_seed": 42},
        {"fresh": True, "fresh_seed": -1},
        {"student": 1},
    ],
)
def test_invalid_matched_control_options(kwargs):
    with pytest.raises(ValueError):
        search.search_simulation(rounds=1, budget=3, seed=42, **kwargs)


def test_student_score_matches_scipy_linear_regression():
    stats = pytest.importorskip("scipy.stats")
    import numpy as np

    x = np.array([1.0, 2.0, 4.0, 5.0, 8.0])
    y = np.array([3.0, 1.0, 4.0, 2.0, 7.0])
    expected = stats.linregress(x, y)
    result = search._student_score("candidate", x, y, stats.t)
    assert result.t_stat == pytest.approx(expected.slope / expected.stderr)
    assert result.p_value == pytest.approx(expected.pvalue)
