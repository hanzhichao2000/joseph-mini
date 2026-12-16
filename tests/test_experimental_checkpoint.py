import hashlib
import inspect
import json
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from joseph_mini.experimental import stats
from joseph_mini.experimental._canonical import canonical_json
from joseph_mini.experimental.holdout import (
    DiscoveryView,
    FamilySpec,
    HoldoutError,
    HoldoutRegistry,
    drop_cross_boundary_labels,
)
from joseph_mini.experimental.hypothesis import HypothesisRegistry, HypothesisSpec
from joseph_mini.experimental.trials import SelectionTask, Trial, TrialLedger, TrialResult

FIXTURES = Path(__file__).parent / "fixtures" / "experimental" / "research_governance"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def alpha_factor(dates, close):
    """Alpha isolation is required; missing joseph_alpha.isolated fails rather than skips."""
    import pyarrow as pa
    from joseph_alpha.isolated import IsolatedExecutor, IsolationLevel, KernelSource, ResourceLimits
    from joseph_alpha.kernels import sma
    from joseph_alpha.reference import ReferenceExecutor

    table = pa.table(
        {
            "end": pa.array(dates.astype("datetime64[us]"), type=pa.timestamp("us")),
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.full(len(close), 1000.0),
        }
    )
    kernel = sma.SimpleMovingAverageKernel(1)
    source = inspect.getsource(sma) + "\nkernel = SimpleMovingAverageKernel(1)\n"
    executor = IsolatedExecutor(
        level=IsolationLevel.PROCESS, limits=ResourceLimits(5, 2**30, 2**20, 64), timeout_s=10
    )
    actual = executor.compute(
        table, KernelSource(source), expected_outputs=kernel.capability.outputs
    )
    expected = ReferenceExecutor().compute(table, kernel)

    def serialize(value):
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, value.schema) as writer:
            writer.write_table(value)
        return sink.getvalue().to_pybytes()

    assert serialize(actual) == serialize(expected)
    return actual["sma"].combine_chunks().to_numpy()


def test_alpha_factor_in_checkpoint_fixture():
    with np.load(FIXTURES / "series.npz") as series:
        factor = alpha_factor(series["dates"], series["scores"][4])
        np.testing.assert_array_equal(factor, series["scores"][4])


def test_candidate_receives_only_discovery_rows(tmp_path, monkeypatch):
    received = []
    original = alpha_factor

    def record_input(dates, close):
        received.append(dates.max())
        return original(dates, close)

    monkeypatch.setattr(
        __import__(__name__, fromlist=["alpha_factor"]), "alpha_factor", record_input
    )
    test_fixed_trial_list_checkpoint(tmp_path)
    assert received and max(received) < np.datetime64("2024-08-01")


def test_ten_day_fixture_uses_its_own_filtered_labels():
    batch = json.loads((FIXTURES / "trials_batch3.json").read_text())
    trial = next(item for item in batch if item["hypothesis"] == 1 and item["result"] is not None)
    with np.load(FIXTURES / "series.npz") as series:
        discovery = series["dates"] < np.datetime64("2024-08-01")
        dates = series["dates"][discovery].astype(object)
        mask, dropped = drop_cross_boundary_labels(
            dates, [timedelta(days=10)] * len(dates), date(2024, 8, 1)
        )
        assert dropped == 10
        index = list(series["formula_hashes"]).index(trial["formula_hash"])
        result = stats.tsic_regression(
            series["scores"][index, discovery][mask], series["forward_returns"][discovery][mask]
        )
        # Cross-runner drift is ~1.5e-12 relative; 1e-9 gives three orders of margin
        # and is 1000x tighter than pytest's default relative tolerance of 1e-6.
        assert result.p_value == pytest.approx(trial["result"]["p_value"], rel=1e-9, abs=0)


def test_holdout_perturbation_does_not_change_discovery(tmp_path, monkeypatch):
    original_load = np.load
    original_regression = stats.tsic_regression
    original_select = stats.select_survivors
    original_freeze = HoldoutRegistry.freeze
    original_factor = alpha_factor
    observed_inputs = []
    observations = []
    poison = False

    def load(*args, **kwargs):
        data = original_load(*args, **kwargs)
        if Path(args[0]) != FIXTURES / "series.npz":
            return data

        class Source:
            def __enter__(self):
                self.values = {key: data[key].copy() for key in data.files}
                if poison:
                    holdout = self.values["dates"] >= np.datetime64("2024-08-01")
                    self.values["scores"][:, holdout] = np.nan
                    self.values["forward_returns"][holdout] = -999999.0
                return self.values

            def __exit__(self, *args):
                data.close()

        return Source()

    def regression(*args, **kwargs):
        result = original_regression(*args, **kwargs)
        observations[-1][0].append(result)
        return result

    def select(*args, **kwargs):
        result = original_select(*args, **kwargs)
        observations[-1][1].append(result)
        return result

    def freeze(*args, **kwargs):
        result = original_freeze(*args, **kwargs)
        observations[-1][2].append(result)
        return result

    def factor(dates, close):
        observed_inputs.append(close.copy())
        return original_factor(dates, close)

    monkeypatch.setattr(__import__(__name__, fromlist=["alpha_factor"]), "alpha_factor", factor)
    monkeypatch.setattr(np, "load", load)
    monkeypatch.setattr(stats, "tsic_regression", regression)
    monkeypatch.setattr(stats, "select_survivors", select)
    monkeypatch.setattr(HoldoutRegistry, "freeze", freeze)
    observations.append(([], [], []))
    test_fixed_trial_list_checkpoint(tmp_path / "original")
    poison = True
    observations.append(([], [], []))
    test_fixed_trial_list_checkpoint(tmp_path / "perturbed")
    assert observations[0] == observations[1]
    np.testing.assert_array_equal(observed_inputs[0], observed_inputs[1])


def test_file_holdout_perturbation_preserves_discovery_manifest(tmp_path, monkeypatch):
    module = __import__(__name__, fromlist=["FIXTURES"])
    regression = stats.tsic_regression
    freeze = HoldoutRegistry.freeze
    observations = []

    def capture_regression(*args, **kwargs):
        result = regression(*args, **kwargs)
        observations[-1][0].append(result)
        return result

    def capture_freeze(*args, **kwargs):
        result = freeze(*args, **kwargs)
        observations[-1][1].append(result)
        return result

    monkeypatch.setattr(stats, "tsic_regression", capture_regression)
    monkeypatch.setattr(HoldoutRegistry, "freeze", capture_freeze)
    original_fixtures = FIXTURES
    for name in ("original", "perturbed"):
        source = tmp_path / name / "fixtures"
        shutil.copytree(original_fixtures, source)
        if name == "perturbed":
            path = source / "series.npz"
            with np.load(path) as data:
                values = {key: data[key].copy() for key in data.files}
            holdout = values["dates"] >= np.datetime64("2024-08-01")
            values["scores"][:, holdout] = -999999.0
            values["forward_returns"][holdout] = 999999.0
            np.savez(path, **values)
        monkeypatch.setattr(module, "FIXTURES", source)
        observations.append(([], []))
        test_fixed_trial_list_checkpoint(tmp_path / name / "run")
    original, perturbed = (observation[1][0] for observation in observations)
    assert observations[0][0] == observations[1][0]
    assert original.candidates == perturbed.candidates
    assert original.manifest_hash == perturbed.manifest_hash
    assert original.data_pins["discovery"] == perturbed.data_pins["discovery"]
    assert original.source_fingerprint != perturbed.source_fingerprint
    print(f"manifest hashes: {original.manifest_hash} {perturbed.manifest_hash}")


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
            if item["result"] is not None:
                item["result"] = TrialResult(**item["result"])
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
    assert len(ledger.excluded_from_test()) == 9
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
    series_path = FIXTURES / "series.npz"
    with np.load(series_path) as series:
        source_dates = series["dates"]

        def fetch(start, end):
            mask = (source_dates >= np.datetime64(start)) & (source_dates <= np.datetime64(end))
            return (
                source_dates[mask],
                series["scores"][:, mask].copy(),
                series["forward_returns"][mask],
            )

        view = DiscoveryView(holdout, family, fetch, cache_dir=tmp_path / "cache")
        (dates, scores, returns), receipt = view.fetch(
            source_dates[0].astype(object), source_dates[-1].astype(object)
        )
        max_candidate_date = dates.max().astype(object)
        assert receipt.clipped and receipt.served[1] == max_candidate_date
        assert max_candidate_date < window[0]
        discovery_fingerprint = hashlib.sha256(
            canonical_json(
                {
                    "dates": dates.astype(str).tolist(),
                    "scores": scores.tolist(),
                    "forward_returns": returns.tolist(),
                }
            ).encode()
        ).hexdigest()
        scores[4] = alpha_factor(dates, scores[4])
        formulas = series["formula_hashes"]
        discovery_dates = dates.astype(object)
        assert discovery_dates[-1] == window[0] - timedelta(days=1)
        results_by_trial = {}
        for record in test_set:
            trial = record.trial
            hypothesis = next(h for h in (first, revised) if h.record_id == trial.hypothesis_id)
            horizon = hypothesis.spec.horizon
            mask, dropped = drop_cross_boundary_labels(
                discovery_dates,
                [timedelta(days=int(horizon.removesuffix("d")))] * len(dates),
                window[0],
            )
            assert dropped == int(horizon.removesuffix("d"))
            index = list(formulas).index(trial.formula_hash)
            result = stats.tsic_regression(scores[index, mask], returns[mask])
            assert result.p_value == pytest.approx(trial.p_value, rel=1e-9, abs=0)
            assert result.t_stat == pytest.approx(trial.t_stat, rel=1e-9, abs=0)
            results_by_trial[record.trial_key] = result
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
        ranked = stats.select_survivors(test_set, **rules)
        assert all(abs(item.trial.t_stat) >= 1.0 for item in ranked)
        candidates = []
        for item in ranked:
            trial = item.trial
            hypothesis = next(h for h in (first, revised) if h.record_id == trial.hypothesis_id)
            candidates.append(
                {
                    "trial_key": item.trial_key,
                    "record_id": hypothesis.record_id,
                    "content_id": hypothesis.content_id,
                    "formula_hash": trial.formula_hash,
                    "params_hash": trial.params_hash,
                    "direction": trial.direction,
                    "horizon": trial.horizon,
                    "prediction_target": trial.prediction_target,
                    "window": [d.isoformat() for d in trial.window],
                    "p_value": trial.p_value,
                    "t_stat": trial.t_stat,
                }
            )
        assert len(candidates) == 5
        manifest = holdout.freeze(
            family.family_id,
            candidates,
            rules,
            {"discovery": discovery_fingerprint},
            source_fingerprint=hashlib.sha256(series_path.read_bytes()).hexdigest(),
            frozen_at=NOW,
            population=test_set,
        )
        stored_manifest = json.loads(
            (holdout.root / "families" / family.family_id / "frozen.json").read_text()
        )
        expected_digest = hashlib.sha256(
            canonical_json(sorted(item.trial_key for item in test_set)).encode()
        ).hexdigest()[:32]
        assert stored_manifest["population_digest"] == expected_digest
        with pytest.raises(HoldoutError, match=f"^population_mismatch:{family.family_id}$"):
            holdout.replay(family.family_id, test_set[:-1])
        replay = holdout.replay(family.family_id, test_set)
        control = stats.random_control(
            rounds=3,
            candidates=len(test_set),
            rules=stored_manifest["rules"],
            null_returns=lambda rng, n: rng.normal(size=n),
            seed=7,
        )
        assert len(control.per_round_passes) == 3
        assert [(r.trial_key, r.trial.params_hash) for r in replay] == [
            (candidate["trial_key"], candidate["params_hash"])
            for candidate in stored_manifest["candidates"]
        ]
        assert manifest.candidates == candidates
        assert all(
            set(candidate)
            == {
                "trial_key",
                "p_value",
                "t_stat",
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
        assert [candidate["formula_hash"] for candidate in manifest.candidates] == [
            "formula-04",
            "formula-03",
            "formula-02",
            "formula-01",
            "formula-00",
        ]
    assert holdout.open(family.family_id, run_id="A", opened_at=NOW) == holdout.open(
        family.family_id, run_id="B", opened_at=NOW
    )
