import json
import os
from datetime import date

import pytest
import yaml
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision
from joseph_dal.verify import (
    AdmittedRevision,
    RevisionVerificationError,
    replay_verification_covers,
)
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, rows, run

from joseph_mini import batch


def _window_replay_fixture(tmp_path, monkeypatch):
    config_path = env_builder(tmp_path, monkeypatch)(rows())
    baseline = run(tmp_path, config_path, "baseline")
    config = yaml.safe_load(config_path.read_text())
    config["dal"]["sources"]["future-contract-authority"] = ["fixture"]
    config_path.write_text(yaml.safe_dump(config))
    revisions = []

    def prepare(config, instances, providers, universe_plugins, cache, *, work_dir, cache_dir):
        demands = {}
        for instance in instances:
            for capability, cells in instance.demands.items():
                if capability in batch._GOVERNED:
                    demands.setdefault(capability, set()).update(cells)
        for capability, cells in demands.items():
            provider, result = batch._admit(
                config,
                capability,
                cells,
                providers,
                work_dir=work_dir / capability,
                cache=cache_dir,
                manifests={},
            )
            window = object.__new__(batch._WindowAdmission)
            window._receipts = {}
            window.capability = capability
            window.cells = frozenset(cells)
            window.candidates = [(provider, result, frozenset())]
            cache.windows[capability] = window
            revisions.extend(scoped.revision for scoped in result.revisions)
        cache.window_mode = True
        return {"capability": "future-contract-authority", "pinned": False, "receipt": {}}

    monkeypatch.setattr(batch, "resolve_authority", lambda *args: None)
    monkeypatch.setattr(batch, "_prepare_window_admissions", prepare)
    return config_path, baseline, revisions


def test_batch_skips_ephemeral_preflight_manifest_persistence(tmp_path, monkeypatch):
    from joseph_dal import preflight

    config_path = env_builder(tmp_path, monkeypatch)(rows())
    calls = []
    original = preflight._persist

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(preflight, "_persist", spy)
    result = run(tmp_path, config_path, "no-persist")
    assert result.instances["strategy-1"]
    assert not calls
    assert list((tmp_path / "no-persist-work" / "cache").rglob("receipt.json"))


def test_window_replay_enters_replay_verification_and_reduces_receipt_walks(tmp_path, monkeypatch):
    config_path, baseline, revisions = _window_replay_fixture(tmp_path, monkeypatch)
    from weight_stub import WeightStub

    walks = []
    coverage = []
    original_verify = AdmittedRevision._verify_receipt
    original_decide = WeightStub.decide

    def verify(self):
        if self in revisions:
            walks.append(self)
        return original_verify(self)

    def decide(self, as_of, view):
        coverage.append(bool(revisions) and replay_verification_covers(revisions))
        return original_decide(self, as_of, view)

    monkeypatch.setattr(AdmittedRevision, "_verify_receipt", verify)
    monkeypatch.setattr(WeightStub, "decide", decide)
    actual = run(tmp_path, config_path, "window")
    assert coverage and all(coverage)
    assert not walks
    receipts = {
        json.loads(path.read_text())["capability_id"]: path
        for path in (tmp_path / "window-work" / "cache").rglob("receipt.json")
    }
    assert receipts["execution-costs"].parent.parent == receipts["future-bar-minute"].parent.parent
    assert all(
        table.equals(actual.instances["strategy-1"].tables[name])
        for name, table in baseline.instances["strategy-1"].tables.items()
    )
    paths = list((tmp_path / "baseline" / "strategy-1").glob("*.parquet"))
    assert paths
    for path in paths:
        assert path.read_bytes() == (tmp_path / "window" / "strategy-1" / path.name).read_bytes()


def test_window_replay_verification_rejects_in_replay_mutation_and_honors_full_verification(
    tmp_path, monkeypatch
):
    config_path, _, revisions = _window_replay_fixture(tmp_path, monkeypatch)
    from weight_stub import WeightStub

    original_decide = WeightStub.decide
    mutated = []

    def tamper(self, as_of, view):
        if not mutated:
            revision = revisions[0]
            path = revision._root / revision.record.files[0].path
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            mutated.append(path)
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", tamper)
    with pytest.raises(RevisionVerificationError):
        run(tmp_path, config_path, "tampered")
    assert mutated
    assert not (tmp_path / "tampered" / "manifest.json").exists()

    monkeypatch.setenv("JOSEPH_DAL_FULL_VERIFICATION", "1")
    revisions.clear()
    coverage = []
    walks = []
    original_verify = AdmittedRevision._verify_receipt

    def verify(self):
        if self in revisions:
            walks.append(self)
        return original_verify(self)

    def decide(self, as_of, view):
        coverage.append(bool(revisions) and replay_verification_covers(revisions))
        return original_decide(self, as_of, view)

    monkeypatch.setattr(AdmittedRevision, "_verify_receipt", verify)
    monkeypatch.setattr(WeightStub, "decide", decide)
    run(tmp_path, config_path, "full")
    assert coverage and not any(coverage)
    assert walks


def test_weight_window_path_matches_legacy_tables_through_batch(tmp_path, monkeypatch):
    config_path = env_builder(tmp_path, monkeypatch)(rows())
    baseline = run(tmp_path, config_path, "baseline")
    config = yaml.safe_load(config_path.read_text())
    revisions = {}
    for receipt in (tmp_path / "baseline-work" / "cache").rglob("receipt.json"):
        capability = json.loads(receipt.read_text())["capability_id"]
        revisions.setdefault(capability, []).append(str(receipt.parent))
    pinned = yaml.safe_load(config_path.read_text())
    pinned["dal"].pop("cache_dir")
    pinned["dal"]["revisions"] = revisions
    pinned_path = tmp_path / "pinned.yaml"
    pinned_path.write_text(yaml.safe_dump(pinned))
    run(tmp_path, pinned_path, "pinned")
    for path in (tmp_path / "baseline" / "strategy-1").glob("*.parquet"):
        assert path.read_bytes() == (tmp_path / "pinned" / "strategy-1" / path.name).read_bytes()
    config["dal"]["sources"]["future-contract-authority"] = ["fixture"]
    config_path.write_text(yaml.safe_dump(config))

    def prepare(
        config, instances, providers, universe_plugins, admission_cache, *, work_dir, cache_dir
    ):
        demands = {}
        for instance in instances:
            for capability, cells in instance.demands.items():
                if capability in batch._GOVERNED:
                    demands.setdefault(capability, set()).update(cells)
        for capability, cells in demands.items():
            provider, result = batch._admit(
                config,
                capability,
                cells,
                providers,
                work_dir=work_dir / capability,
                cache=cache_dir,
                manifests={},
            )
            window = object.__new__(batch._WindowAdmission)
            window._receipts = {}
            window.capability = capability
            window.cells = frozenset(cells)
            window.candidates = [(provider, result, frozenset())]
            admission_cache.windows[capability] = window
        admission_cache.window_mode = True
        return {"capability": "future-contract-authority", "pinned": False, "receipt": {}}

    monkeypatch.setattr(batch, "resolve_authority", lambda *args: None)
    monkeypatch.setattr(batch, "_prepare_window_admissions", prepare)
    actual = run(tmp_path, config_path, "window")
    for name, table in baseline.instances["strategy-1"].tables.items():
        assert table.equals(actual.instances["strategy-1"].tables[name]), name
    for path in (tmp_path / "baseline" / "strategy-1").glob("*.parquet"):
        assert path.read_bytes() == (tmp_path / "window" / "strategy-1" / path.name).read_bytes()
    from joseph_mini.batch_results import resolve_manifest_receipts

    provenance = resolve_manifest_receipts(actual.manifest)["instances"][0]["provenance"]
    assert any(
        item["capability"] == "future-contract-authority" and not item["pinned"]
        for item in provenance
    )
    assert any(row.get("receipt") for item in provenance for row in item.get("revisions", []))

    def prepare_gap(*args, **kwargs):
        result = prepare(*args, **kwargs)
        window = args[4].windows["future-bar-minute"]
        provider, admitted, _ = window.candidates[0]
        missing = frozenset(cell for cell in window.cells if cell.day == date(2025, 1, 3))
        remaining = tuple(
            ScopedRevision(item.revision, item.scope - missing, item.provider)
            for item in admitted.revisions
            if item.scope - missing
        )
        window.candidates = [(provider, PreflightResult(remaining, [], {}), missing)]
        return result

    from weight_stub import WeightStub

    decisions = []
    decide = WeightStub.decide

    def capture(self, as_of, view):
        decisions.append(as_of.date())
        return decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", capture)
    monkeypatch.setattr(batch, "_prepare_window_admissions", prepare_gap)
    with pytest.raises(batch.BatchError, match="required cells missing"):
        run(tmp_path, config_path, "window-gap")
    assert date(2025, 1, 2) in decisions
    assert date(2025, 1, 3) not in decisions


def test_selector_fresh_shared_cache_replays_without_new_admissions(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    config_path = _selector_config(build, _selector_data_with_null_on(None))
    from weight_stub import WeightStub

    original_init = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original_init(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    run(tmp_path, config_path, "selector-baseline")
    config = yaml.safe_load(config_path.read_text())
    config["dal"]["sources"]["future-contract-authority"] = ["fixture"]
    config_path.write_text(yaml.safe_dump(config))
    revisions = {}
    dynamic = []
    admissions = []
    coverage = []
    replay_started = []
    original_admit = batch._admit
    original_cached = batch._admit_cached
    original_enter = batch._enter_replay_verification
    original_decide = WeightStub.decide

    def prepare(config, instances, providers, universe_plugins, cache, *, work_dir, cache_dir):
        instance = instances[0]
        strategy = instance.strategy
        history = (*strategy.warmup_dates, *strategy.sessions)
        previous = [history[history.index(day) - 1] for day in strategy.sessions]
        plugin = universe_plugins["futures"]
        demands = {
            cap: set(cells) for cap, cells in instance.demands.items() if cap in batch._GOVERNED
        }
        demands["future-contract-catalog"] = set(
            plugin.expand([strategy.primary_instrument], previous, {}).items
        )
        demands["future-bar-minute"] = {
            batch.CoverageCell("future-bar-minute", day, product, 5)
            for day in strategy.sessions
            for product in strategy.products
        }

        def add(capability, cells):
            provider, admitted = original_admit(
                config,
                capability,
                cells,
                providers,
                work_dir=work_dir / capability,
                cache=cache_dir,
                manifests={},
            )
            window = object.__new__(batch._WindowAdmission)
            window._receipts = {}
            window.capability = capability
            window.cells = frozenset(cells)
            window.candidates = [(provider, admitted, frozenset())]
            cache.windows[capability] = window
            revisions[capability] = [item.revision for item in admitted.revisions]

        for capability, cells in demands.items():
            add(capability, cells)
        add(
            "contract-observation",
            batch._catalog_observation_superset(cache.windows["future-contract-catalog"]),
        )
        cache.window_mode = True
        return {"capability": "future-contract-authority", "pinned": False, "receipt": {}}

    def active():
        items = [revision for group in revisions.values() for revision in group]
        return bool(items) and replay_verification_covers(items)

    def enter(scope, items):
        original_enter(scope, items)
        replay_started.append(True)

    def admit(*args, **kwargs):
        if replay_started:
            admissions.append(args[1])
        return original_admit(*args, **kwargs)

    def cached(*args, **kwargs):
        if replay_started:
            dynamic.append(args[1])
        return original_cached(*args, **kwargs)

    def decide(self, as_of, view):
        coverage.append(active())
        return original_decide(self, as_of, view)

    monkeypatch.setattr(batch, "resolve_authority", lambda *args: None)
    monkeypatch.setattr(batch, "_prepare_window_admissions", prepare)
    monkeypatch.setattr(batch, "_enter_replay_verification", enter)
    monkeypatch.setattr(batch, "_admit", admit)
    monkeypatch.setattr(batch, "_admit_cached", cached)
    monkeypatch.setattr(WeightStub, "decide", decide)
    run(tmp_path, config_path, "selector-window")
    assert all(
        revisions[capability] for capability in ("future-contract-catalog", "contract-observation")
    )
    assert coverage and all(coverage)
    assert {"future-contract-catalog", "contract-observation"} <= set(dynamic)
    assert not admissions
    receipts = {
        json.loads(path.read_text())["capability_id"]: path
        for path in (tmp_path / "selector-window-work" / "cache").rglob("receipt.json")
    }
    capabilities = (
        "future-contract-catalog",
        "contract-observation",
        "future-bar-minute",
        "future-bar",
        "execution-costs",
    )
    assert len({receipts[capability].parent.parent for capability in capabilities}) == 1
    paths = list((tmp_path / "selector-baseline" / "strategy-1").glob("*.parquet"))
    assert paths
    for path in paths:
        assert (
            path.read_bytes()
            == (tmp_path / "selector-window" / "strategy-1" / path.name).read_bytes()
        )


def test_no_pick_does_not_require_a_missing_session_bar_through_batch(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2025-01-02")
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["weight"] = 0.0
    config_path.write_text(yaml.safe_dump(config))
    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    baseline = run(tmp_path, config_path, "null-baseline")
    data["future-bar-minute"] = [
        row for row in data["future-bar-minute"] if row["day"] != "2025-01-03"
    ]
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["weight"] = 0.0
    config["dal"]["sources"]["future-contract-authority"] = ["fixture"]
    config_path.write_text(yaml.safe_dump(config))

    def prepare(config, instances, providers, universe_plugins, cache, *, work_dir, cache_dir):
        instance = instances[0]
        strategy = instance.strategy
        history = (*strategy.warmup_dates, *strategy.sessions)
        plugin = universe_plugins["futures"]
        previous = [history[history.index(day) - 1] for day in strategy.sessions]
        demands = {
            cap: set(cells) for cap, cells in instance.demands.items() if cap in batch._GOVERNED
        }
        demands["future-contract-catalog"] = set(
            plugin.expand([strategy.primary_instrument], previous, {}).items
        )
        demands["future-bar-minute"] = {
            batch.CoverageCell("future-bar-minute", day, product, 5)
            for day in strategy.sessions
            for product in strategy.products
        }

        def add(capability, cells, missing=frozenset()):
            parts = [
                batch._admit(
                    config,
                    capability,
                    {cell},
                    providers,
                    work_dir=work_dir / capability / str(index),
                    cache=cache_dir,
                    manifests={},
                )
                for index, cell in enumerate(cells - missing)
            ]
            provider = parts[0][0]
            result = PreflightResult(
                tuple(revision for _, part in parts for revision in part.revisions), [], {}
            )
            window = object.__new__(batch._WindowAdmission)
            window._receipts = {}
            window.capability = capability
            window.cells = frozenset(cells)
            window.candidates = [(provider, result, missing)]
            cache.windows[capability] = window

        for capability, cells in demands.items():
            missing = frozenset(
                cell
                for cell in cells
                if capability == "future-bar-minute" and cell.day == date(2025, 1, 3)
            )
            add(capability, cells, missing)
        add(
            "contract-observation",
            batch._catalog_observation_superset(cache.windows["future-contract-catalog"]),
        )
        cache.window_mode = True
        return {"capability": "future-contract-authority", "pinned": False, "receipt": {}}

    monkeypatch.setattr(batch, "resolve_authority", lambda *args: None)
    monkeypatch.setattr(batch, "_prepare_window_admissions", prepare)
    result = run(tmp_path, config_path, "null-window")
    assert all(
        table.equals(result.instances["strategy-1"].tables[name])
        for name, table in baseline.instances["strategy-1"].tables.items()
    )
    for path in (tmp_path / "null-baseline" / "strategy-1").glob("*.parquet"):
        assert (
            path.read_bytes() == (tmp_path / "null-window" / "strategy-1" / path.name).read_bytes()
        )

    # Keep the same missing bar, but make its session resolve a contract.
    required = _selector_data_with_null_on(None)
    required["future-bar-minute"] = data["future-bar-minute"]
    config_path = _selector_config(build, required)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["weight"] = 0.0
    config["dal"]["sources"]["future-contract-authority"] = ["fixture"]
    config_path.write_text(yaml.safe_dump(config))
    decisions = []
    original_decide = WeightStub.decide

    def capture(self, as_of, view):
        decisions.append(as_of.date())
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", capture)
    with pytest.raises(batch.BatchError, match="required cells missing"):
        run(tmp_path, config_path, "null-required")
    assert date(2025, 1, 2) in decisions
    assert date(2025, 1, 3) not in decisions


def test_window_incremental_clock_matches_non_history_tables_and_keeps_clock_provenance(
    tmp_path, monkeypatch
):
    from datetime import datetime

    from joseph_dal import CoverageCell
    from test_batch_weights import shanghai
    from weight_stub import WeightStub

    from joseph_mini.batch_results import read_results, resolve_manifest_receipts

    data = rows()
    for row in list(data["example-bars"]):
        if row["day"] == "2025-01-02":
            data["example-bars"].append(
                {
                    key: value.replace("2025-01-02", "2024-12-31")
                    if isinstance(value, str)
                    else value
                    for key, value in row.items()
                }
            )
    for row in data["example-bars"]:
        row["known_at"] = row["timestamp"]
    monkeypatch.setattr(WeightStub, "lookback_sessions", 1)
    monkeypatch.setattr(
        WeightStub,
        "demands",
        lambda self, start, end: [
            CoverageCell(self.clock, day, product)
            for day in (*self.warmup_dates, *self.sessions)
            for product in self.products
        ],
    )
    config_path, _, _ = _window_replay_fixture_with_data(tmp_path, monkeypatch, data)
    revisions = {}
    for receipt in (tmp_path / "baseline-work" / "cache").rglob("receipt.json"):
        capability = json.loads(receipt.read_text())["capability_id"]
        revisions.setdefault(capability, []).append(str(receipt.parent))
    pinned = yaml.safe_load(config_path.read_text())
    pinned["dal"].pop("cache_dir")
    pinned["dal"]["sources"].pop("future-contract-authority")
    pinned["dal"]["revisions"] = revisions
    pinned_path = tmp_path / "pinned.yaml"
    pinned_path.write_text(yaml.safe_dump(pinned))
    run(tmp_path, pinned_path, "pinned")

    def clock_request(self):
        return (
            {
                CoverageCell(self.clock, day, "IF"): {
                    datetime.fromisoformat(shanghai(day.isoformat(), clock))
                    for clock in ("09:35", "15:00")
                }
                for day in (*self.warmup_dates, *self.sessions)
            },
            {"close"},
        )

    monkeypatch.setattr(WeightStub, "incremental_clock_request", clock_request, raising=False)
    monkeypatch.setattr(batch, "_GOVERNED", batch._GOVERNED | {"example-bars"})
    monkeypatch.setattr(
        batch._ParsedWindow, "__init__", lambda *args, **kwargs: pytest.fail("parsed window used")
    )
    run(tmp_path, config_path, "incremental")
    paths = list((tmp_path / "baseline" / "strategy-1").glob("*.parquet"))
    assert paths
    for path in paths:
        for name in ("pinned", "incremental"):
            assert path.read_bytes() == (tmp_path / name / "strategy-1" / path.name).read_bytes()
    manifest = json.loads((tmp_path / "incremental" / "manifest.json").read_text())
    provenance = [
        item
        for item in resolve_manifest_receipts(manifest)["instances"][0]["provenance"]
        if item["capability"] == "example-bars"
    ]
    assert len(provenance) == 3
    assert [item["revisions"][0]["scope"][0]["day"] for item in provenance] == [
        "2024-12-31",
        "2025-01-02",
        "2025-01-03",
    ]
    receipts = [item["revisions"][0]["receipt"] for item in provenance]
    assert len(receipts) == 3
    assert all(receipt == receipts[0] for receipt in receipts)
    assert read_results(tmp_path / "incremental").instances["strategy-1"]


def _window_replay_fixture_with_data(tmp_path, monkeypatch, data):
    original = globals()["rows"]
    monkeypatch.setitem(globals(), "rows", lambda: data)
    try:
        return _window_replay_fixture(tmp_path, monkeypatch)
    finally:
        monkeypatch.setitem(globals(), "rows", original)
