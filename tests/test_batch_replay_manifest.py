from datetime import date, timedelta
from types import SimpleNamespace

import pytest
from joseph_dal import CoverageCell

from joseph_mini import batch
from joseph_mini.batch import BatchError, _admit_cached
from joseph_mini.input_manifest import build_input_manifest

pytest_plugins = ("test_input_manifest",)


def cell(capability, day, symbol):
    return CoverageCell(capability, date.fromisoformat(day), symbol)


def row(value):
    return {
        "capability_id": value.capability_id,
        "day": value.day.isoformat(),
        "symbol": value.symbol,
    }


def replay_manifest(capability, cells):
    return {
        "status": "success",
        "capability_id": capability,
        "source": "fixture",
        "schema_version": "1",
        "revisions": [],
        "demand": [row(c) for c in cells],
    }


def test_stale_manifest_lists_every_missing_cell_without_dispatch(tmp_path, monkeypatch):
    capability = "contract-catalog"
    demand = {cell(capability, "2025-01-02", "IF"), cell(capability, "2025-01-03", "IC")}
    manifest = replay_manifest(capability, [cell(capability, "2025-01-01", "IF")])
    monkeypatch.setattr(batch, "select_preflight", lambda *a, **k: pytest.fail("dispatch"))
    with pytest.raises(BatchError) as exc:
        _admit_cached(
            None,
            capability,
            demand,
            {},
            {},
            work_dir=tmp_path,
            cache_dir=None,
            manifests={capability: manifest},
            allow_manifest_subset=True,
        )
    assert all(
        text in str(exc.value) for text in (capability, "2025-01-02", "IF", "2025-01-03", "IC")
    )


def test_stale_manifest_reports_more_than_fifty_cells(tmp_path, monkeypatch):
    capability = "contract-catalog"
    requested = {
        CoverageCell(capability, date(2025, 1, 1) + timedelta(days=i), "IF") for i in range(60)
    }
    manifest = replay_manifest(capability, [cell(capability, "2024-12-31", "IF")])
    monkeypatch.setattr(batch, "select_preflight", lambda *a, **k: pytest.fail("dispatch"))
    with pytest.raises(BatchError) as exc:
        _admit_cached(
            None,
            capability,
            requested,
            {},
            {},
            work_dir=tmp_path,
            cache_dir=None,
            manifests={capability: manifest},
            allow_manifest_subset=True,
        )
    assert all(item.day.isoformat() in str(exc.value) for item in requested)


def test_declared_demand_missing_from_valid_revision_scope(cached_bars, tmp_path, monkeypatch):
    cache_dir, cells, providers = cached_bars
    capability = "contract-bars-5m"
    manifest = build_input_manifest(
        cache_dir, "fixture", capability, cells, work_dir=tmp_path / "build", providers=providers
    )
    removed = manifest["revisions"].pop()
    missing = removed["scope"][0]
    config = SimpleNamespace(dal=SimpleNamespace(sources={capability: ["fixture"]}))
    monkeypatch.setattr(
        providers["fixture"].provider, "acquire", lambda *a, **k: pytest.fail("acquire")
    )
    with pytest.raises(BatchError) as exc:
        _admit_cached(
            config,
            capability,
            cells,
            providers,
            {},
            work_dir=tmp_path / "replay",
            cache_dir=None,
            manifests={capability: manifest},
            allow_manifest_subset=True,
        )
    assert all(missing[key] in str(exc.value) for key in ("capability_id", "day", "symbol"))


@pytest.mark.parametrize("capability", ["trading_calendar", "execution-costs"])
def test_non_subset_stale_manifest_reports_missing_before_select(capability, tmp_path, monkeypatch):
    requested = CoverageCell(capability, date(2025, 1, 3), None)
    old = CoverageCell(capability, date(2025, 1, 2), None)
    manifest = {
        **replay_manifest(capability, []),
        "demand": [{"capability_id": capability, "day": old.day.isoformat(), "symbol": None}],
    }
    config = SimpleNamespace(dal=SimpleNamespace(sources={capability: ["fixture"]}))
    monkeypatch.setattr(batch, "select_preflight", lambda *a, **k: pytest.fail("dispatch"))
    with pytest.raises(BatchError) as exc:
        batch._admit(
            config,
            capability,
            {requested},
            {},
            work_dir=tmp_path,
            cache=None,
            manifests={capability: manifest},
        )
    assert all(value in str(exc.value) for value in (capability, "2025-01-03", "None"))


def test_non_subset_manifest_superset_still_requires_exact_demand(tmp_path, monkeypatch):
    from joseph_dal.preflight import GapError

    capability = "trading_calendar"
    requested = CoverageCell(capability, date(2025, 1, 2), None)
    extra = CoverageCell(capability, date(2025, 1, 3), None)
    manifest = replay_manifest(capability, [requested, extra])
    config = SimpleNamespace(dal=SimpleNamespace(sources={capability: ["fixture"]}))

    def select(demand, *args, **kwargs):
        assert demand == {requested}
        raise ValueError("manifest identity or demand mismatch")

    monkeypatch.setattr(batch, "select_preflight", select)
    with pytest.raises(BatchError, match="data access failed") as exc:
        batch._admit(
            config,
            capability,
            {requested},
            {},
            work_dir=tmp_path,
            cache=None,
            manifests={capability: manifest},
        )
    assert not isinstance(exc.value.__cause__, GapError)


def test_invalid_manifest_is_not_misreported_as_gap(tmp_path):
    capability = "contract-catalog"
    demand = {cell(capability, "2025-01-02", "IF")}
    manifest = replay_manifest(capability, [next(iter(demand)), next(iter(demand))])
    with pytest.raises(BatchError, match="invalid DAL replay manifest"):
        _admit_cached(
            None,
            capability,
            demand,
            {},
            {},
            work_dir=tmp_path,
            cache_dir=None,
            manifests={capability: manifest},
            allow_manifest_subset=True,
        )


def test_replay_integrity_failure_is_distinct_from_missing_demand(tmp_path, monkeypatch):
    capability = "contract-catalog"
    requested = cell(capability, "2025-01-02", "IF")
    manifest = replay_manifest(capability, [requested])
    config = SimpleNamespace(dal=SimpleNamespace(sources={capability: ["fixture"]}))

    def fail(*args, **kwargs):
        assert kwargs["manifest"] is manifest
        assert kwargs["cache_dir"] is None
        raise ValueError("bad receipt")

    monkeypatch.setattr(batch, "select_preflight", fail)
    with pytest.raises(BatchError, match="data access failed") as exc:
        _admit_cached(
            config,
            capability,
            {requested},
            {},
            {},
            work_dir=tmp_path,
            cache_dir=None,
            manifests={capability: manifest},
            allow_manifest_subset=True,
        )
    assert "insufficient coverage" not in str(exc.value)


@pytest.mark.parametrize("capability", ["contract-catalog", "contract-observation"])
def test_subset_uses_full_demand_once_and_missing_manifest_keeps_daily_requests(
    capability, tmp_path, monkeypatch
):
    first = cell(capability, "2025-01-02", "IF")
    second = cell(capability, "2025-01-03", "IC")
    manifest = replay_manifest(capability, [first, second])
    calls = []

    def select(demand, *args, **kwargs):
        calls.append((frozenset(demand), kwargs["manifest"]))
        return "fixture", object()

    monkeypatch.setattr(batch, "select_preflight", select)
    config = SimpleNamespace(dal=SimpleNamespace(sources={capability: ["fixture"]}))
    for manifests, expected in (
        ({capability: manifest}, [{first, second}]),
        ({}, [{first}, {second}]),
    ):
        calls.clear()
        cache = {}
        for value in (first, second):
            _admit_cached(
                config,
                capability,
                {value},
                {},
                cache,
                work_dir=tmp_path,
                cache_dir=None,
                manifests=manifests,
                allow_manifest_subset=True,
            )
        assert [item[0] for item in calls] == list(map(frozenset, expected))


def test_selector_replays_catalog_and_observation_once(tmp_path, monkeypatch):
    import json

    import yaml
    from joseph_dal.batch import discover_batch_providers
    from test_batch_universe_wiring import (
        _activate_selector_fixture,
        _selector_config,
        _selector_data_with_null_on,
    )
    from test_batch_weights import env_builder, run

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    import batch_fixture

    config = _selector_config(build, _selector_data_with_null_on(None))
    targets = {"contract-catalog", "contract-observation"}
    demands = {}
    original_select = batch.select_preflight

    def capture(demand, *args, **kwargs):
        cells = frozenset(demand)
        capability = next(iter(cells)).capability_id
        demands.setdefault(capability, set()).update(cells)
        return original_select(cells, *args, **kwargs)

    monkeypatch.setattr(batch, "select_preflight", capture)
    baseline = run(tmp_path, config, "baseline")
    providers = discover_batch_providers([batch_fixture])
    manifests = {
        capability: build_input_manifest(
            tmp_path / "baseline-work" / "cache",
            "fixture",
            capability,
            demands[capability],
            work_dir=tmp_path / "build",
            providers=providers,
        )
        for capability in demands
    }
    counts = {capability: 0 for capability in targets}

    def replay_select(demand, *args, **kwargs):
        cells = frozenset(demand)
        capability = next(iter(cells)).capability_id
        if capability in targets:
            counts[capability] += 1
            assert cells == demands[capability]
            assert kwargs["manifest"] == manifests[capability]
            assert kwargs["cache_dir"] is None
        return original_select(cells, *args, **kwargs)

    monkeypatch.setattr(batch, "select_preflight", replay_select)
    config_data = yaml.safe_load(config.read_text())
    config_data["dal"].pop("cache_dir")
    config_data["dal"]["replay_manifests"] = {}
    for capability, manifest in manifests.items():
        path = tmp_path / f"{capability}.json"
        path.write_text(json.dumps(manifest))
        config_data["dal"]["replay_manifests"][capability] = str(path)
    config.write_text(yaml.safe_dump(config_data))
    replay = run(tmp_path, config, "replay")
    assert counts == {"contract-catalog": 1, "contract-observation": 1}
    for name, table in baseline.instances["strategy-1"].tables.items():
        assert table.equals(replay.instances["strategy-1"].tables[name])
