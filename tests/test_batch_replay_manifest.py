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


def test_extra_dates_do_not_expand_daily_scope_or_reparse_manifest(tmp_path, monkeypatch):
    from joseph_dal.preflight import PreflightResult
    from joseph_dal.streaming import ScopedRevision

    capability = "contract-observation"
    first = date(2025, 1, 1)
    cells = [CoverageCell(capability, first + timedelta(days=i), "IF") for i in range(101)]
    manifest = replay_manifest(capability, cells)
    revisions = tuple(ScopedRevision(object(), frozenset({item}), object()) for item in cells)
    result = PreflightResult(revisions, [], {"revisions": []})
    config = SimpleNamespace(dal=SimpleNamespace(sources={capability: ["fixture"]}))
    counts = {"parse": 0, "select": 0}
    parse = batch._manifest_demand

    def count_parse(*args):
        counts["parse"] += 1
        return parse(*args)

    def select(*args, **kwargs):
        counts["select"] += 1
        return "fixture", result

    monkeypatch.setattr(batch, "_manifest_demand", count_parse)
    monkeypatch.setattr(batch, "select_preflight", select)
    admissions = batch._AdmissionCache()
    for item in (cells[0], cells[1], cells[0]):
        _, admitted = _admit_cached(
            config,
            capability,
            {item},
            {},
            admissions,
            work_dir=tmp_path,
            cache_dir=None,
            manifests={capability: manifest},
            allow_manifest_subset=True,
        )
        scoped = batch._daily_admitted(admissions, admitted, {item})
        assert len(scoped.revisions) == 1
        assert scoped.revisions[0].scope == frozenset({item})
    assert counts == {"parse": 1, "select": 1}


def test_scoped_provenance_preserves_overlapping_pins_and_shares_identical_scopes():
    from joseph_dal.preflight import PreflightResult

    target = cell("contract-catalog", "2025-01-02", "IF")
    extra = cell("contract-catalog", "2025-01-02", "IC")
    revisions = [
        {
            "record": {"source": "fixture", "revision_id": pin, "content_digest": pin},
            "scope": [row(target), row(extra)],
        }
        for pin in ("a", "b")
    ]
    admitted = PreflightResult((), [], {"revisions": revisions})
    cache = batch._AdmissionCache()
    manifests = {"contract-catalog": {}}
    first = batch._cached_provenance(
        cache, "contract-catalog", "fixture", admitted, manifests, {target}
    )
    second = batch._cached_provenance(
        cache, "contract-catalog", "fixture", admitted, manifests, {target}
    )
    assert [item["revision_id"] for item in first["revisions"]] == ["a", "b"]
    assert all(item["scope"] == [row(target)] for item in first["revisions"])
    assert first["revisions"] is second["revisions"]


def test_irrelevant_revisions_do_not_increase_daily_validation_or_decode(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    from joseph_dal import CapabilityDeclaration, Window, publish_revision
    from joseph_dal.batch import discover_batch_providers, select_preflight
    from joseph_dal.universe_filter import admitted_observations
    from joseph_dal.verify import AdmittedRevision

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/batch-fixture"))
    import batch_fixture

    provider = batch_fixture.FixtureProvider
    monkeypatch.setattr(
        provider,
        "capabilities",
        provider.capabilities
        + (
            CapabilityDeclaration(
                capability_id="contract-observation",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    counts = {"verify": 0, "coverage": 0, "decode": 0}
    verify, coverage, events = AdmittedRevision.verify_file, provider.coverage, provider.iter_events

    def count_verify(self, *args, **kwargs):
        counts["verify"] += 1
        return verify(self, *args, **kwargs)

    def count_coverage(revision):
        counts["coverage"] += 1
        return coverage(revision)

    def count_events(revision, capability):
        for item in events(revision, capability):
            counts["decode"] += 1
            yield item

    monkeypatch.setattr(AdmittedRevision, "verify_file", count_verify)
    monkeypatch.setattr(provider, "coverage", staticmethod(count_coverage))
    monkeypatch.setattr(provider, "iter_events", staticmethod(count_events))
    providers = discover_batch_providers([batch_fixture])
    capability = "contract-observation"
    start = date(2025, 1, 1)
    namespace = tmp_path / "cache" / ("provider-" + hashlib.sha256(b"fixture").hexdigest())
    namespace.mkdir(parents=True)
    cells = []
    for i in range(101):
        day = start + timedelta(days=i)
        cell = CoverageCell(capability, day, "IF")
        cells.append(cell)
        rows = [
            {
                "day": day.isoformat(),
                "subject": "IF",
                "symbol": "IF",
                "trading_date": day.isoformat(),
                "timestamp": f"{day}T09:00:00+00:00",
            }
        ]
        publish_revision(
            batch_fixture._Rows(rows),
            capability,
            Window(start=day, end=day),
            namespace / str(i),
            receipt_name="receipt.json",
        )
    observed = []
    startups = []
    for size in (1, 101):
        manifest = build_input_manifest(
            tmp_path / "cache",
            "fixture",
            capability,
            cells[:size],
            work_dir=tmp_path / "build",
            providers=providers,
        )
        counts.update(verify=0, coverage=0, decode=0)
        _, full = select_preflight(
            cells[:size],
            ["fixture"],
            providers,
            work_dir=tmp_path / f"startup-{size}",
            manifest=manifest,
        )
        startups.append(dict(counts))
        counts.update(verify=0, coverage=0, decode=0)
        daily = batch._daily_admitted(batch._AdmissionCache(), full, {cells[0]})
        rows, _ = admitted_observations(daily, frozenset({cells[0]}))
        assert len(rows) == 1
        observed.append(dict(counts))
    assert startups[1]["coverage"] == 101 and startups[0]["coverage"] == 1
    assert observed[0] == observed[1] == {"verify": 2, "coverage": 1, "decode": 1}


def test_daily_catalog_preserves_late_completeness_and_overlap_checks(tmp_path, monkeypatch):
    from dataclasses import replace
    from datetime import UTC, datetime

    from joseph_dal import Window, publish_revision
    from joseph_dal.batch import discover_batch_providers, select_preflight
    from joseph_dal.preflight import PreflightResult
    from joseph_dal.universe_filter import admitted_catalog
    from test_batch_universe_wiring import _activate_selector_fixture
    from test_batch_weights import env_builder

    env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    import batch_fixture

    provider = batch_fixture.FixtureProvider
    original_coverage = provider.coverage

    def late_completeness(revision):
        coverage = original_coverage(revision)
        evidence = tuple(
            replace(item, known_at=datetime(2025, 1, 2, 10, tzinfo=UTC))
            for item in coverage.catalog_completeness
        )
        return replace(coverage, catalog_completeness=evidence)

    monkeypatch.setattr(provider, "coverage", staticmethod(late_completeness))

    day = date(2025, 1, 2)
    capability = "contract-catalog"
    requested = CoverageCell(capability, day, "CFFEX.IF")
    rows = [
        {
            "day": day.isoformat(),
            "subject": "CFFEX.IF",
            "timestamp": f"{day}T08:00:00+00:00",
            "known_at": f"{day}T08:00:00+00:00",
            "symbol": "CFFEX.IF2502",
            "listing_date": "2024-06-01",
            "maturity_date": "2025-02-21",
            "field_known_at": {},
        }
    ]
    root = tmp_path / "catalog"
    publish_revision(
        batch_fixture._Rows(rows),
        capability,
        Window(start=day, end=day),
        root,
        receipt_name="receipt.json",
    )
    providers = discover_batch_providers([batch_fixture])
    _, result = select_preflight(
        {requested}, ["fixture"], providers, work_dir=tmp_path / "work", revisions=(root,)
    )
    daily = batch._daily_admitted(batch._AdmissionCache(), result, {requested})
    for source in (result, daily):
        with pytest.raises(ValueError, match="completeness evidence"):
            admitted_catalog(source, requested, datetime(2025, 1, 2, 9, tzinfo=UTC))
    duplicate = PreflightResult(result.revisions * 2, result.journal, result.manifest)
    daily_duplicate = batch._daily_admitted(batch._AdmissionCache(), duplicate, {requested})
    with pytest.raises(ValueError, match="overlapping catalog revisions"):
        admitted_catalog(daily_duplicate, requested, datetime(2025, 1, 2, 11, tzinfo=UTC))


@pytest.mark.parametrize("different_products", [False, True])
def test_selector_replays_catalog_and_observation_once(tmp_path, monkeypatch, different_products):
    import json
    from copy import deepcopy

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

    data = _selector_data_with_null_on(None)
    if different_products:
        for capability in (
            "example-bars",
            "contract-bars-5m",
            "contract-day",
            "execution-costs",
            "contract-catalog",
            "contract-observation",
        ):
            originals = [row for row in data[capability] if "IF" in json.dumps(row)]
            data[capability].extend(
                json.loads(json.dumps(row).replace("IF", "IC")) for row in originals
            )
    config = _selector_config(build, data)
    config_data = yaml.safe_load(config.read_text())
    config_data["strategies"].append(deepcopy(config_data["strategies"][0]))
    if different_products:
        config_data["strategies"][1]["params"].update(
            products=["IC"], primary_instrument="CFFEX.IC%1"
        )
    config.write_text(yaml.safe_dump(config_data))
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
    provenance_counts = {capability: 0 for capability in targets}
    original_provenance = batch._provenance

    def count_provenance(capability, provider, result):
        if capability in targets:
            provenance_counts[capability] += 1
        return original_provenance(capability, provider, result)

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
    monkeypatch.setattr(batch, "_provenance", count_provenance)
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
    assert provenance_counts == {"contract-catalog": 1, "contract-observation": 1}
    records = []
    for instance in ("strategy-1", "strategy-2"):
        for name, table in baseline.instances[instance].tables.items():
            assert table.equals(replay.instances[instance].tables[name])
        entries = next(
            item["provenance"]
            for item in replay.manifest["instances"]
            if item["instance_id"] == instance
        )
        assert all(sum(item["capability"] == target for item in entries) == 1 for target in targets)
        records.append([entry for entry in entries if entry["capability"] in targets])
    if different_products:
        for index, product in enumerate(("IF", "IC")):
            assert all(
                product in cell["symbol"]
                for entry in records[index]
                for row in entry["revisions"]
                for cell in row["scope"]
            )
    else:
        assert records[0] == records[1]
        records[0][0]["revisions"][0]["scope"].clear()
        assert records[1][0]["revisions"][0]["scope"]


def test_clockless_manifest_retry_keeps_used_provenance(tmp_path, monkeypatch):
    import json

    import yaml
    from joseph_dal.batch import discover_batch_providers
    from joseph_dal.universe_filter import DataError, Resolved
    from joseph_dal_universe_futures import FuturesUniverseFilter
    from test_batch_universe_wiring import (
        _activate_selector_fixture,
        _selector_config,
        _selector_data_with_null_on,
    )
    from test_batch_weights import env_builder, run

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    import batch_fixture
    from weight_stub import WeightStub

    first = date(2025, 1, 2)
    data = _selector_data_with_null_on(None)
    data["example-bars"] = [row for row in data["example-bars"] if row["day"] != first.isoformat()]
    for row in data["contract-observation"]:
        if row["day"] == "2024-12-31":
            row["open_interest"]["known_at"] = "2025-01-02T00:30:00+00:00"
    monkeypatch.setattr(
        WeightStub,
        "demands",
        lambda self, start, end: [CoverageCell("example-bars", date(2025, 1, 3), "IF")],
    )
    config = _selector_config(build, data)
    demands = {}
    original_select = batch.select_preflight

    def capture(demand, *args, **kwargs):
        cells = frozenset(demand)
        demands.setdefault(next(iter(cells)).capability_id, set()).update(cells)
        return original_select(cells, *args, **kwargs)

    monkeypatch.setattr(batch, "select_preflight", capture)
    run(tmp_path, config, "baseline")
    providers = discover_batch_providers([batch_fixture])
    manifests = {
        cap: build_input_manifest(
            tmp_path / "baseline-work" / "cache",
            "fixture",
            cap,
            cells,
            work_dir=tmp_path / "build",
            providers=providers,
        )
        for cap, cells in demands.items()
    }
    config_data = yaml.safe_load(config.read_text())
    config_data["dal"].pop("cache_dir")
    config_data["dal"]["replay_manifests"] = {}
    for cap, manifest in manifests.items():
        path = tmp_path / f"{cap}.json"
        path.write_text(json.dumps(manifest))
        config_data["dal"]["replay_manifests"][cap] = str(path)
    config.write_text(yaml.safe_dump(config_data))
    outcomes = []
    constructions = {"contract-catalog": 0, "contract-observation": 0}
    original_provenance = batch._provenance

    def count_provenance(capability, provider, result):
        if capability in constructions:
            constructions[capability] += 1
        return original_provenance(capability, provider, result)

    monkeypatch.setattr(batch, "_provenance", count_provenance)
    original_resolve = FuturesUniverseFilter.resolve

    def capture_resolve(self, day, previous_day, inputs, selector, instance, options):
        result = original_resolve(self, day, previous_day, inputs, selector, instance, options)
        if day == first:
            outcomes.append((inputs["cutoff"], result, set(inputs)))
        return result

    monkeypatch.setattr(FuturesUniverseFilter, "resolve", capture_resolve)
    replay = run(tmp_path, config, "replay")
    assert len(outcomes) == 2
    assert outcomes[0][0].hour == 0 and isinstance(outcomes[0][1], DataError)
    assert {"catalog", "observations"} <= outcomes[0][2]
    assert outcomes[1][0] > outcomes[0][0] and isinstance(outcomes[1][1], Resolved)
    assert constructions == {"contract-catalog": 1, "contract-observation": 1}
    entries = replay.manifest["instances"][0]["provenance"]
    for capability in ("contract-catalog", "contract-observation"):
        selected = [entry for entry in entries if entry["capability"] == capability]
        assert len(selected) == 1
        actual = {
            (item["revision_id"], item["content_digest"]) for item in selected[0]["revisions"]
        }
        expected = {
            (item["record"]["revision_id"], item["record"]["content_digest"])
            for item in manifests[capability]["revisions"]
        }
        assert actual == expected
        assert len(selected[0]["revisions"]) == len(expected)


def test_two_products_replay_combined_manifests_without_cross_scope(tmp_path, monkeypatch):
    import json
    from collections import Counter

    import yaml
    from joseph_dal.batch import discover_batch_providers
    from test_batch_weights import env_builder, rows, run

    from joseph_mini.weights import WeightReplay

    data = rows()
    for capability in ("example-bars", "contract-bars-5m", "contract-day", "execution-costs"):
        originals = [row for row in data[capability] if "IF" in json.dumps(row)]
        data[capability].extend(
            json.loads(json.dumps(row).replace("IF", "IC")) for row in originals
        )
    build = env_builder(tmp_path, monkeypatch)
    config = build(data)
    import batch_fixture
    from weight_stub import WeightStub

    data["index-bars-5m"] = data.pop("example-bars")
    # The fixture file is written by build; update it with the chosen clock.
    (tmp_path / "rows.json").write_text(json.dumps(data))
    monkeypatch.setattr(WeightStub, "clock", "index-bars-5m")
    monkeypatch.setattr(
        WeightStub,
        "demands",
        lambda self, start, end: [
            CoverageCell(self.clock, day, product)
            for day in self.sessions
            for product in self.products
        ],
    )

    config_data = yaml.safe_load(config.read_text())
    config_data["dal"]["sources"]["index-bars-5m"] = config_data["dal"]["sources"].pop(
        "example-bars"
    )
    config_data["strategies"].append(
        {
            "klass": "WeightStub",
            "params": {"products": ["IC"], "primary_instrument": "CFFEX.IC2502", "weight": 0.6},
        }
    )
    config.write_text(yaml.safe_dump(config_data))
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
        cap: build_input_manifest(
            tmp_path / "baseline-work" / "cache",
            "fixture",
            cap,
            cells,
            work_dir=tmp_path / "build",
            providers=providers,
        )
        for cap, cells in demands.items()
    }
    config_data["dal"].pop("cache_dir")
    config_data["dal"]["replay_manifests"] = {}
    for cap, manifest in manifests.items():
        path = tmp_path / f"{cap}.json"
        path.write_text(json.dumps(manifest))
        config_data["dal"]["replay_manifests"][cap] = str(path)
    config.write_text(yaml.safe_dump(config_data))
    calls = Counter()
    original_load = WeightReplay.load
    original_decide = WeightStub.decide
    seen_products = []
    row_sets = []

    def check_load(self, events, calendar, *args, **kwargs):
        rows = events["contract-day"]
        row_sets.append(rows)
        products = {row["product"] for row in rows}
        seen_products.append(products)
        assert products == set(self.products)
        with pytest.raises(TypeError):
            rows[0]["product"] = "changed"
        return original_load(self, events, calendar, *args, **kwargs)

    def strict_select(demand, *args, **kwargs):
        cells = frozenset(demand)
        cap = next(iter(cells)).capability_id
        calls[cap] += 1
        assert kwargs["manifest"] == manifests[cap]
        assert kwargs["cache_dir"] is None
        assert cells == demands[cap]
        return original_select(cells, *args, **kwargs)

    monkeypatch.setattr(WeightReplay, "load", check_load)

    def check_decide(self, as_of, view):
        assert {row["subject"] for row in view.rows(self.clock)} <= set(self.products)
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", check_decide)
    monkeypatch.setattr(
        batch_fixture.FixtureProvider, "acquire", lambda *a, **k: pytest.fail("acquire")
    )
    monkeypatch.setattr(batch, "select_preflight", strict_select)
    replay = run(tmp_path, config, "replay")
    assert calls == {cap: 1 for cap in demands}
    assert seen_products == [{"IF"}, {"IC"}]
    assert row_sets[0] is not row_sets[1]
    for instance in ("strategy-1", "strategy-2"):
        for name, table in baseline.instances[instance].tables.items():
            assert table.equals(replay.instances[instance].tables[name])
        expected_product = "IF" if instance == "strategy-1" else "IC"
        entries = next(
            item["provenance"]
            for item in replay.manifest["instances"]
            if item["instance_id"] == instance
        )
        for entry in entries:
            if entry["capability"] in {"contract-day", "index-bars-5m", "contract-bars-5m"}:
                assert {cell["symbol"] for row in entry["revisions"] for cell in row["scope"]} == {
                    expected_product
                }


def test_calendar_manifest_prefix_and_extra_cells_stay_scoped(tmp_path, monkeypatch):
    from datetime import datetime
    from pathlib import Path

    from joseph_dal import Window, publish_revision
    from joseph_dal.batch import discover_batch_providers, select_preflight

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/batch-fixture"))
    import batch_fixture

    start, end = date(2025, 1, 2), date(2025, 1, 3)
    days = [date(2024, 12, 30) + timedelta(days=i) for i in range(6)]
    rows = [
        {
            "day": day.isoformat(),
            "subject": None,
            "timestamp": f"{day}T00:00:00+00:00",
            "is_trading": day != date(2025, 1, 1),
        }
        for day in days
    ]
    root = tmp_path / "calendar"
    publish_revision(
        batch_fixture._Rows(rows),
        "trading_calendar",
        Window(start=days[0], end=days[-1]),
        root,
        receipt_name="receipt.json",
    )
    providers = discover_batch_providers([batch_fixture])
    demand = {CoverageCell("trading_calendar", day, None) for day in days}
    _, admitted = select_preflight(
        demand, ["fixture"], providers, work_dir=tmp_path / "create", revisions=(root,)
    )
    manifest = admitted.manifest
    config = SimpleNamespace(
        start=start, end=end, dal=SimpleNamespace(sources={"trading_calendar": ["fixture"]})
    )
    cache = batch._AdmissionCache()
    calls = []
    original_select, calendar_days = batch.select_preflight, batch._calendar_days
    observed = []

    def select(*args, **kwargs):
        calls.append(1)
        assert frozenset(args[0]) == demand
        return original_select(*args, **kwargs)

    def inspect(events):
        data = list(events)
        observed.extend(row["day"] for row in data)
        return calendar_days(data)

    monkeypatch.setattr(batch, "select_preflight", select)
    monkeypatch.setattr(batch, "_calendar_days", inspect)
    for _ in range(2):
        strategy = SimpleNamespace(warmup_sessions=1)
        batch._plan(
            config,
            strategy,
            providers,
            work_dir=tmp_path / "plan",
            cache=None,
            manifests={"trading_calendar": manifest},
            revisions=(),
            admission_cache=cache,
        )
        assert strategy.sessions == [start, end]
        assert strategy.warmup_dates == [date(2024, 12, 31)]
    assert len(calls) == 1
    assert date(2025, 1, 4).isoformat() not in observed
    assert datetime.fromisoformat(rows[-1]["timestamp"]).date() == date(2025, 1, 4)

    from copy import deepcopy

    broken = deepcopy(manifest)
    broken["demand"] = [row for row in broken["demand"] if row["day"] != start.isoformat()]
    with pytest.raises(BatchError, match="2025-01-02"):
        batch._plan(
            config,
            SimpleNamespace(warmup_sessions=1),
            providers,
            work_dir=tmp_path / "missing",
            cache=None,
            manifests={"trading_calendar": broken},
            revisions=(),
            admission_cache=batch._AdmissionCache(),
        )
    with pytest.raises(BatchError, match="insufficient coverage for trading_calendar"):
        batch._plan(
            config,
            SimpleNamespace(warmup_sessions=10),
            providers,
            work_dir=tmp_path / "short-warmup",
            cache=None,
            manifests={"trading_calendar": manifest},
            revisions=(),
            admission_cache=batch._AdmissionCache(),
        )


def test_manifest_execution_costs_reject_unrequested_days():
    from datetime import UTC, datetime

    class Costs:
        def cost(self, symbol, trading_day, at):
            return trading_day

    scoped = batch._ZonedCostInputs(Costs(), "UTC", allowed_days={date(2025, 1, 2)})
    assert scoped.cost("IF", date(2025, 1, 2), datetime.now(UTC)) == date(2025, 1, 2)
    with pytest.raises(ValueError, match="outside requested scope"):
        scoped.cost("IF", date(2025, 1, 3), datetime.now(UTC))


@pytest.mark.parametrize(
    "competing_clock", ["2025-01-02T10:00:00+00:00", "2025-01-02T09:00:00+00:00"]
)
@pytest.mark.parametrize("missing_scoped_row", [False, True])
def test_execution_costs_respect_each_manifest_revision_scope(
    tmp_path, monkeypatch, competing_clock, missing_scoped_row
):
    import json
    from datetime import UTC, datetime
    from pathlib import Path

    from joseph_dal import Window, publish_revision
    from joseph_dal.batch import discover_batch_providers
    from joseph_dal.execution_costs import ExecutionCostInputs
    from joseph_dal.verify import admit_receipt_file

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/batch-fixture"))
    import batch_fixture

    days = (date(2025, 1, 2), date(2025, 1, 3))
    manifest_rows = []
    for index, root_name in enumerate(("a", "b")):
        rows = []
        for day in days:
            symbol = "OTHER" if index == 1 and day == days[1] and missing_scoped_row else "IF"
            known = competing_clock if index == 0 else "2025-01-02T09:00:00+00:00"
            rows.append(
                {
                    "day": day.isoformat(),
                    "subject": None,
                    "timestamp": known,
                    "symbol": symbol,
                    "trading_date": day.isoformat(),
                    "known_at": known,
                    "rate": 0.01 if index == 0 else 0.02,
                    "fixed_per_lot": 0,
                    "multiplier": 300.0,
                }
            )
        root = tmp_path / root_name
        publish_revision(
            batch_fixture._Rows(rows, ("day", "subject", "timestamp")),
            "execution-costs",
            Window(start=days[0], end=days[1]),
            root,
            receipt_name="receipt.json",
        )
        admitted = admit_receipt_file(root, "receipt.json")
        manifest_rows.append(
            {
                "root": str(root),
                "record": json.loads(admitted.record.to_json()),
                "scope": [
                    {
                        "capability_id": "execution-costs",
                        "day": days[index].isoformat(),
                        "symbol": None,
                    }
                ],
            }
        )
    manifest = {
        "status": "success",
        "source": "fixture",
        "schema_version": "1",
        "capability_id": "execution-costs",
        "demand": [
            {"capability_id": "execution-costs", "day": day.isoformat(), "symbol": None}
            for day in days
        ],
        "revisions": manifest_rows,
    }
    config = SimpleNamespace(
        dal=SimpleNamespace(sources={"execution-costs": ["fixture"]}, revisions={})
    )
    strategy = SimpleNamespace(sessions=days, timezone="UTC")
    providers = discover_batch_providers([batch_fixture])
    monkeypatch.setattr(
        batch_fixture.FixtureProvider, "acquire", lambda *a, **k: pytest.fail("acquire")
    )
    result = batch._execution_cost_inputs(
        config,
        strategy,
        days[0],
        days[-1],
        providers,
        batch._AdmissionCache(),
        work_dir=tmp_path / "work",
        cache_dir=None,
        manifests={"execution-costs": manifest},
        base_dir=tmp_path,
        provenance=[],
    )
    at = datetime(2025, 1, 3, 12, tzinfo=UTC)
    assert result.cost("IF", days[0], at).rate == 0.01
    if missing_scoped_row:
        with pytest.raises(ValueError, match="missing or unavailable execution costs"):
            result.cost("IF", days[1], at)
    else:
        assert result.cost("IF", days[1], at).rate == 0.02
        pinned = ExecutionCostInputs(
            admit_receipt_file(Path(manifest_rows[1]["root"]), "receipt.json")
        )
        assert result.cost("IF", days[1], at) == pinned.cost("IF", days[1], at)

    legacy = batch._CombinedExecutionCostInputs(
        tuple(
            ExecutionCostInputs(admit_receipt_file(Path(item["root"]), "receipt.json"))
            for item in manifest_rows
        )
    )
    if competing_clock.endswith("T10:00:00+00:00"):
        assert legacy.cost("IF", days[1], at).rate == 0.01
    else:
        with pytest.raises(ValueError, match="conflicting execution costs"):
            legacy.cost("IF", days[0], at)

    path = Path(manifest_rows[1]["root"]) / "execution-costs.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(BatchError, match="data access failed for execution-costs"):
        batch._execution_cost_inputs(
            config,
            strategy,
            days[0],
            days[-1],
            providers,
            batch._AdmissionCache(),
            work_dir=tmp_path / "corrupt",
            cache_dir=None,
            manifests={"execution-costs": manifest},
            base_dir=tmp_path,
            provenance=[],
        )
