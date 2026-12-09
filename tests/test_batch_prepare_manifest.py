import json
from datetime import date
from pathlib import Path

import pytest
import yaml
from joseph_dal import CoverageCell
from joseph_dal.batch import discover_batch_providers, select_preflight

from joseph_mini import batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_results import read_results


@pytest.mark.parametrize("clock", ["2025-01-02T00:01:00+00:00", "2025-01-02T00:00:00+00:00"])
@pytest.mark.parametrize("missing_scoped", [False, True])
def test_preparation_preserves_each_cost_revision_scope(
    tmp_path, monkeypatch, clock, missing_scoped
):
    from joseph_dal import Window, publish_revision
    from test_batch_weights import env_builder, rows

    config_path = env_builder(tmp_path, monkeypatch)(rows())
    import batch_fixture

    original_acquire = batch_fixture.FixtureProvider.acquire
    cost_roots = []

    def acquire(self, cells, *, target_dir):
        if next(iter(cells)).capability_id != "execution-costs":
            return original_acquire(self, cells, target_dir=target_dir)
        index = len(cost_roots)
        records = []
        for day in ("2025-01-02", "2025-01-03"):
            symbol = (
                "OTHER" if index == 1 and day == "2025-01-03" and missing_scoped else "CFFEX.IF2502"
            )
            known = "2025-01-02T00:00:00+00:00" if index == 0 else clock
            records.append(
                {
                    "day": day,
                    "subject": None,
                    "timestamp": known,
                    "symbol": symbol,
                    "trading_date": day,
                    "known_at": known,
                    "rate": 0.0001 if index == 0 else 0.0002,
                    "fixed_per_lot": 0,
                    "multiplier": 300.0,
                }
            )
        root = target_dir / f"overlap-cost-{index}"
        publish_revision(
            batch_fixture._Rows(records, ("day", "subject", "timestamp")),
            "execution-costs",
            Window(start=date(2025, 1, 2), end=date(2025, 1, 3)),
            root,
            receipt_name="receipt.json",
        )
        cost_roots.append(root)
        return (root,)

    monkeypatch.setattr(batch_fixture.FixtureProvider, "acquire", acquire)
    monkeypatch.setattr(
        batch_fixture.FixtureProvider, "closed_week_before", staticmethod(lambda: date(2025, 1, 3))
    )

    def run(out, end, *options):
        return main(
            [
                "batch",
                "--path-config",
                str(config_path),
                "--dir-output",
                str(out),
                "--start",
                "2025-01-02",
                "--end",
                end,
                *options,
            ]
        )

    first = tmp_path / "first"
    assert run(first, "2025-01-02", "--prepare") == 0
    expanded = tmp_path / "expanded"
    status = run(expanded, "2025-01-03", "--prepare", "--base-inputs", str(first / "inputs"))
    if missing_scoped:
        assert status == 1
        assert not (expanded / "manifest.json").exists()
        return
    assert status == 0
    doc = json.loads((expanded / "inputs" / "execution-costs.json").read_text())
    assert [row["scope"][0]["day"] for row in doc["revisions"]] == ["2025-01-02", "2025-01-03"]
    config = yaml.safe_load(config_path.read_text())
    config["dal"].pop("cache_dir")
    config["dal"]["replay_manifests"] = {
        p.stem: str(p) for p in (expanded / "inputs").glob("*.json") if not p.name.startswith("_")
    }
    replay_path = tmp_path / "strict.yaml"
    replay_path.write_text(yaml.safe_dump(config))
    replay = tmp_path / "strict"
    assert (
        main(
            [
                "batch",
                "--path-config",
                str(replay_path),
                "--dir-output",
                str(replay),
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-03",
            ]
        )
        == 0
    )
    prepared_result, strict_result = read_results(expanded), read_results(replay)
    for name, table in prepared_result.instances["strategy-1"].tables.items():
        assert table.equals(strict_result.instances["strategy-1"].tables[name])
    cost_file = cost_roots[1] / "execution-costs.json"
    cost_file.write_bytes(cost_file.read_bytes() + b" ")
    assert (
        main(
            [
                "batch",
                "--path-config",
                str(replay_path),
                "--dir-output",
                str(tmp_path / "tampered-replay"),
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-03",
            ]
        )
        == 1
    )
    previous = len(cost_roots)
    assert (
        run(
            tmp_path / "tampered-expand",
            "2025-01-03",
            "--prepare",
            "--base-inputs",
            str(expanded / "inputs"),
        )
        == 1
    )
    assert len(cost_roots) == previous


def test_cli_prepares_expands_and_replays_immutable_inputs(tmp_path, monkeypatch, capsys):
    from test_batch_universe_wiring import (
        _activate_selector_fixture,
        _selector_config,
        _selector_data_with_null_on,
    )
    from test_batch_weights import env_builder

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    import batch_fixture

    config_path = _selector_config(build, _selector_data_with_null_on(None))
    base = ["batch", "--path-config", str(config_path)]
    original_daily = batch._daily_admitted
    prepared_capabilities = set()

    def check_daily(cache, result, cells):
        requested = frozenset(cells)
        if cache.prepared is not None:
            before = set(cache.scopes)
            assert all(item.scope <= requested for item in result.revisions)
            prepared_capabilities.update(cell.capability_id for cell in requested)
            narrowed = original_daily(cache, result, requested)
            assert set(cache.scopes) == before
            return narrowed
        return original_daily(cache, result, requested)

    monkeypatch.setattr(batch, "_daily_admitted", check_daily)

    def command(output, start, end, *options):
        return main([*base, "--dir-output", str(output), "--start", start, "--end", end, *options])

    old = tmp_path / "old"
    assert command(old, "2025-01-02", "2025-01-02", "--prepare") == 0
    assert "acquisition is allowed" in capsys.readouterr().err
    old_paths = sorted(p for p in (old / "inputs").glob("*.json") if not p.name.startswith("_"))
    old_data = {p.stem: json.loads(p.read_text()) for p in old_paths}
    old_bytes = {p: p.read_bytes() for p in old_paths}
    old_bytes[old / "inputs" / "_index.json"] = (old / "inputs" / "_index.json").read_bytes()
    assert {"contract-catalog", "contract-observation", "contract-bars-5m"} <= old_data.keys()
    assert read_results(old).run["input_mode"] == "prepare"
    calls = []
    requested = []
    acquire = batch_fixture.FixtureProvider.acquire
    original_select = batch.select_preflight

    def record(self, cells, *, target_dir):
        calls.extend(cells)
        return acquire(self, cells, target_dir=target_dir)

    monkeypatch.setattr(batch_fixture.FixtureProvider, "acquire", record)

    def capture(demand, *args, **kwargs):
        cells = frozenset(demand)
        if kwargs.get("cache_dir") is not None:
            requested.extend(cells)
        return original_select(cells, *args, **kwargs)

    monkeypatch.setattr(batch, "select_preflight", capture)
    unchanged = tmp_path / "unchanged"
    assert (
        command(
            unchanged, "2025-01-02", "2025-01-02", "--prepare", "--base-inputs", str(old / "inputs")
        )
        == 0
    )
    assert not calls and not requested
    assert {"execution-costs", "contract-catalog", "contract-observation"} <= prepared_capabilities
    expanded = tmp_path / "expanded"
    assert (
        command(
            expanded, "2025-01-02", "2025-01-03", "--prepare", "--base-inputs", str(old / "inputs")
        )
        == 0
    )
    assert all(p.read_bytes() == value for p, value in old_bytes.items())
    old_cells = {
        (cap, row["day"], row["symbol"]) for cap, doc in old_data.items() for row in doc["demand"]
    }
    assert calls
    assert all(
        (c.capability_id, c.day.isoformat() if c.day else None, c.symbol) not in old_cells
        for c in calls
    )
    assert all(
        (c.capability_id, c.day.isoformat() if c.day else None, c.symbol) not in old_cells
        for c in requested
    )
    phases = [cell.capability_id for cell in requested]
    assert phases.index("contract-catalog") < phases.index("contract-observation")
    new_data = {
        p.stem: json.loads(p.read_text())
        for p in (expanded / "inputs").glob("*.json")
        if not p.name.startswith("_")
    }
    providers = discover_batch_providers([batch_fixture])
    for capability, document in new_data.items():
        assert (
            document["revisions"][: len(old_data[capability]["revisions"])]
            == old_data[capability]["revisions"]
        )
        cells = [
            CoverageCell(
                row["capability_id"],
                date.fromisoformat(row["day"]) if row["day"] else None,
                row["symbol"],
            )
            for row in document["demand"]
        ]
        _, result = select_preflight(
            cells,
            ["fixture"],
            providers,
            work_dir=tmp_path / "verify" / capability,
            manifest=document,
        )
        assert result.manifest["status"] == "success"

    config = yaml.safe_load(config_path.read_text())
    config["dal"].pop("cache_dir")
    calls.clear()
    requested.clear()
    for name, original, start, end in (
        ("old-replay", old, "2025-01-02", "2025-01-02"),
        ("new-replay", expanded, "2025-01-02", "2025-01-03"),
    ):
        config["dal"]["replay_manifests"] = {
            p.stem: str(p)
            for p in (original / "inputs").glob("*.json")
            if not p.name.startswith("_")
        }
        replay_config = tmp_path / f"{name}.yaml"
        replay_config.write_text(yaml.safe_dump(config))
        assert (
            main(
                [
                    "batch",
                    "--path-config",
                    str(replay_config),
                    "--dir-output",
                    str(tmp_path / name),
                    "--start",
                    start,
                    "--end",
                    end,
                ]
            )
            == 0
        )
        expected, replay = read_results(original), read_results(tmp_path / name)
        assert replay.run["input_mode"] == "strict-replay"
        prepared_docs = {
            p.stem: json.loads(p.read_text())
            for p in (original / "inputs").glob("*.json")
            if not p.name.startswith("_")
        }
        for capability, document in prepared_docs.items():
            expected_ids = {
                (
                    row["record"]["capability_id"],
                    row["record"]["source"],
                    row["record"]["schema_version"],
                    row["record"]["revision_id"],
                    row["record"]["content_digest"],
                )
                for row in document["revisions"]
            }
            assert {
                (
                    row["capability_id"],
                    row["source"],
                    row["schema_version"],
                    row["revision_id"],
                    row["content_digest"],
                )
                for row in replay.run["input_identities"][capability]
            } == expected_ids
        for instance, result in expected.instances.items():
            for table, value in result.tables.items():
                assert value.equals(replay.instances[instance].tables[table])
    assert not calls and not requested

    import shutil

    missing = tmp_path / "missing-inputs"
    shutil.copytree(old / "inputs", missing)
    (missing / "contract-day.json").unlink()
    calls.clear()
    assert (
        command(
            tmp_path / "missing-prepare",
            "2025-01-02",
            "2025-01-03",
            "--prepare",
            "--base-inputs",
            str(missing),
        )
        == 1
    )
    assert not calls

    corrupt_manifest = old_data["contract-day"]
    root = Path(corrupt_manifest["revisions"][0]["root"])
    file = root / corrupt_manifest["revisions"][0]["record"]["files"][0]["path"]
    original_bytes = file.read_bytes()
    file.write_bytes(original_bytes + b" ")
    assert (
        command(
            tmp_path / "bad-prepare",
            "2025-01-02",
            "2025-01-03",
            "--prepare",
            "--base-inputs",
            str(old / "inputs"),
        )
        == 1
    )
    assert not (tmp_path / "bad-prepare" / "manifest.json").exists()
    replay_config = tmp_path / "old-replay.yaml"
    assert (
        main(
            [
                "batch",
                "--path-config",
                str(replay_config),
                "--dir-output",
                str(tmp_path / "bad-replay"),
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-02",
            ]
        )
        == 1
    )
    file.write_bytes(original_bytes)
    (root / "receipt.json").unlink()
    calls.clear()
    assert (
        command(
            tmp_path / "missing-receipt",
            "2025-01-02",
            "2025-01-03",
            "--prepare",
            "--base-inputs",
            str(old / "inputs"),
        )
        == 1
    )
    assert not calls


def test_prepare_requires_explicit_mode_for_base(tmp_path, capsys):
    assert (
        main(
            [
                "batch",
                "--path-config",
                str(tmp_path / "missing.yaml"),
                "--dir-output",
                str(tmp_path / "out"),
                "--base-inputs",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert "requires --prepare" in capsys.readouterr().err


def test_successive_prepared_scopes_do_not_cache_transient_revision_positions(tmp_path):
    from types import SimpleNamespace

    from joseph_dal.preflight import PreflightResult
    from joseph_dal.streaming import ScopedRevision

    from joseph_mini.batch import _AdmissionCache, _daily_admitted, _prepare_admit

    cache = _AdmissionCache()
    cache.prepared = {}
    config = SimpleNamespace()
    for capability in ("contract-bars-5m", "contract-catalog", "execution-costs"):
        first = CoverageCell(capability, date(2025, 1, 2), None)
        second = CoverageCell(capability, date(2025, 1, 3), None)
        rows = [
            {"capability_id": capability, "day": c.day.isoformat(), "symbol": c.symbol}
            for c in (first, second)
        ]
        cache.prepared[capability] = {
            "status": "success",
            "capability_id": capability,
            "source": "fixture",
            "schema_version": "1",
            "demand": rows,
            "revisions": [],
        }
        for order in ((first, second), (second, first)):
            revisions = tuple(
                ScopedRevision(SimpleNamespace(name=str(c.day)), frozenset({c}), None)
                for c in order
            )
            full = PreflightResult(
                revisions,
                [],
                {"revisions": [{"scope": [rows[(first, second).index(c)]]} for c in order]},
            )
            cache.prepared_results[capability] = ("fixture", full)
            _, transient = _prepare_admit(
                config,
                capability,
                frozenset({second}),
                {},
                cache,
                work_dir=tmp_path,
                cache_dir=None,
            )
            scoped = _daily_admitted(cache, transient, {second})
            assert len(scoped.revisions) == 1
            assert scoped.revisions[0].revision.name == str(second.day)
            assert scoped.revisions[0].scope == frozenset({second})
            assert not cache.scopes


def test_cached_result_identity_survives_hash_collisions(monkeypatch):
    from joseph_dal.preflight import PreflightResult
    from joseph_dal.streaming import ScopedRevision

    from joseph_mini import batch

    monkeypatch.setattr(batch._ResultKey, "__hash__", lambda self: 1)
    day1 = CoverageCell("contract-catalog", date(2025, 1, 2), "IF")
    day2 = CoverageCell("contract-catalog", date(2025, 1, 3), "IF")
    first = PreflightResult((ScopedRevision("first", frozenset({day1}), None),), [], {})
    second = PreflightResult((ScopedRevision("second", frozenset({day2}), None),), [], {})
    cache = batch._AdmissionCache()
    assert batch._daily_admitted(cache, first, {day1}).revisions[0].revision == "first"
    assert batch._daily_admitted(cache, second, {day2}).revisions[0].revision == "second"
    assert len(cache.scopes) == 2

    def result(pin):
        return PreflightResult(
            (),
            [],
            {
                "revisions": [
                    {
                        "record": {"source": "s", "revision_id": pin, "content_digest": pin},
                        "scope": [
                            {
                                "capability_id": "contract-catalog",
                                "day": "2025-01-02",
                                "symbol": "IF",
                            }
                        ],
                    }
                ]
            },
        )

    first_pin, second_pin = result("first"), result("second")
    manifests = {"contract-catalog": {}}
    one = batch._cached_provenance(
        cache, "contract-catalog", "fixture", first_pin, manifests, {day1}
    )
    two = batch._cached_provenance(
        cache, "contract-catalog", "fixture", second_pin, manifests, {day1}
    )
    assert one["revisions"][0]["revision_id"] == "first"
    assert two["revisions"][0]["revision_id"] == "second"


def test_prepare_resolves_priority_and_pins_provider_for_expansion(tmp_path, monkeypatch):
    from test_batch_weights import env_builder, rows

    config_path = env_builder(tmp_path, monkeypatch)(rows())
    import batch_fixture

    class GapProvider(batch_fixture.FixtureProvider):
        provider_id = "gap"

        def acquire(self, cells, *, target_dir):
            gap_calls.extend(cells)
            if gap_now_covers[0]:
                return fixture_acquire(self, cells, target_dir=target_dir)
            return ()

    gap_calls = []
    gap_now_covers = [False]
    fixture_acquire = batch_fixture.FixtureProvider.acquire
    monkeypatch.setitem(batch_fixture.DAL_PROVIDERS, "gap", GapProvider)
    config = yaml.safe_load(config_path.read_text())
    for cap in config["dal"]["sources"]:
        config["dal"]["sources"][cap] = ["gap", "fixture"]
    config_path.write_text(yaml.safe_dump(config))

    def command(out, end, *options):
        return main(
            [
                "batch",
                "--path-config",
                str(config_path),
                "--dir-output",
                str(out),
                "--start",
                "2025-01-02",
                "--end",
                end,
                *options,
            ]
        )

    first = tmp_path / "first"
    assert command(first, "2025-01-02", "--prepare") == 0
    assert gap_calls
    index = json.loads((first / "inputs" / "_index.json").read_text())
    assert all(entry["provider"] == "fixture" for entry in index["manifests"].values())
    gap_calls.clear()
    import shutil

    wrong_provider = tmp_path / "wrong-provider"
    shutil.copytree(first / "inputs", wrong_provider)
    wrong_index = json.loads((wrong_provider / "_index.json").read_text())
    wrong_index["manifests"]["contract-day"]["provider"] = "not-configured"
    (wrong_provider / "_index.json").write_text(json.dumps(wrong_index))
    assert (
        command(
            tmp_path / "reject-wrong-provider",
            "2025-01-03",
            "--prepare",
            "--base-inputs",
            str(wrong_provider),
        )
        == 1
    )
    assert not gap_calls

    legacy = tmp_path / "legacy-inputs"
    shutil.copytree(first / "inputs", legacy)
    (legacy / "_routing.json").unlink()
    (legacy / "_index.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "manifests": {cap: item["sha256"] for cap, item in index["manifests"].items()},
            }
        )
    )
    assert (
        command(
            tmp_path / "ambiguous-legacy", "2025-01-02", "--prepare", "--base-inputs", str(legacy)
        )
        == 1
    )
    assert not gap_calls
    for cap in config["dal"]["sources"]:
        config["dal"]["sources"][cap] = ["fixture"]
    config_path.write_text(yaml.safe_dump(config))
    assert (
        command(
            tmp_path / "single-provider-legacy",
            "2025-01-02",
            "--prepare",
            "--base-inputs",
            str(legacy),
        )
        == 0
    )
    for cap in config["dal"]["sources"]:
        config["dal"]["sources"][cap] = ["gap", "fixture"]
    config_path.write_text(yaml.safe_dump(config))
    second = tmp_path / "second"
    assert command(second, "2025-01-03", "--prepare", "--base-inputs", str(first / "inputs")) == 0
    assert not gap_calls
    gap_now_covers[0] = True
    monkeypatch.setattr(batch_fixture.FixtureProvider, "acquire", lambda *args, **kwargs: ())
    config["dal"]["cache_dir"] = str(tmp_path / "isolated-cache")
    config_path.write_text(yaml.safe_dump(config))
    assert (
        command(
            tmp_path / "no-cross-provider",
            "2025-01-03",
            "--prepare",
            "--base-inputs",
            str(first / "inputs"),
        )
        == 1
    )
    assert not gap_calls
    routing = json.loads((second / "inputs" / "_routing.json").read_text())
    assert all(priority == ["fixture"] for priority in routing["sources"].values())
    config["dal"] = routing
    replay_config = tmp_path / "replay.yaml"
    replay_config.write_text(yaml.safe_dump(config))
    assert (
        main(
            [
                "batch",
                "--path-config",
                str(replay_config),
                "--dir-output",
                str(tmp_path / "replay"),
                "--start",
                "2025-01-02",
                "--end",
                "2025-01-03",
            ]
        )
        == 0
    )
    assert not gap_calls
    prepared, replayed = read_results(second), read_results(tmp_path / "replay")
    for name, table in prepared.instances["strategy-1"].tables.items():
        assert table.equals(replayed.instances["strategy-1"].tables[name])
