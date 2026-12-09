import json
from datetime import date
from pathlib import Path

import yaml
from joseph_dal import CoverageCell
from joseph_dal.batch import discover_batch_providers, select_preflight

from joseph_mini import batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_results import read_results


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

    def command(output, start, end, *options):
        return main([*base, "--dir-output", str(output), "--start", start, "--end", end, *options])

    old = tmp_path / "old"
    assert command(old, "2025-01-02", "2025-01-02", "--prepare") == 0
    assert "acquisition is allowed" in capsys.readouterr().err
    old_paths = sorted(p for p in (old / "inputs").glob("*.json") if p.name != "_index.json")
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
        if p.name != "_index.json"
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
            p.stem: str(p) for p in (original / "inputs").glob("*.json") if p.name != "_index.json"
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
            if p.name != "_index.json"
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
