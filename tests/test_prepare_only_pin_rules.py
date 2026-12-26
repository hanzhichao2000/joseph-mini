"""Pin and expected-record rules behave identically with and without prepare-only."""

import json
import re
from pathlib import Path

import pytest
import yaml
from test_batch_futures_v2 import configure

from joseph_mini.batch import run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import ConfigError, load_config
from joseph_mini.batch_results import read_results

DAY = "2025-01-02"


@pytest.fixture
def pinned_config(tmp_path, monkeypatch):
    path, _ = configure(tmp_path, monkeypatch)
    raw = yaml.safe_load(path.read_text())
    raw["start"] = raw["end"] = DAY
    raw["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    run_batch(
        load_config(path, start=DAY, end=DAY),
        base_dir=tmp_path / "seed-work",
        output=tmp_path / "seed-out",
    )

    cache = tmp_path / "seed-work" / "cache"
    pins: dict[str, list[str]] = {}
    for receipt in sorted(cache.rglob("receipt.json")):
        capability = json.loads(receipt.read_text(encoding="utf-8"))["capability_id"]
        pins.setdefault(capability, []).append(str(receipt.parent))
    assert pins and all(len(paths) == 1 for paths in pins.values())

    expected_dir = tmp_path / "expected-records"
    expected_dir.mkdir()
    expected: dict[str, str] = {}
    for capability, paths in pins.items():
        target = expected_dir / f"{capability}.json"
        target.write_text((Path(paths[0]) / "receipt.json").read_text(encoding="utf-8"))
        expected[capability] = str(target)

    pinned_raw = dict(raw)
    pinned_raw["dal"] = {
        "sources": raw["dal"]["sources"],
        "revisions": pins,
        "expected_records": expected,
    }
    pinned_path = tmp_path / "pinned.yaml"
    pinned_path.write_text(yaml.safe_dump(pinned_raw), encoding="utf-8")
    return pinned_path, pins, expected


def _calls_lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def test_valid_pins_and_expected_records_pass_both_modes(
    tmp_path, monkeypatch, capsys, pinned_config
):
    path, _, _ = pinned_config

    normal_calls = tmp_path / "normal-pins.calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(normal_calls))
    normal_out = tmp_path / "normal-out"
    assert main(["batch", "--path-config", str(path), "--dir-output", str(normal_out)]) == 0
    normal_err = capsys.readouterr().err
    assert (normal_out / "manifest.json").exists()
    normal_result = read_results(normal_out)
    assert normal_result.instances["strategy-1"].tables["fills"].num_rows > 0
    assert "source" not in _calls_lines(normal_calls), normal_err

    prepare_calls = tmp_path / "prepare-pins.calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(prepare_calls))
    assert main(["batch", "--path-config", str(path), "--prepare-only"]) == 0
    prepare_capture = capsys.readouterr()
    report = json.loads(prepare_capture.out)
    assert report["status"] == "prepared"
    assert "source" not in _calls_lines(prepare_calls)
    assert not (tmp_path / "prepare-out").exists()

    loaded = load_config(path)
    direct = run_batch(loaded, base_dir=path.parent, prepare_only=True)
    assert isinstance(direct, dict) and direct["status"] == "prepared"


@pytest.mark.parametrize(
    ("kind", "expected_text"),
    [
        ("unpinned-expected", "expected record for capability"),
        ("multi-revision-expected", "requires exactly one pinned revision"),
        ("pins-with-cache-dir", "cannot combine with cache_dir"),
    ],
)
def test_invalid_pin_rules_fail_both_modes_identically_before_data_access(
    tmp_path, monkeypatch, capsys, pinned_config, kind, expected_text
):
    base_path, _, _ = pinned_config
    raw = yaml.safe_load(base_path.read_text())
    capability = "example-bars"
    if kind == "unpinned-expected":
        raw["dal"] = {
            "sources": {capability: ["fixture"]},
            "expected_records": {capability: str(tmp_path / "missing-expected.json")},
        }
    elif kind == "multi-revision-expected":
        raw["dal"] = {
            "sources": {capability: ["fixture"]},
            "revisions": {capability: ["rev-one", "rev-two"]},
            "expected_records": {capability: str(tmp_path / "missing-expected.json")},
        }
    else:
        raw["dal"] = {
            "sources": {capability: ["fixture"]},
            "revisions": {capability: ["rev-one"]},
            "cache_dir": "cache",
        }
    path = tmp_path / f"invalid-{kind}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises((ConfigError, ValueError), match=re.escape(expected_text)):
        load_config(path)

    monkeypatch.setattr("joseph_mini.batch_cli.run_batch", pytest.fail)
    monkeypatch.setattr("joseph_mini.batch._load_plugins", pytest.fail)
    capsys.readouterr()

    normal_out = tmp_path / f"{kind}-normal-out"
    normal_code = main(["batch", "--path-config", str(path), "--dir-output", str(normal_out)])
    normal_capture = capsys.readouterr()

    prepare_code = main(["batch", "--path-config", str(path), "--prepare-only"])
    prepare_capture = capsys.readouterr()

    assert normal_code != 0 and prepare_code == normal_code
    assert normal_capture.out == "" and prepare_capture.out == ""
    assert prepare_capture.err == normal_capture.err
    assert expected_text in prepare_capture.err
    assert not normal_out.exists()


def test_pinned_stage_failure_does_not_mark_clock_completed_or_invent_policy(
    tmp_path, monkeypatch, pinned_config
):
    path, _, _ = pinned_config

    def fail_pinned(*args, **kwargs):
        from joseph_mini.batch import BatchError

        raise BatchError("forced pinned admission failure")

    monkeypatch.setattr("joseph_mini.batch._prepare_pinned_admissions", fail_pinned)
    report = run_batch(load_config(path), base_dir=path.parent, prepare_only=True)
    stages = {entry["name"]: entry["status"] for entry in report["stages"]}
    assert report["status"] in {"partial", "failed"}
    assert stages["pinned-admission"] == "failed"
    assert stages["decision-clock"] in {"failed", "unresolved"}
    assert report["read_policy"] == "strict_local"


def test_pinned_prepare_report_summarizes_every_pinned_capability(pinned_config):
    path, pins, _ = pinned_config
    report = run_batch(load_config(path), base_dir=path.parent, prepare_only=True)
    assert set(pins) <= set(report["capabilities"])
    for capability, paths in pins.items():
        receipt = json.loads((Path(paths[0]) / "receipt.json").read_text(encoding="utf-8"))
        entry = report["capabilities"][capability]
        assert entry["status"] == "completed"
        assert entry["cells"] > 0
        assert receipt["revision_id"] in entry["revisions"]


@pytest.mark.parametrize("kind", ["manifest_with_revisions", "retired_snapshot_key"])
def test_removed_or_mixed_pin_fields_fail_both_modes_before_data_access(
    tmp_path, monkeypatch, capsys, kind
):
    base_path, _ = configure(tmp_path, monkeypatch)
    raw = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if kind == "manifest_with_revisions":
        raw["dal"]["manifest"] = {"path": "bundle.json", "sha256": "a" * 64}
        raw["dal"]["revisions"] = {"future-bar": ["rev-one"]}
    else:
        raw["dal"]["lake_snapshots"] = {
            "future-contract-catalog": {"root": "snap", "digest": "0" * 64}
        }
    path = tmp_path / f"{kind}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(path, start=DAY, end=DAY)

    monkeypatch.setattr("joseph_mini.batch_cli.run_batch", pytest.fail)
    monkeypatch.setattr("joseph_mini.batch._load_plugins", pytest.fail)
    capsys.readouterr()

    normal_out = tmp_path / f"{kind}-normal-out"
    normal_code = main(["batch", "--path-config", str(path), "--dir-output", str(normal_out)])
    normal_capture = capsys.readouterr()
    prepare_code = main(["batch", "--path-config", str(path), "--prepare-only"])
    prepare_capture = capsys.readouterr()

    assert normal_code != 0 and prepare_code != 0
    assert normal_capture.out == "" and prepare_capture.out == ""
    assert not normal_out.exists()
