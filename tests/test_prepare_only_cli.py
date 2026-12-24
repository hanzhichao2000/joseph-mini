"""CLI usage, report and exit rules for joseph batch --prepare-only."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, rows
from test_daily_securities import batch as _daily_batch_fixture
from test_fixed_composite import configure_fixed_only

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results


def _config(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    path = build(rows(), universe=None)
    raw = yaml.safe_load(path.read_text())
    raw["start"] = "2025-01-02"
    raw["end"] = "2025-01-03"
    raw["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _assert_single_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    value, end = decoder.raw_decode(text.lstrip())
    assert text.lstrip()[end:].strip() == ""
    assert isinstance(value, dict)
    return value


def test_prepare_only_rejects_dir_output_before_data_access(tmp_path, monkeypatch, capsys):
    path = _config(tmp_path, monkeypatch)
    monkeypatch.setattr("joseph_mini.batch._load_plugins", pytest.fail)
    monkeypatch.setattr("joseph_mini.batch_cli.run_batch", pytest.fail)
    out_dir = tmp_path / "forbidden-out"
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "batch",
                "--path-config",
                str(path),
                "--prepare-only",
                "--dir-output",
                str(out_dir),
            ]
        )
    assert caught.value.code != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--dir-output" in captured.err and "--prepare-only" in captured.err
    assert not out_dir.exists()

    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from joseph_mini.batch_cli import main; raise SystemExit(main(sys.argv[1:]))",
            "batch",
            "--path-config",
            str(path),
            "--prepare-only",
            "--dir-output",
            str(out_dir),
        ],
        check=False,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "--dir-output" in completed.stderr
    assert not out_dir.exists()


def test_without_prepare_only_dir_output_remains_required(tmp_path, monkeypatch, capsys):
    path = _config(tmp_path, monkeypatch)
    monkeypatch.setattr("joseph_mini.batch_cli.run_batch", pytest.fail)
    with pytest.raises(SystemExit) as caught:
        main(["batch", "--path-config", str(path)])
    assert caught.value.code != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--dir-output" in captured.err

    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from joseph_mini.batch_cli import main; raise SystemExit(main(sys.argv[1:]))",
            "batch",
            "--path-config",
            str(path),
        ],
        check=False,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode != 0
    assert "--dir-output" in completed.stderr

    from joseph_mini.batch_config import read_config, validate_batch_config

    loaded = validate_batch_config(read_config(path))
    with pytest.raises(BatchError, match="output directory is required"):
        run_batch(loaded, base_dir=tmp_path)


@pytest.mark.parametrize(
    ("report", "expected_code"),
    [
        ({"status": "prepared", "stages": [{"name": "demands", "status": "completed"}]}, 0),
        (
            {
                "status": "prepared",
                "stages": [{"name": "demands", "status": "completed"}],
                "deferred": [
                    {"capability": "contract-observation", "cells": 3, "reason": "replay"}
                ],
            },
            0,
        ),
        ({"status": "partial", "stages": [{"name": "demands", "status": "partial"}]}, 1),
        (
            {
                "status": "failed",
                "stages": [
                    {"name": "demands", "status": "failed"},
                    {"name": "observations", "status": "unresolved"},
                ],
            },
            1,
        ),
    ],
)
def test_cli_exit_codes_follow_report_stages(tmp_path, monkeypatch, capsys, report, expected_code):
    path = _config(tmp_path, monkeypatch)
    monkeypatch.setattr("joseph_mini.batch_cli.run_batch", lambda *a, **kw: report)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code == expected_code
    assert _assert_single_json(captured.out) == report


def test_prepare_only_real_stage_gap_returns_report_and_nonzero_exit(tmp_path, monkeypatch, capsys):
    path = _config(tmp_path, monkeypatch)
    data_file = Path(os.environ["JOSEPH_BATCH_FIXTURE_DATA"])
    rows_data = json.loads(data_file.read_text())
    rows_data["example-bars"] = []
    data_file.write_text(json.dumps(rows_data))

    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)
    assert code != 0
    assert report["status"] in {"partial", "failed"}
    assert any(stage["status"] in {"failed", "unresolved", "partial"} for stage in report["stages"])
    assert not (tmp_path / "out").exists()


def test_prepare_only_calendar_failure_reports_json_and_exits_nonzero(
    tmp_path, monkeypatch, capsys
):
    from weight_stub import WeightStub

    monkeypatch.setattr(WeightStub, "warmup_sessions", 500)
    path = _config(tmp_path, monkeypatch)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)
    assert code != 0
    assert report["status"] in {"failed", "partial"}
    assert report["stages"][0]["status"] == "failed"

    with pytest.raises(BatchError):
        run_batch(load_config(path), base_dir=tmp_path / "normal-work", output=tmp_path / "out")


def test_prepare_report_read_policy_none_when_policies_mixed():
    from datetime import date
    from types import SimpleNamespace

    from joseph_dal.preflight import PreflightResult

    from joseph_mini import batch as batch_module

    admitted_results = [
        ("a", "p1", PreflightResult((), [], {"revisions": [], "read_policy": "local_first"})),
        ("b", "p2", PreflightResult((), [], {"revisions": [], "read_policy": "strict_local"})),
    ]
    report = batch_module._build_prepare_report(
        config=SimpleNamespace(dal=SimpleNamespace(sources={})),
        start=date(2025, 1, 2),
        end=date(2025, 1, 3),
        admission_cache=SimpleNamespace(admitted_results=admitted_results, pinned={}, windows={}),
        instances=[],
        stage_order=["demand-admission"],
        stage_statuses={"demand-admission": "completed"},
        current_stage=None,
    )
    assert report["read_policy"] is None
    empty_report = batch_module._build_prepare_report(
        config=SimpleNamespace(dal=SimpleNamespace(sources={})),
        start=date(2025, 1, 2),
        end=date(2025, 1, 3),
        admission_cache=SimpleNamespace(admitted_results=[], pinned={}, windows={}),
        instances=[],
        stage_order=["demand-admission"],
        stage_statuses={},
        current_stage="demand-admission",
        error=BatchError("stop"),
    )
    assert empty_report["read_policy"] is None


def _selector_obs_config(tmp_path, monkeypatch, *, with_source: bool) -> Path:
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    path = _selector_config(build, _selector_data_with_null_on(None))
    raw = yaml.safe_load(path.read_text())
    raw["start"], raw["end"] = "2025-01-02", "2025-01-03"
    if not with_source:
        del raw["dal"]["sources"]["contract-observation"]
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_selector_without_observation_source_is_unresolved_and_nonzero(
    tmp_path, monkeypatch, capsys
):
    path = _selector_obs_config(tmp_path, monkeypatch, with_source=False)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)
    assert code != 0
    assert report["status"] != "prepared"
    assert report["deferred"] == []
    assert any(
        "observation" in stage["name"] and stage["status"] == "unresolved"
        for stage in report["stages"]
    )

    with pytest.raises(BatchError, match="configure a source for contract-observation"):
        run_batch(load_config(path), base_dir=tmp_path, output=tmp_path / "normal-out")


def test_selector_with_observation_source_resolves_and_exits_zero(tmp_path, monkeypatch, capsys):
    path = _selector_obs_config(tmp_path, monkeypatch, with_source=True)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)
    assert code == 0, captured.err
    assert report["status"] == "prepared"
    assert report["deferred"] == []
    stages = {stage["name"]: stage["status"] for stage in report["stages"]}
    assert stages["observation-admission"] == "completed"
    assert report["capabilities"]["contract-observation"]["status"] == "completed"


def test_fixed_contract_without_observation_source_still_prepared(tmp_path, monkeypatch, capsys):
    path = _config(tmp_path, monkeypatch)
    raw = yaml.safe_load(path.read_text())
    raw["dal"]["sources"].pop("contract-observation", None)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)
    assert code == 0, captured.err
    assert report["status"] == "prepared"
    assert report["deferred"] == []


@pytest.fixture
def security_batch(tmp_path, monkeypatch):
    return _daily_batch_fixture.__wrapped__(tmp_path, monkeypatch)


def test_no_cost_demand_reports_cost_stage_skipped(tmp_path, security_batch, capsys):
    gateway = {
        "klass": "NaiveBarGateway",
        "params": {"participation": 1.0, "commission_bp": 5},
    }
    assert security_batch(without_cost_source=True, trading_gateway=gateway) == 0
    capsys.readouterr()
    config_path = tmp_path / "config.yaml"
    code = main(["batch", "--path-config", str(config_path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)
    assert code == 0, captured.err
    assert report["status"] == "prepared"
    stages = {stage["name"]: stage["status"] for stage in report["stages"]}
    assert stages["execution-cost-admission"] == "skipped"


@pytest.mark.parametrize("with_observation_source", [False, True])
def test_pure_fixed_composite_has_no_observation_stage_or_deferred(
    tmp_path, monkeypatch, capsys, with_observation_source
):
    path = configure_fixed_only(tmp_path, monkeypatch)
    raw = yaml.safe_load(path.read_text())
    raw["start"], raw["end"] = "2025-01-02", "2025-01-03"
    if not with_observation_source:
        del raw["dal"]["sources"]["contract-observation"]
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    prepare_calls = tmp_path / "prepare-fixed-composite.calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(prepare_calls))
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)
    assert code == 0, captured.err
    assert report["status"] == "prepared"
    assert report["deferred"] == []
    assert all("observation" not in stage["name"] for stage in report["stages"])

    normal_calls = tmp_path / "normal-fixed-composite.calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(normal_calls))
    normal_out = tmp_path / f"normal-fixed-composite-{with_observation_source}"
    normal_code = main(["batch", "--path-config", str(path), "--dir-output", str(normal_out)])
    normal_capture = capsys.readouterr()
    assert normal_code == 0, normal_capture.err
    assert not normal_calls.exists()
    result = read_results(normal_out)
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert {row["symbol"] for row in fills} == {"CFFEX.IF2502", "CFFEX.IF2503"}


def test_uncached_providers_refused_with_batch_error(tmp_path, monkeypatch, capsys):
    path = _config(tmp_path, monkeypatch)
    raw = yaml.safe_load(path.read_text())
    raw["dal"].pop("cache_dir", None)
    raw["dal"]["providers"] = {"fixture": {"cache": False}}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(BatchError):
        run_batch(load_config(path), base_dir=tmp_path, prepare_only=True)

    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code != 0
    assert captured.out == ""
    assert captured.err.strip()

    from joseph_mini import batch as batch_module

    real_sources = batch_module.batch_sources

    def memory_sources(config, modules, offline):
        providers, _ = real_sources(config, modules, offline)
        return providers, True

    monkeypatch.setattr(batch_module, "batch_sources", memory_sources)
    cached_path = _config(tmp_path, monkeypatch)
    with pytest.raises(BatchError, match="uncached"):
        run_batch(load_config(cached_path), base_dir=tmp_path, prepare_only=True)
