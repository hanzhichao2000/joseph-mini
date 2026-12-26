"""Prepare-only warms a fixed-contract cache for a separate normal process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from test_batch_weights import env_builder, rows

from joseph_mini.batch import run_batch, runtime_context
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

ROOT = Path(__file__).resolve().parents[1]


def _fixed_config(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    path = build(rows(), universe=None)
    raw = yaml.safe_load(path.read_text())
    raw["start"] = "2025-01-02"
    raw["end"] = "2025-01-03"
    raw["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    raw["dal"]["cache_dir"] = "cache"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert "universe" not in raw
    return path


def test_prepare_only_cost_failure_marks_earlier_demand_stages_completed(
    tmp_path, monkeypatch, capsys
):
    config_path = _fixed_config(tmp_path, monkeypatch)
    data_path = Path(os.environ["JOSEPH_BATCH_FIXTURE_DATA"])
    data = json.loads(data_path.read_text(encoding="utf-8"))
    data["execution-terms"] = []
    data_path.write_text(json.dumps(data), encoding="utf-8")

    code = main(["batch", "--path-config", str(config_path), "--prepare-only"])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert code == 1
    assert report["status"] != "prepared"
    stages = {stage["name"]: stage["status"] for stage in report["stages"]}
    assert stages["decision-clock"] == "completed"
    assert stages["demand-admission"] == "completed"
    assert stages["execution-cost-admission"] == "failed"
    assert not (tmp_path / "out").exists()


def test_prepare_only_then_separate_warm_process_matches_cold(tmp_path, monkeypatch, capsys):
    config_path = _fixed_config(tmp_path, monkeypatch)
    work = tmp_path / "prepare-work"
    work.mkdir()

    prepare_calls = tmp_path / "prepare.calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(prepare_calls))
    code = main(["batch", "--path-config", str(config_path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    report = json.loads(captured.out)
    assert captured.out.strip().startswith("{") and captured.out.strip().endswith("}")
    assert report["status"] == "prepared"
    assert report["window"] == {"start": "2025-01-02", "end": "2025-01-03"}
    assert report["deferred"] == []
    assert report["stages"] and all(stage["status"] == "completed" for stage in report["stages"])
    for capability in (
        "trading-calendar",
        "example-bars",
        "future-bar",
        "future-bar-minute",
        "execution-terms",
    ):
        entry = report["capabilities"][capability]
        assert set(entry) == {"cells", "revisions", "status", "source_counters"}
        assert entry["cells"] > 0 and entry["status"] == "completed"
        assert entry["revisions"]
    assert report["read_policy"] == "local_first"
    if "cache" in report:
        assert "effective" in report["cache"]
    assert not (tmp_path / "out").exists()
    assert not list(work.glob("*/manifest.json"))

    prepare_events = prepare_calls.read_text().splitlines()
    assert "source" in prepare_events and "construct" in prepare_events

    warm_out = tmp_path / "warm-out"
    warm_calls = tmp_path / "warm.calls"
    env = os.environ.copy()
    env["JOSEPH_BATCH_FIXTURE_CALLS"] = str(warm_calls)
    extra = [str(ROOT / "src"), str(ROOT / "examples" / "batch-fixture"), str(ROOT / "tests")]
    env["PYTHONPATH"] = os.pathsep.join([*extra, env.get("PYTHONPATH", "")])
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from joseph_mini.batch_cli import main; raise SystemExit(main(sys.argv[1:]))",
            "batch",
            "--path-config",
            str(config_path),
            "--dir-output",
            str(warm_out),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    assert not warm_calls.exists(), warm_calls.read_text() if warm_calls.exists() else ""
    warm = read_results(warm_out)

    cold_calls = tmp_path / "cold.calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(cold_calls))
    cold_work = tmp_path / "cold-work"
    cold_work.mkdir()
    cold_out = tmp_path / "cold-out"
    cold_config = load_config(config_path)
    run_batch(
        cold_config,
        base_dir=cold_work,
        output=cold_out,
        date_source="config",
        runtime=runtime_context(cold_config),
    )
    assert "source" in cold_calls.read_text().splitlines()
    cold = read_results(cold_out)
    assert cold == warm
