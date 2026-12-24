"""Prepare-only pre-admits a 252-session warm-up window for a zero-source warm run."""

import json
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import yaml
from canonical_fixture import (
    BASIC_CAPABILITIES,
    CALLS_ENV,
    DAY1,
    PRODUCT,
    SOURCE,
    WarmupWeightStrategy,
    install_env,
    is_session,
    make_data,
    read_calls,
)

from joseph_mini.batch import run_batch, runtime_context
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

ROOT = Path(__file__).resolve().parents[1]


def test_prepare_only_warms_252_session_history_for_zero_source_warm_run(
    tmp_path, monkeypatch, capsys
):
    start = DAY1
    end = date(2025, 1, 6)
    assert WarmupWeightStrategy.warmup_sessions == 252
    data = make_data(start - timedelta(days=800), end + timedelta(days=10))
    install_env(tmp_path, monkeypatch, data)

    work = tmp_path / "warm-work"
    work.mkdir()
    config = {
        "plugins": ["canonical_fixture"],
        "start": start.isoformat(),
        "end": end.isoformat(),
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "WarmupWeightStrategy",
                "params": {
                    "weight": 0.6,
                    "products": [PRODUCT],
                    "primary_instrument": "CFFEX.IF2502",
                },
            }
        ],
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
        "dal": {
            "cache_dir": "cache",
            "sources": {name: [SOURCE] for name in BASIC_CAPABILITIES},
        },
    }
    config_path = work / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    prepare_calls = tmp_path / "prepare.calls"
    monkeypatch.setenv(CALLS_ENV, str(prepare_calls))
    code = main(["batch", "--path-config", str(config_path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    report = json.loads(captured.out)
    assert report["status"] == "prepared"
    assert report["window"] == {"start": start.isoformat(), "end": end.isoformat()}
    assert report["deferred"] == []
    stages = {stage["name"]: stage["status"] for stage in report["stages"]}
    for name in (
        "calendar-planning",
        "decision-clock",
        "demand-admission",
        "execution-cost-admission",
    ):
        assert stages[name] == "completed"
    assert not (work / "out").exists()
    assert not list(work.glob("*/manifest.json"))

    sessions = [
        start + timedelta(days=n)
        for n in range((end - start).days + 1)
        if is_session(start + timedelta(days=n))
    ]
    first_calendar = start - timedelta(days=max(21, 3 * 252))
    expected_calendar_cells = (end - first_calendar).days + 1
    capabilities = report["capabilities"]
    assert capabilities["future-bar"]["cells"] == len(sessions) + 252
    assert capabilities["example-bars"]["cells"] == len(sessions) + 252
    assert capabilities["future-bar-minute"]["cells"] == len(sessions)
    assert capabilities["trading-calendar"]["cells"] == expected_calendar_cells
    assert capabilities["trading-calendar"]["cells"] > len(sessions) + 252

    prepare_entries = read_calls(prepare_calls)
    assert prepare_entries
    warm_bar_days = {
        day
        for entry in prepare_entries
        if entry["capability"] == "future-bar"
        for day in entry["days"]
        if day < start.isoformat()
    }
    assert len(warm_bar_days) >= 252

    warm_out = tmp_path / "warm-out"
    warm_calls = tmp_path / "warm.calls"
    env = os.environ.copy()
    env[CALLS_ENV] = str(warm_calls)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "tests"), env.get("PYTHONPATH", "")]
    )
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
        timeout=180,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    assert not warm_calls.exists(), (
        warm_calls.read_text(encoding="utf-8") if warm_calls.exists() else ""
    )
    warm = read_results(warm_out)

    cold_dir = tmp_path / "cold-work"
    cold_dir.mkdir()
    cold_config_path = cold_dir / "config.yaml"
    cold_config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    cold_calls = tmp_path / "cold.calls"
    monkeypatch.setenv(CALLS_ENV, str(cold_calls))
    cold_config = load_config(cold_config_path)
    cold_out = tmp_path / "cold-out"
    run_batch(
        cold_config,
        base_dir=cold_dir,
        output=cold_out,
        date_source="config",
        runtime=runtime_context(cold_config),
    )
    assert read_calls(cold_calls)
    assert (cold_dir / "cache").is_dir()
    cold = read_results(cold_out)
    assert cold.instances["strategy-1"].tables["fills"].num_rows > 0
    assert cold == warm
