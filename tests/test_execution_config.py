import json
from pathlib import Path

import pytest
import yaml
from test_batch_futures_v2 import configure
from test_batch_weights import run

from joseph_mini.batch_config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]


def config_path(tmp_path, execution=None):
    config = yaml.safe_load((ROOT / "examples/batch-fixture/config.yaml").read_text())
    if execution is not None:
        config["execution"] = execution
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_default_execution(tmp_path):
    assert (
        load_config(config_path(tmp_path), start="2025-01-02", end="2025-01-03").execution
        == "immediate"
    )


def test_explicit_execution(tmp_path):
    assert (
        load_config(
            config_path(tmp_path, "immediate"), start="2025-01-02", end="2025-01-03"
        ).execution
        == "immediate"
    )


def test_unknown_execution_fails_before_data_access(tmp_path, monkeypatch):
    monkeypatch.setattr("joseph_mini.batch.run_batch", lambda *a, **k: pytest.fail("data accessed"))
    with pytest.raises(ConfigError, match="unknown execution algorithm") as exc:
        load_config(
            config_path(tmp_path, "/private/password"), start="2025-01-02", end="2025-01-03"
        )
    assert "/private/password" not in str(exc.value)


def test_run_record_contains_execution(tmp_path, monkeypatch):
    run(tmp_path, configure(tmp_path, monkeypatch)[0])
    record = json.loads((tmp_path / "out" / "run.json").read_text())
    assert record["configuration"]["execution"] == "immediate"
