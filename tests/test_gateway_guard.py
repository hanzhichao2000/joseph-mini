import ast
from pathlib import Path

import pytest
import yaml

from joseph_mini.batch_config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_no_gateway_plugin_imports():
    for path in (ROOT / "src" / "joseph_mini").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in {"joseph_trading_gw_bar", "joseph_trading_gw_bar.BarGateway"}:
                    continue  # Verified registry identities, never import instructions.
                names = [node.value]
            else:
                continue
            assert not any(name.startswith("joseph_trading_gw_") for name in names), path


def test_default_gateway_when_unset(tmp_path):
    config = yaml.safe_load((ROOT / "examples/batch-fixture/config.yaml").read_text())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    assert load_config(path, start="2025-01-02", end="2025-01-03").gateway == "NaiveBarGateway"


def test_unknown_gateway_fails_before_data_access(tmp_path, monkeypatch):
    config = yaml.safe_load((ROOT / "examples/batch-fixture/config.yaml").read_text())
    config["trading_gateway"] = {"klass": "/private/password"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        "joseph_mini.batch.run_batch", lambda *args, **kwargs: pytest.fail("data accessed")
    )
    with pytest.raises(ConfigError, match="unknown gateway") as exc:
        load_config(path, start="2025-01-02", end="2025-01-03")
    assert "/private/password" not in str(exc.value)


def test_explicit_universe_requires_daily_sources(tmp_path):
    config = yaml.safe_load((ROOT / "examples/batch-fixture/config.yaml").read_text())
    config["universe"] = [{"symbol": "CFFEX.IF2502", "name": "Example"}]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(
        ConfigError, match="universe list requires daily_bars, trading_calendar and execution-costs"
    ):
        load_config(path, start="2025-01-02", end="2025-01-03")
