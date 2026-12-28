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
        ConfigError, match="universe list requires spot-bar, trading-calendar and execution-costs"
    ):
        load_config(path, start="2025-01-02", end="2025-01-03")


def test_gateway_parameter_plugin_error_is_redacted(monkeypatch):
    from joseph_mini.batch_config import GatewayConfig

    def fail(*args, **kwargs):
        raise RuntimeError("private plugin data")

    monkeypatch.setattr("joseph_trading_gw.validate_gateway_params", fail)
    with pytest.raises(ConfigError, match="invalid trading_gateway.params") as exc:
        GatewayConfig().validate_pricing()
    assert "private plugin data" not in str(exc.value)


def test_gateway_execution_plugin_error_is_redacted(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini.batch_providers import BatchError
    from joseph_mini.batch_replay import create_replay_engine

    def fail(*args, **kwargs):
        raise RuntimeError("private plugin data")

    monkeypatch.setattr("joseph_trading_gw.validate_gateway_execution", fail)
    config = SimpleNamespace(gateway="example", trading_gateway=SimpleNamespace(params={}))
    with pytest.raises(BatchError, match="invalid trading gateway execution") as exc:
        create_replay_engine(
            initial_capital=1,
            cost_inputs=None,
            config=config,
            account=None,
            session_admission=False,
        )
    assert "private plugin data" not in str(exc.value)


def test_session_uses_validated_execution_parameters(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini.batch_replay import create_replay_engine

    seen = {}

    def validate(name, params, *, bar_class):
        seen["input"] = (name, params.copy(), bar_class)
        return {**params, "bar_class": "daily"}

    def open_session(name, **kwargs):
        seen["session"] = (name, kwargs)
        return object()

    monkeypatch.setattr("joseph_trading_gw.validate_gateway_execution", validate)
    monkeypatch.setattr("joseph_trading_gw.open_session", open_session)
    monkeypatch.setattr("joseph_mini.batch_replay.TradingDayEngine", lambda **kwargs: kwargs)
    params = {"fill_timing": "next_close"}
    config = SimpleNamespace(
        gateway="example", trading_gateway=SimpleNamespace(params=params), order_owner=None
    )
    account = SimpleNamespace(fractional_diagnostic=False, leverage_limit=1)
    create_replay_engine(
        initial_capital=1,
        cost_inputs=None,
        config=config,
        account=account,
        session_admission=False,
        execution_bar_class="daily",
    )
    assert seen["input"] == ("example", {"fill_timing": "next_close"}, "daily")
    assert seen["session"][1]["bar_class"] == "daily"
    assert params == {"fill_timing": "next_close"}


def test_unknown_execution_rejects_next_close_before_opening_session(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini.batch_providers import BatchError
    from joseph_mini.batch_replay import create_replay_engine

    monkeypatch.setattr(
        "joseph_trading_gw.open_session", lambda *args, **kwargs: pytest.fail("session opened")
    )
    config = SimpleNamespace(
        gateway="NaiveBarGateway",
        trading_gateway=SimpleNamespace(params={"fill_timing": "next_close"}),
    )
    with pytest.raises(BatchError, match="invalid trading gateway execution"):
        create_replay_engine(
            initial_capital=1,
            cost_inputs=None,
            config=config,
            account=None,
            session_admission=False,
            execution_bar_class=None,
        )


def test_gateway_without_execution_hook_preserves_parameters(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini.batch_replay import create_replay_engine

    class Gateway:
        @staticmethod
        def validate_params(params):
            return params.copy()

    monkeypatch.setattr("joseph_trading_gw.host.discover_gateways", lambda: {"example": Gateway})
    sessions = []
    monkeypatch.setattr(
        "joseph_trading_gw.open_session", lambda name, **kwargs: sessions.append(kwargs)
    )
    monkeypatch.setattr("joseph_mini.batch_replay.TradingDayEngine", lambda **kwargs: kwargs)
    params = {"custom_option": 7}
    config = SimpleNamespace(
        gateway="example", trading_gateway=SimpleNamespace(params=params), order_owner=None
    )
    account = SimpleNamespace(fractional_diagnostic=False, leverage_limit=1)
    create_replay_engine(
        initial_capital=1,
        cost_inputs=None,
        config=config,
        account=account,
        session_admission=False,
        execution_bar_class="minute",
    )
    assert sessions[0]["custom_option"] == 7
    assert "bar_class" not in sessions[0]
    assert params == {"custom_option": 7}


def test_missing_gateway_execution_api_fails_explicitly(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini.batch_providers import BatchError
    from joseph_mini.batch_replay import gateway_execution_params

    monkeypatch.delattr("joseph_trading_gw.validate_gateway_execution")
    config = SimpleNamespace(gateway="example", trading_gateway=SimpleNamespace(params={}))
    with pytest.raises(BatchError, match="trading gateway execution validation unavailable"):
        gateway_execution_params(config, None)
