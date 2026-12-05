import json
from types import ModuleType

import pytest
import yaml
from pydantic import ValidationError

from joseph_mini import batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import ConfigError, load_config


@pytest.fixture
def config():
    return {
        "plugins": ["example_plugin"],
        "start": "2025-01-02",
        "end": "2025-01-03",
        "portfolio": {
            "accounts": [
                {
                    "initial_capital": 200000,
                    "kind": "virtual",
                    "commission": {"rate": 0.0001, "fixed_per_lot": 0},
                }
            ],
            "allocation": "equal_notional",
        },
        "strategies": [{"klass": "Example", "params": {"quantity": 2}}],
        "dal": {"sources": {"bars": ["example"]}},
    }


def test_json_and_yaml_share_configuration(tmp_path, config):
    json_path = tmp_path / "config.json"
    yaml_path = tmp_path / "config.yaml"
    json_path.write_text(json.dumps(config))
    yaml_path.write_text(yaml.safe_dump(config))
    assert load_config(json_path) == load_config(yaml_path)


def test_cli_dates_override_invalid_configured_window(tmp_path, config, monkeypatch):
    config["start"] = "invalid"
    config.pop("end")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    received = []
    monkeypatch.setattr(
        "joseph_mini.batch_cli.run_batch",
        lambda config, **kw: received.append((config, kw)),
    )
    command = ["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]
    assert main([*command, "--start", "2025-02-01", "--end", "2025-02-02"]) == 0
    loaded, options = received[0]
    assert loaded.start.isoformat() == "2025-02-01"
    assert loaded.end.isoformat() == "2025-02-02"
    assert options["date_source"] == "cli"
    assert main([*command, "--start", "2025-02-01"]) == 1
    assert main([*command]) == 1
    path.write_text(json.dumps({**config, "start": "2025-01-02", "end": "2025-01-03"}))
    assert main(command) == 0
    assert received[-1][1]["date_source"] == "config"


def test_numeric_date_is_not_a_configured_day(tmp_path, config):
    config["start"] = 0
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        load_config(path)


def _no_data(*args, **kwargs):
    pytest.fail("invalid input accessed data")


@pytest.mark.parametrize("invalid", ["window", "missing", "collision", "klass", "params"])
def test_invalid_batch_fails_before_data_access(tmp_path, monkeypatch, capsys, config, invalid):
    class Strategy:
        def __init__(self, *, quantity):
            raise ValueError("private strategy details")

    def import_plugin(name):
        if invalid == "missing":
            raise ModuleNotFoundError("private package details")
        module = ModuleType(name)
        module.STRATEGIES = {"Example": Strategy}
        return module

    monkeypatch.setattr(batch, "import_module", import_plugin)
    monkeypatch.setattr(batch, "discover_batch_providers", lambda _: {"example": object()})
    monkeypatch.setattr(batch, "select_preflight", _no_data)
    if invalid == "window":
        config["end"] = "2025-01-01"
    elif invalid == "collision":
        config["plugins"].append("another_plugin")
    elif invalid == "klass":
        config["strategies"][0]["klass"] = "Unknown"
    elif invalid == "params":
        config["strategies"][0]["params"]["quantity"] = -1

    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "output"
    assert main(["batch", "--path-config", str(path), "--dir-output", str(output)]) == 1
    assert "private" not in capsys.readouterr().err
    assert not output.exists()


def test_plugin_imports_source_package_without_distribution_metadata(tmp_path, monkeypatch):
    package = tmp_path / "example_source_only"
    package.mkdir()
    (package / "__init__.py").write_text(
        'class Strategy: pass\nSTRATEGIES = {"Example": Strategy}\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    modules, strategies = batch._load_plugins(["example_source_only"])
    assert list(strategies) == ["Example"]
    assert strategies["Example"] is modules[0].Strategy


@pytest.mark.parametrize(
    "key",
    [
        "initial_capital",
        "capital",
        "commission",
        "commission_config",
        "commission_rate",
        "fixed_per_lot",
    ],
)
def test_money_in_strategy_params_is_rejected_before_data(tmp_path, monkeypatch, config, key):
    monkeypatch.setattr(batch, "select_preflight", _no_data)
    config["strategies"][0]["params"][key] = 1
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("invalid", "error", "message"),
    [
        ("accounts", ConfigError, "exactly one account is supported in a portfolio, got 2"),
        ("allocations", ValidationError, "Input should be 'equal_notional'"),
        ("portfolios", ValidationError, "Extra inputs are not permitted"),
    ],
)
def test_unsupported_portfolio_shapes_are_rejected(tmp_path, config, invalid, error, message):
    if invalid == "accounts":
        config["portfolio"]["accounts"] *= 2
    elif invalid == "allocations":
        config["portfolio"]["allocation"] = ["equal_notional", "equal_notional"]
    else:
        config["portfolios"] = [config["portfolio"], config["portfolio"]]
        del config["portfolio"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(error, match=message):
        load_config(path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c["portfolio"]["accounts"].append(dict(c["portfolio"]["accounts"][0])), "got 2"),
        (lambda c: c["strategies"][0]["params"].update({"initial_capital": 5}), "portfolio"),
    ],
)
def test_cli_names_safe_configuration_errors(tmp_path, config, capsys, mutate, message):
    mutate(config)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    assert message in capsys.readouterr().err
