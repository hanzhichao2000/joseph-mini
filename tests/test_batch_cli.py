import json
from types import SimpleNamespace

import pytest
import yaml
from joseph_dal import ProviderDiscoveryError
from pydantic import ValidationError

from joseph_mini import batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config


@pytest.fixture
def config():
    return {
        "plugins": ["example-plugin"],
        "start": "2025-01-02",
        "end": "2025-01-03",
        "strategies": [{"klass": "Example", "params": {"quantity": 2}}],
        "dal": {"sources": {"bars": ["example"]}},
    }


def test_json_and_yaml_share_configuration(tmp_path, config):
    json_path = tmp_path / "config.json"
    yaml_path = tmp_path / "config.yaml"
    json_path.write_text(json.dumps(config))
    yaml_path.write_text(yaml.safe_dump(config))
    assert load_config(json_path) == load_config(yaml_path)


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

    def entries(_plugins, _group):
        if invalid in {"missing", "collision"}:
            raise ProviderDiscoveryError("private package details")
        return {"Example": SimpleNamespace(load=lambda: Strategy)}

    monkeypatch.setattr(batch, "scoped_entry_points", entries)
    monkeypatch.setattr(batch, "discover_batch_providers", lambda _: {"example": object()})
    monkeypatch.setattr(batch, "select_preflight", _no_data)
    if invalid == "window":
        config["end"] = "2025-01-01"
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
