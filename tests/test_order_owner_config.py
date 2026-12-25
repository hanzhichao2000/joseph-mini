import json
import traceback
from pathlib import Path

import pytest
import yaml
from execution_golden import digest, example_same_close
from test_batch_futures_v2 import configure
from test_batch_weights import run

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import ConfigError, load_config
from joseph_mini.oms import host

ROOT = Path(__file__).resolve().parents[1]


def config_path(tmp_path, order_owner=None):
    config = yaml.safe_load((ROOT / "examples/batch-fixture/config.yaml").read_text())
    if order_owner is not None:
        config["order_owner"] = order_owner
        # Third-party owner does not implement whole-lot sizing.
        config["accounts"][0]["fractional_diagnostic"] = True
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_default_order_owner(tmp_path):
    assert (
        load_config(config_path(tmp_path), start="2025-01-02", end="2025-01-03").order_owner
        == "mini-reference"
    )


def test_explicit_order_owner(tmp_path):
    assert (
        load_config(
            config_path(tmp_path, "mini-reference"), start="2025-01-02", end="2025-01-03"
        ).order_owner
        == "mini-reference"
    )


def test_unknown_order_owner_fails_before_data_access(tmp_path, monkeypatch):
    monkeypatch.setattr("joseph_mini.batch.run_batch", lambda *a, **k: pytest.fail("data accessed"))
    path = config_path(tmp_path, "/private/password")
    with pytest.raises(ConfigError, match="^unknown order owner$") as exc:
        load_config(path, start="2025-01-02", end="2025-01-03")
    assert "/private/password" not in str(exc.value)
    assert "/private/password" not in "".join(traceback.format_exception(exc.value))
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None


@pytest.mark.parametrize("order_owner", ["/private/secret", ["/private/secret"]])
def test_run_batch_unknown_order_owner_via_model_copy_fails_before_data_access(
    tmp_path, monkeypatch, order_owner
):
    config = load_config(config_path(tmp_path), start="2025-01-02", end="2025-01-03")
    monkeypatch.setattr(
        "joseph_mini.batch.discover_batch_providers", lambda *a, **k: pytest.fail("data accessed")
    )
    with pytest.raises(BatchError, match="^unknown order owner$") as exc:
        run_batch(
            config.model_copy(update={"order_owner": order_owner}),
            base_dir=tmp_path,
            output=tmp_path / "out",
        )
    assert "/private/secret" not in str(exc.value)
    assert "/private/secret" not in "".join(traceback.format_exception(exc.value))
    assert not (tmp_path / "out").exists()


def test_run_record_contains_order_owner(tmp_path, monkeypatch):
    output = example_same_close(tmp_path, monkeypatch)
    record = json.loads((output / "run.json").read_text())
    assert record["configuration"]["order_owner"] == "mini-reference"
    fixture = json.loads((ROOT / "tests/fixtures/execution_seam_golden.json").read_text())
    assert digest(output) == fixture["example_same_close"]


def test_configured_custom_order_owner_attached_via_discovery(tmp_path, monkeypatch):
    discover = host.discover_order_owners
    opened = []

    def custom(**kwargs):
        opened.append(kwargs)
        return discover()["mini-reference"](**kwargs)

    def discover_custom():
        return {**discover(), "custom-probe": custom}

    monkeypatch.setattr(host, "discover_order_owners", discover_custom)
    monkeypatch.setattr("joseph_mini.batch_config.discover_order_owners", discover_custom)
    monkeypatch.setattr("joseph_mini.batch.discover_order_owners", discover_custom)
    path = configure(tmp_path, monkeypatch)[0]
    config = yaml.safe_load(path.read_text())
    config["order_owner"] = "custom-probe"
    path.write_text(yaml.safe_dump(config))
    run(tmp_path, path)
    assert opened and all(call["session"] is not None for call in opened)
    record = json.loads((tmp_path / "out" / "run.json").read_text())
    assert record["configuration"]["order_owner"] == "custom-probe"


def test_custom_owner_discovery_regular_batch(tmp_path, monkeypatch):
    discover = host.discover_order_owners
    opened = []

    def custom(**kwargs):
        opened.append(kwargs)
        return discover()["mini-reference"](**kwargs)

    def discover_custom():
        return {**discover(), "custom-probe": custom}

    monkeypatch.setattr(host, "discover_order_owners", discover_custom)
    monkeypatch.setattr("joseph_mini.batch_config.discover_order_owners", discover_custom)
    monkeypatch.setattr("joseph_mini.batch.discover_order_owners", discover_custom)
    example = ROOT / "examples/batch-fixture"
    monkeypatch.syspath_prepend(str(example))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(example / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    credentials = tmp_path / "xdg/joseph/.env"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    config = load_config(
        config_path(tmp_path, "custom-probe"), start="2025-01-02", end="2025-01-03"
    )
    output = tmp_path / "out"
    run_batch(config, base_dir=tmp_path / "work", output=output, date_source="cli")
    assert opened and all(call["session"] is not None for call in opened)
    assert (
        json.loads((output / "run.json").read_text())["configuration"]["order_owner"]
        == "custom-probe"
    )
