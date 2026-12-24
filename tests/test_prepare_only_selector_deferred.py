"""Selector prepare-only reports deferred observations and runs no strategy or order hooks."""

import json
import sys
from pathlib import Path
from types import ModuleType

import yaml
from canonical_fixture import (
    BASIC_CAPABILITIES,
    CALLS_ENV,
    CATALOG_CAPABILITY,
    DAY1,
    DAY2,
    OBSERVATION_CAPABILITY,
    PRODUCT,
    SOURCE,
    install_env,
    make_data,
    read_calls,
)
from weight_stub import WeightStub

from joseph_mini import batch
from joseph_mini.batch import run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config


def _assert_single_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    value, end = decoder.raw_decode(text.lstrip())
    assert text.lstrip()[end:].strip() == ""
    assert isinstance(value, dict)
    return value


def _selector_deferred_config(tmp_path: Path, monkeypatch) -> tuple[Path, list[str]]:
    install_env(tmp_path, monkeypatch, make_data())
    hooks: list[str] = []

    class RecordingSelectorStrategy(WeightStub):
        def decide(self, as_of, view):
            hooks.append("decide")
            return super().decide(as_of, view)

        def build_targets(self, as_of, weights, context):
            hooks.append("build_targets")
            return super().build_targets(as_of, weights, context)

        def publish(self, *args, **kwargs):
            hooks.append("publish")
            return []

        def place_order(self, *args, **kwargs):
            hooks.append("place_order")
            raise AssertionError("order placement is forbidden in prepare-only")

        def submit_order(self, *args, **kwargs):
            hooks.append("submit_order")
            raise AssertionError("order submission is forbidden in prepare-only")

        def on_order(self, *args, **kwargs):
            hooks.append("on_order")

    plugin_name = "recording_selector_deferred_plugin"
    module = ModuleType(plugin_name)
    module.STRATEGIES = {"RecordingSelectorStrategy": RecordingSelectorStrategy}
    monkeypatch.setitem(sys.modules, plugin_name, module)

    sources = {
        name: [SOURCE] for name in (*BASIC_CAPABILITIES, CATALOG_CAPABILITY, OBSERVATION_CAPABILITY)
    }
    config = {
        "plugins": [plugin_name, "canonical_fixture"],
        "start": DAY1.isoformat(),
        "end": DAY2.isoformat(),
        "universe": {
            "symbols": [{"symbol": f"{PRODUCT}%1"}],
            "filters": {"futures": {"min_volume": 0}},
        },
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "RecordingSelectorStrategy",
                "params": {"weight": 0.6},
            }
        ],
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
        "dal": {"cache_dir": "cache", "sources": sources},
    }
    path = tmp_path / "selector-deferred.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, hooks


def test_selector_prepare_only_reports_deferred_observations_without_hooks(
    tmp_path, monkeypatch, capsys
):
    path, hooks = _selector_deferred_config(tmp_path, monkeypatch)
    calls_file = tmp_path / "prepare.calls"
    monkeypatch.setenv(CALLS_ENV, str(calls_file))

    published: list[str] = []
    reserved: list[str] = []
    real_write = batch.write_results
    real_reserve = batch.reserve_output

    def recording_write(*args, **kwargs):
        published.append(str(args[0]))
        return real_write(*args, **kwargs)

    def recording_reserve(*args, **kwargs):
        reserved.append(str(args[0]))
        return real_reserve(*args, **kwargs)

    monkeypatch.setattr(batch, "write_results", recording_write)
    monkeypatch.setattr(batch, "reserve_output", recording_reserve)

    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    report = _assert_single_json(captured.out)

    assert code == 0, captured.err
    assert report["status"] == "prepared"
    assert report["window"] == {"start": DAY1.isoformat(), "end": DAY2.isoformat()}
    assert len(report["deferred"]) == 1
    deferred = report["deferred"][0]
    assert deferred["capability"] == OBSERVATION_CAPABILITY
    assert deferred["cells"] == 2
    assert isinstance(deferred["reason"], str) and deferred["reason"].strip()

    stages = {stage["name"]: stage["status"] for stage in report["stages"]}
    assert stages["observation-admission"] == "deferred"
    assert all(
        status == "completed" for name, status in stages.items() if name != "observation-admission"
    )
    assert OBSERVATION_CAPABILITY not in report["capabilities"]
    assert report["capabilities"][CATALOG_CAPABILITY]["cells"] == 2
    assert report["capabilities"]["future-bar-minute"]["cells"] == 2

    fetched = read_calls(calls_file)
    assert fetched
    fetched_caps = {entry["capability"] for entry in fetched}
    assert CATALOG_CAPABILITY in fetched_caps
    assert "future-bar-minute" in fetched_caps
    assert OBSERVATION_CAPABILITY not in fetched_caps
    for capability in (CATALOG_CAPABILITY, "future-bar-minute"):
        related = [entry for entry in fetched if entry["capability"] == capability]
        assert all(entry["subjects"] == [PRODUCT] for entry in related)

    assert hooks == []
    assert published == [] and reserved == []
    assert not (tmp_path / "out").exists()

    out = tmp_path / "out"
    run_batch(load_config(path), base_dir=tmp_path, output=out)
    assert "decide" in hooks and "build_targets" in hooks
    assert published == [str(out)]
