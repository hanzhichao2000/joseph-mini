"""Prepare-only never invokes strategy decision/order hooks or result publication."""

import json
import sys
from types import ModuleType

import yaml
from test_batch_weights import env_builder, rows
from weight_stub import WeightStub

from joseph_mini import batch
from joseph_mini.batch import run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config


def test_prepare_only_has_no_trading_or_publication_side_effects(tmp_path, monkeypatch, capsys):
    build = env_builder(tmp_path, monkeypatch)
    config_path = build(rows(), universe=None)
    raw = yaml.safe_load(config_path.read_text())
    raw["start"] = "2025-01-02"
    raw["end"] = "2025-01-03"
    raw["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    raw["dal"]["cache_dir"] = "cache"

    hook_calls: list[str] = []

    class RecordingStrategy(WeightStub):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.decisions = []

        def decide(self, as_of, view):
            hook_calls.append("decide")
            return super().decide(as_of, view)

        def build_targets(self, as_of, weights, context):
            hook_calls.append("build_targets")
            return super().build_targets(as_of, weights, context)

        def publish(self, *args, **kwargs):
            hook_calls.append("publish")
            return []

        def place_order(self, *args, **kwargs):
            hook_calls.append("place_order")
            raise AssertionError("order placement is forbidden in prepare-only")

        def submit_order(self, *args, **kwargs):
            hook_calls.append("submit_order")
            raise AssertionError("order submission is forbidden in prepare-only")

        def on_order(self, *args, **kwargs):
            hook_calls.append("on_order")

    plugin_name = "recording_weight_plugin"
    module = ModuleType(plugin_name)
    module.STRATEGIES = {"RecordingStrategy": RecordingStrategy}
    monkeypatch.setitem(sys.modules, plugin_name, module)
    raw["plugins"] = [plugin_name, "batch_fixture"]
    raw["strategies"][0]["klass"] = "RecordingStrategy"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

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

    config = load_config(config_path)
    report = run_batch(config, base_dir=tmp_path, prepare_only=True)
    assert isinstance(report, dict)
    assert report["status"] == "prepared"
    assert hook_calls == []
    assert published == [] and reserved == []

    code = main(["batch", "--path-config", str(config_path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert json.loads(captured.out)["status"] == "prepared"
    assert hook_calls == []
    assert published == [] and reserved == []
    assert not (tmp_path / "out").exists()

    out = tmp_path / "out"
    run_batch(load_config(config_path), base_dir=tmp_path, output=out)
    assert "decide" in hook_calls and "build_targets" in hook_calls
    assert published == [str(out)] and reserved == [str(out)]
    assert (out / "manifest.json").exists()
