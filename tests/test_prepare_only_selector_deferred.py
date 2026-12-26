"""Selector prepare-only completes daily input admission without strategy or order hooks."""

import json
import sys
from pathlib import Path
from types import ModuleType

import yaml
from test_batch_weights import default_sources, env_builder, rows
from weight_stub import WeightStub

from joseph_mini import batch
from joseph_mini.batch import run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config

DAY1 = "2025-01-02"
DAY2 = "2025-01-03"
PRODUCT = "CFFEX.IF"


def _assert_single_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    value, end = decoder.raw_decode(text.lstrip())
    assert text.lstrip()[end:].strip() == ""
    assert isinstance(value, dict)
    return value


def _selector_deferred_config(tmp_path: Path, monkeypatch) -> tuple[Path, list[str]]:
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

    data = rows()
    for row in data["future-contract-catalog"]:
        row["field_known_at"].setdefault("symbol", row["known_at"])
    build = env_builder(tmp_path, monkeypatch)
    path = build(data, sources=default_sources(), universe=None)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["plugins"] = [plugin_name, *config["plugins"]]
    config["strategies"][0].update(
        klass="RecordingSelectorStrategy",
        params={"weight": 0.6, "primary_instrument": f"{PRODUCT}%1"},
    )
    config["universe"] = {"plugins": ["futures"], "filters": {}}
    config["start"] = DAY1
    config["end"] = DAY2
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, hooks


def test_selector_prepare_only_completes_observations_without_hooks(tmp_path, monkeypatch, capsys):
    path, hooks = _selector_deferred_config(tmp_path, monkeypatch)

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
    assert report["window"] == {"start": DAY1, "end": DAY2}
    assert report["deferred"] == []

    stages = {stage["name"]: stage["status"] for stage in report["stages"]}
    assert stages["observation-admission"] == "completed"
    assert all(
        status == "completed" for name, status in stages.items() if name != "observation-admission"
    )
    assert "contract-observation" not in report["capabilities"]
    assert report["capabilities"]["future-bar"]["status"] == "completed"
    assert report["capabilities"]["future-bar"]["cells"] > 0
    assert report["capabilities"]["future-contract-catalog"]["cells"] >= 2
    assert report["capabilities"]["future-bar-minute"]["cells"] == 2

    assert hooks == []
    assert published == [] and reserved == []
    assert not (tmp_path / "out").exists()

    out = tmp_path / "out"
    run_batch(load_config(path), base_dir=tmp_path, output=out)
    assert "decide" in hooks and "build_targets" in hooks
    assert published == [str(out)]
