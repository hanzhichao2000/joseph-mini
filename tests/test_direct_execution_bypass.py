import json
from pathlib import Path

import joseph_exec
import pyarrow.parquet as pq
from execution_golden import ROOT
from joseph_exec_immediate import Immediate

from joseph_mini.batch import run_batch
from joseph_mini.batch_config import load_config


def test_direct_batch_never_constructs_algorithm_and_matches_immediate(tmp_path, monkeypatch):
    example = ROOT / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(example))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(example / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    credentials = tmp_path / "xdg" / "joseph" / ".env"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    config = load_config(example / "config.yaml", start="2025-01-02", end="2025-01-03")
    opened, called = [], []
    original = joseph_exec.open_execution

    class Probe(Immediate):
        capabilities = ("example-bars",)

        def __init__(self):
            opened.append(True)
            super().__init__()

        def on_order(self, order, context):
            called.append(True)
            return super().on_order(order, context)

    def open_execution(name):
        return joseph_exec.Execution(Probe()) if name == "probe" else original(name)

    monkeypatch.setattr(joseph_exec, "open_execution", open_execution)
    discover = joseph_exec.discover_execution_algos
    monkeypatch.setattr(
        joseph_exec, "discover_execution_algos", lambda: {**discover(), "probe": Probe}
    )
    outputs = []
    for name in ("immediate", "probe"):
        output = tmp_path / name
        run_batch(
            config.model_copy(update={"execution": name}),
            base_dir=tmp_path / f"work-{name}",
            output=output,
            date_source="cli",
        )
        outputs.append(output)
    from joseph_mini.batch_results import read_results

    for output in outputs:
        result = read_results(output)
        for instance in result.instances.values():
            assert any(
                warning["code"] == "execution_source_continuity_unverified"
                for warning in instance.summary["warnings"]
            )
    assert not opened and not called
    files = [{p.relative_to(out) for p in out.rglob("*.parquet")} for out in outputs]
    assert files[0] and files[0] == files[1]
    for path in files[0]:
        assert pq.read_table(outputs[0] / path).equals(pq.read_table(outputs[1] / path))


def test_example_same_close_golden_submits_direct_orders_as_before(tmp_path, monkeypatch):
    from execution_golden import digest, example_same_close

    fixture = Path(__file__).parent / "fixtures" / "execution_seam_golden.json"
    assert (
        digest(example_same_close(tmp_path, monkeypatch))
        == json.loads(fixture.read_text())["example_same_close"]
    )
