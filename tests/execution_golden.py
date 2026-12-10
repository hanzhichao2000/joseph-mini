import hashlib
import json
from datetime import date
from pathlib import Path

import weight_stub
import yaml
from test_batch_next_open import NextOpenStub, engine_bar, engine_day, make_engine, sparse
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import _decision_rows, env_builder, rows, run, shanghai

from joseph_mini.batch import run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import BatchInstanceResult, reserve_output, write_results

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW, OTHER = "CFFEX.IF2502", "CFFEX.IH2502", "CFFEX.IC2502"


def example_same_close(tmp_path, monkeypatch):
    example = ROOT / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(example))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(example / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    credentials = tmp_path / "xdg" / "joseph" / ".env"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    output = tmp_path / "out"
    run_batch(
        load_config(example / "config.yaml", start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path / "work",
        output=output,
        date_source="cli",
    )
    return output


def weights(tmp_path, monkeypatch, *, next_open=False, held=False):
    if next_open:
        monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    data = rows()
    if held:
        sparse(data, OLD, "2025-01-02", {"09:35"})
    result = run(tmp_path, env_builder(tmp_path, monkeypatch)(data))
    order = _decision_rows(result, "2025-01-02#0")[2][0]
    assert order["filled_at"] == (
        "2025-01-03T09:35:00"
        if held
        else "2025-01-02T15:00:00"
        if next_open
        else "2025-01-02T09:35:00"
    )
    return tmp_path / "out"


def roll_inside_session(tmp_path, monkeypatch):
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["contract-observation"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["open_interest"]["value"] = 9000
    result = run(tmp_path, _selector_config(build, data))
    orders = [
        o
        for o in result.instances["strategy-1"].tables["orders"].to_pylist()
        if o["decision_id"] == "2025-01-03#0"
    ]
    assert [(o["offset"], o["status"]) for o in orders] == [("CLOSE", "FILLED"), ("OPEN", "FILLED")]
    return tmp_path / "out"


def risk_recheck_cancel(tmp_path, monkeypatch):
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", NextOpenStub)
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["contract-observation"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["open_interest"]["value"] = 9000
    for row in data["contract-day"]:
        if row["day"] in ("2025-01-02", "2025-01-03"):
            row["margin_rate"] = 0.95 if row["symbol"] == "CFFEX.IF2503" else 0.5
    stamp = shanghai("2025-01-03", "11:00")
    data["example-bars"].append(
        {"day": "2025-01-03", "subject": "IF", "symbol": "IF", "timestamp": stamp, "close": 3000.0}
    )
    data["contract-bars-5m"].append(
        {
            "day": "2025-01-03",
            "subject": "IF",
            "symbol": OLD,
            "timestamp": stamp,
            "open": 100.0,
            "high": 3000.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 100.0,
        }
    )
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["portfolio"]["accounts"][0]["initial_capital"] = 100_000
    config_path.write_text(yaml.safe_dump(config))
    tables = run(tmp_path, config_path).instances["strategy-1"].tables
    actions = tables["actions"].to_pylist()
    assert len(actions) == 1 and actions[0]["action"] == "cancel"
    assert actions[0]["timestamp"] == "2025-01-03T11:00:00"
    assert actions[0]["required_margin"] == 57000.0
    return tmp_path / "out"


def direct(tmp_path, kind):
    def bars(day, clock, names=(OLD, NEW)):
        return {name: engine_bar(day, clock, name) for name in names}

    engine = make_engine(capital=1000)
    first = engine_day(
        engine,
        1,
        [(OLD, 1, {OLD}, bars(1, "10:00", (OLD,))), (OLD, 1, {OLD}, bars(1, "11:00", (OLD,)))],
        [],
    )
    days = [(date(2025, 1, 1), first)]
    if kind == "order_pending":
        second = engine_day(
            engine,
            2,
            [
                (NEW, 1, {OLD, NEW}, bars(2, "14:55")),
                (OTHER, 1, {OTHER, OLD}, bars(2, "15:00", (OTHER,))),
            ],
            [],
            symbols=(OLD, NEW, OTHER),
        )
        assert second.allocations[1].reason == "order pending"
    else:
        second = engine_day(
            engine, 2, [(NEW, 1, {OLD, NEW}, bars(2, "15:00"))], [], finalize=kind == "finalization"
        )
        if kind == "finalization":
            assert [(o.status, o.reason) for o in second.orders] == [
                ("FILLED", None),
                ("CANCELLED", "window end"),
                ("CANCELLED", "window end"),
            ]
        else:
            assert not second.orders
    days.append((date(2025, 1, 2), second))
    if kind == "roll_across_session":
        third = engine_day(engine, 3, [(OLD, 0, {OLD}, bars(3, "09:30"))], [])
        assert [(o.symbol, o.status) for o in third.orders] == [(OLD, "FILLED"), (NEW, "FILLED")]
        days.append((date(2025, 1, 3), third))
    output = tmp_path / "out"
    reserve_output(output)
    instance = BatchInstanceResult("strategy-1", "Example", tuple(days), [], "next_open")
    write_results(output, days[0][0], days[-1][0], [instance], date_source="cli")
    return output


def scenarios():
    return {
        "example_same_close": example_same_close,
        "weights_same_close": lambda p, m: weights(p, m),
        "weights_next_open": lambda p, m: weights(p, m, next_open=True),
        "held_across_session": lambda p, m: weights(p, m, next_open=True, held=True),
        "roll_inside_session": roll_inside_session,
        "roll_across_session": lambda p, m: direct(p, "roll_across_session"),
        "cut_between_order_and_fill": lambda p, m: direct(p, "cut_between_order_and_fill"),
        "finalization": lambda p, m: direct(p, "finalization"),
        "risk_recheck_cancel": risk_recheck_cancel,
        "order_pending": lambda p, m: direct(p, "order_pending"),
    }


def digest(result_dir):
    result = {}
    for path in sorted(result_dir.rglob("*")):
        if path.is_file() and (
            path.suffix == ".parquet" or path.name in {"summary.json", "run.json"}
        ):
            content = path.read_bytes()
            if path.name == "run.json":
                document = json.loads(content)
                if isinstance(document.get("configuration"), dict):
                    document["configuration"].pop("execution", None)
                content = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
            result[path.relative_to(result_dir).as_posix()] = hashlib.sha256(content).hexdigest()
    return result


def capture(tmp_path, monkeypatch):
    result = {}
    for name, scenario in scenarios().items():
        path = tmp_path / name
        path.mkdir()
        with monkeypatch.context() as isolated:
            result[name] = digest(scenario(path, isolated))
    return result
