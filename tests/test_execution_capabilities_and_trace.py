import json
from dataclasses import replace

import joseph_exec
import pytest
import yaml
from execution_golden import example_same_close
from test_batch_results import END, START, _trace_instance
from test_batch_results import instance as results_instance  # noqa: F401
from test_order_owner_config import config_path

from joseph_mini.batch_config import ConfigError, load_config
from joseph_mini.batch_results import read_results, reserve_output, write_results
from joseph_mini.oms.protocols import LogicalOrderSummary, RemainderRecord


@pytest.mark.parametrize(
    ("features", "needs", "message"),
    [
        ((), (), "single-physical"),
        (("single-physical", "split"), (), "single-physical"),
        (("split",), (), "stepping"),
        (("gap-fill",), (), "single-physical"),
        (("split", "gap-fill"), ("stepping",), "deadline-cancel"),
    ],
)
def test_invalid_declarations_rejected_at_load(tmp_path, monkeypatch, features, needs, message):
    class Invalid:
        algo_id = "invalid"
        owner_needs = needs

    Invalid.features = features
    original = joseph_exec.discover_execution_algos
    monkeypatch.setattr(
        joseph_exec, "discover_execution_algos", lambda: {**original(), "invalid": Invalid}
    )
    path = config_path(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["execution"] = "invalid"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match=f"invalid.*{message}"):
        load_config(path, start="2025-01-02", end="2025-01-03")


def test_required_gap_fill_rejected_at_load(tmp_path):
    path = config_path(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["required_execution_features"] = ["gap-fill"]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match="immediate.*gap-fill"):
        load_config(path, start="2025-01-02", end="2025-01-03")


def test_default_trace_and_run_record(tmp_path, monkeypatch):
    output = example_same_close(tmp_path, monkeypatch)
    assert (
        json.loads((output / "run.json").read_text())["configuration"][
            "required_execution_features"
        ]
        == []
    )
    result = read_results(output)
    for name, entry in result.instances.items():
        assert "logical_orders" not in entry.tables and "remainders" not in entry.tables
        assert not (output / name / "logical_orders.parquet").exists()
        assert "logical_order_id" not in entry.tables["orders"].column_names


def test_split_trace_round_trip(tmp_path, results_instance):  # noqa: F811
    traced = _trace_instance(results_instance)
    first_day, first = traced.days[0]
    order = first.orders[0]
    child = replace(order, order_id="child-10")
    decision_id = f"{START}#0"
    traced = replace(
        traced,
        days=((first_day, replace(first, orders=(*first.orders, child))), *traced.days[1:]),
        split_trace=True,
        logical_orders=(
            LogicalOrderSummary("ord-1", decision_id, 1, 1, 0, 0, 100, "FILLED", None, 1),
            LogicalOrderSummary("ord-10", decision_id, 1, 0, 1, 0, None, "CANCELLED", "cancel", 1),
        ),
        remainders=(RemainderRecord("ord-10", "child-10", 1, 0, 1, "cancel"),),
        physical_logical_ids={order.order_id: "ord-1", "child-10": "ord-10"},
    )
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [traced], date_source="cli")
    tables = read_results(tmp_path).instances[traced.instance_id].tables
    logical = {row["logical_order_id"]: row for row in tables["logical_orders"].to_pylist()}
    orders = {row["order_id"]: row for row in tables["orders"].to_pylist()}
    decisions = {row["decision_id"]: row for row in tables["decisions"].to_pylist()}
    assert logical["ord-10"]["average_fill_price"] is None
    assert orders["child-10"]["logical_order_id"] == "ord-10"
    assert tables["remainders"].to_pylist()[0]["logical_order_id"] == "ord-10"
    for fill in tables["fills"].to_pylist():
        parent = orders[fill["order_id"]]["logical_order_id"]
        assert decisions[logical[parent]["decision_id"]]["decision_id"] == decision_id
    assert {row["order_id"] for row in orders.values() if row["logical_order_id"] == "ord-10"} == {
        "child-10"
    }


def test_split_rejected_by_reference_owner(tmp_path, monkeypatch):
    class Split:
        algo_id = "split-test"
        features = ("split",)
        owner_needs = ("stepping",)

    original = joseph_exec.discover_execution_algos
    monkeypatch.setattr(
        joseph_exec, "discover_execution_algos", lambda: {**original(), "split-test": Split}
    )
    path = config_path(tmp_path)
    data = yaml.safe_load(path.read_text())
    data["execution"] = "split-test"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="split-test.*mini-reference.*stepping"):
        load_config(path, start="2025-01-02", end="2025-01-03")


def test_foreign_gateway_rejected(tmp_path, monkeypatch):
    class TickOwner:
        features = ("tick",)
        admitted_gateways = ("gw-tick",)

    from joseph_mini import batch_config

    original = batch_config.discover_order_owners
    monkeypatch.setattr(
        batch_config, "discover_order_owners", lambda: {**original(), "tick-owner": TickOwner}
    )
    path = config_path(tmp_path, "tick-owner")
    with pytest.raises(ConfigError, match="tick-owner.*gw-bar"):
        load_config(path, start="2025-01-02", end="2025-01-03")


def test_split_roll_refuses_before_order_and_open_only_executes():
    from test_batch_next_open import engine_bar
    from test_execution_routing import CountingExecution, make_recording_engine, replay_target

    execution = CountingExecution()
    engine, gateway = make_recording_engine(execution)
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    replay_target(engine, 1, old, 1, {old: engine_bar(1, "10:00", old)})
    gateway.commands.clear()
    engine._execution.features = ("split",)
    bars = {symbol: engine_bar(2, "10:00", symbol) for symbol in (old, new)}
    with pytest.raises(ValueError, match="splitting algorithm.*2025-01-02#0"):
        replay_target(engine, 2, new, 1, bars, next_open=True)
    assert not gateway.commands

    engine, gateway = make_recording_engine(CountingExecution())
    engine._execution.features = ("split",)
    replay_target(engine, 2, new, 1, {new: bars[new]}, next_open=True)
    assert len(gateway.commands) == 1


def test_split_same_close_rejected_before_market_data(tmp_path, monkeypatch):
    from joseph_exec_immediate import Immediate
    from test_batch_weights import env_builder, rows

    from joseph_mini import batch, batch_config
    from joseph_mini.batch import BatchError, run_batch
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    class Split(Immediate):
        algo_id = "split-test"
        features = ("split",)
        owner_needs = ("stepping",)

    class CapableOwner(MiniReferenceOrderOwner):
        features = ("bar", "stepping", "deadline-cancel")
        admitted_gateways = ("gw-bar",)

    algorithms = joseph_exec.discover_execution_algos
    monkeypatch.setattr(
        joseph_exec, "discover_execution_algos", lambda: {**algorithms(), "split-test": Split}
    )
    for module in (batch, batch_config):
        owners = module.discover_order_owners
        monkeypatch.setattr(
            module,
            "discover_order_owners",
            lambda owners=owners: {**owners(), "capable": CapableOwner},
        )
    execution = joseph_exec.Execution(Split())
    assert "split" in execution.features
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: execution)
    admissions = []
    admit = batch._admit

    def spy(config, capability, *args, **kwargs):
        admissions.append(capability)
        return admit(config, capability, *args, **kwargs)

    monkeypatch.setattr(batch, "_admit", spy)
    path = env_builder(tmp_path, monkeypatch)(rows())
    config_data = yaml.safe_load(path.read_text())
    config_data.update(execution="split-test", order_owner="capable")
    path.write_text(yaml.safe_dump(config_data))
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    with pytest.raises(BatchError, match="split-test.*same_close"):
        run_batch(config, base_dir=tmp_path / "work", output=tmp_path / "out")
    assert admissions == ["trading_calendar"]


def test_capable_split_owner_refuses_dependent_roll_before_submission(monkeypatch):
    from test_batch_next_open import engine_bar
    from test_execution_routing import CountingExecution, make_recording_engine, replay_target

    from joseph_mini.trading import day_engine
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    class CapableOwner(MiniReferenceOrderOwner):
        features = ("bar", "stepping", "deadline-cancel")
        admitted_gateways = ("gw-bar",)

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.submissions = []

        def submit_logical(self, order, **kwargs):
            self.submissions.append(("logical", order.order_id))
            return super().submit_logical(order, **kwargs)

        def submit_physical(self, order, **kwargs):
            self.submissions.append(("physical", order.order_id))
            return super().submit_physical(order, **kwargs)

    monkeypatch.setattr(
        day_engine, "open_order_owner", lambda name, **kwargs: CapableOwner(**kwargs)
    )
    execution = CountingExecution()
    engine, gateway = make_recording_engine(execution)
    owner = engine.order_owner
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    replay_target(engine, 1, old, 1, {old: engine_bar(1, "10:00", old)})
    assert owner.submissions and gateway.commands
    owner.submissions.clear()
    gateway.commands.clear()
    execution.features = ("split",)
    bars = {symbol: engine_bar(2, "10:00", symbol) for symbol in (old, new)}
    with pytest.raises(ValueError, match="splitting algorithm.*2025-01-02#0"):
        replay_target(engine, 2, new, 1, bars, next_open=True)
    assert not owner.submissions and not gateway.commands

    engine, gateway = make_recording_engine(CountingExecution())
    engine._execution.features = ("split",)
    replay_target(engine, 2, new, 1, {new: bars[new]}, next_open=True)
    assert engine.order_owner.submissions and len(gateway.commands) == 1


def test_split_trace_full_bidirectional_joins(tmp_path, results_instance):  # noqa: F811
    traced = _trace_instance(results_instance)
    day, result = traced.days[0]
    order, rejected = result.orders
    child = replace(order, order_id="child-extra")
    traced = replace(
        traced,
        days=((day, replace(result, orders=(*result.orders, child))), *traced.days[1:]),
        split_trace=True,
        logical_orders=(
            LogicalOrderSummary("ord-1", f"{START}#0", 2, 1, 1, 0, 100, "CANCELLED", "cancel", 2),
            LogicalOrderSummary("ord-10", f"{START}#0", 1, 0, 1, 0, None, "CANCELLED", "cancel", 1),
        ),
        remainders=(
            RemainderRecord("ord-1", "child-extra", 1, 0, 1, "cancel"),
            RemainderRecord("ord-10", rejected.order_id, 1, 0, 1, "cancel"),
        ),
        physical_logical_ids={
            order.order_id: "ord-1",
            child.order_id: "ord-1",
            rejected.order_id: "ord-10",
        },
    )
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [traced], date_source="cli")
    tables = read_results(tmp_path).instances[traced.instance_id].tables
    decisions = {r["decision_id"]: r for r in tables["decisions"].to_pylist()}
    logical = {r["logical_order_id"]: r for r in tables["logical_orders"].to_pylist()}
    orders = {r["order_id"]: r for r in tables["orders"].to_pylist()}
    fills = tables["fills"].to_pylist()
    remainders = tables["remainders"].to_pylist()
    assert set(logical) == {"ord-1", "ord-10"}
    assert logical["ord-10"]["average_fill_price"] is None
    assert {k for k, v in logical.items() if v["decision_id"] == f"{START}#0"} == set(logical)
    assert set(decisions) == {f"{START}#0"}
    assert {k for k, v in orders.items() if v["logical_order_id"] == "ord-1"} == {
        order.order_id,
        "child-extra",
    }
    assert {k for k, v in orders.items() if v["logical_order_id"] == "ord-10"} == {
        rejected.order_id
    }
    assert fills and {f["order_id"] for f in fills} == {order.order_id}
    for fill in fills:
        parent = logical[orders[fill["order_id"]]["logical_order_id"]]
        assert parent["decision_id"] in decisions
    assert {(r["logical_order_id"], r["physical_order_id"]) for r in remainders} == {
        ("ord-1", "child-extra"),
        ("ord-10", rejected.order_id),
    }
    for remainder in remainders:
        assert (
            orders[remainder["physical_order_id"]]["logical_order_id"]
            == remainder["logical_order_id"]
        )
