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
    from datetime import datetime

    from joseph_mini.trading.day_context import OrderAction

    traced = _trace_instance(results_instance)
    first_day, first = traced.days[0]
    order = first.orders[0]
    child = replace(order, order_id="child-10")
    decision_id = f"{START}#0"
    action = OrderAction(
        first_day,
        datetime(2025, 1, 2, 10, 0),
        "child-10",
        "stale-decision",
        "cancel",
        "cancel",
        0.0,
        0.0,
    )
    traced = replace(
        traced,
        days=(
            (first_day, replace(first, orders=(*first.orders, child), actions=(action,))),
            *traced.days[1:],
        ),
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
    actions = {row["order_id"]: row for row in tables["actions"].to_pylist()}
    decisions = {row["decision_id"]: row for row in tables["decisions"].to_pylist()}
    assert logical["ord-10"]["average_fill_price"] is None
    assert orders["child-10"]["logical_order_id"] == "ord-10"
    assert orders["child-10"]["decision_id"] == decision_id
    assert orders["child-10"]["kind"] == "decision"
    assert actions["child-10"]["decision_id"] == decision_id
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
    with pytest.raises(ConfigError, match="tick-owner.*NaiveBarGateway"):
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
        admitted_gateways = ("NaiveBarGateway",)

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
    assert admissions == []


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "probe"])
def test_split_views_refused_before_calendar_admission(tmp_path, monkeypatch, declared):
    from joseph_exec_immediate import Immediate
    from test_batch_weights import env_builder, rows
    from weight_stub import WeightStub

    from joseph_mini import batch, batch_config
    from joseph_mini.batch import BatchError, run_batch
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    monkeypatch.setattr(WeightStub, "decision_timing", "next_open")

    class Split(Immediate):
        algo_id = "split-views"
        features = ("split",)
        owner_needs = ("stepping",)
        capabilities = ("bars",)

    class CapableOwner(MiniReferenceOrderOwner):
        features = ("bar", "stepping", "deadline-cancel")
        admitted_gateways = ("NaiveBarGateway",)

    def factory():
        return Split()

    algorithms = joseph_exec.discover_execution_algos
    monkeypatch.setattr(
        joseph_exec,
        "discover_execution_algos",
        lambda: {**algorithms(), "split-views": Split if declared else factory},
    )
    for module in (batch, batch_config):
        owners = module.discover_order_owners
        monkeypatch.setattr(
            module,
            "discover_order_owners",
            lambda owners=owners: {**owners(), "capable": CapableOwner},
        )
    opened = []
    validated_executions = []
    validate = batch.validate_execution_config

    def open_execution(name):
        execution = joseph_exec.Execution(Split())
        opened.append((name, execution))
        return execution

    def validate_spy(*args, **kwargs):
        validated_executions.append(kwargs.get("execution"))
        return validate(*args, **kwargs)

    monkeypatch.setattr(joseph_exec, "open_execution", open_execution)
    monkeypatch.setattr(batch, "validate_execution_config", validate_spy)
    admissions = []
    admit = batch._admit

    def spy(config, capability, *args, **kwargs):
        admissions.append(capability)
        return admit(config, capability, *args, **kwargs)

    monkeypatch.setattr(batch, "_admit", spy)
    path = env_builder(tmp_path, monkeypatch)(rows())
    data = yaml.safe_load(path.read_text())
    data.update(execution="split-views", order_owner="capable")
    path.write_text(yaml.safe_dump(data))
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    opened.clear()
    with pytest.raises(BatchError, match="later-clock views"):
        run_batch(config, base_dir=tmp_path / "work", output=tmp_path / "out")
    assert [name for name, _ in opened] == ([] if declared else ["split-views"] * 2)
    assert validated_executions == ([None, None] if declared else [None, opened[1][1]])
    assert admissions == []


def test_capable_split_owner_refuses_dependent_roll_before_submission(monkeypatch):
    from test_batch_next_open import engine_bar
    from test_execution_routing import CountingExecution, make_recording_engine, replay_target

    from joseph_mini.trading import day_engine
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    class CapableOwner(MiniReferenceOrderOwner):
        features = ("bar", "stepping", "deadline-cancel")
        admitted_gateways = ("NaiveBarGateway",)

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


def test_opened_instance_declaration_rejected_before_market_data(tmp_path, monkeypatch):
    from joseph_exec_immediate import Immediate
    from test_batch_weights import env_builder, rows

    from joseph_mini import batch
    from joseph_mini.batch import BatchError, run_batch

    class Mutable(Immediate):
        algo_id = "mutable"
        features = ("single-physical",)

        def __init__(self):
            self.features = ("split",)
            self.owner_needs = ()

    discover = joseph_exec.discover_execution_algos
    monkeypatch.setattr(
        joseph_exec, "discover_execution_algos", lambda: {**discover(), "mutable": Mutable}
    )
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Mutable()))
    admissions = []
    original = batch._admit

    def admit(config, capability, *args, **kwargs):
        admissions.append(capability)
        return original(config, capability, *args, **kwargs)

    monkeypatch.setattr(batch, "_admit", admit)
    path = env_builder(tmp_path, monkeypatch)(rows())
    data = yaml.safe_load(path.read_text())
    data["execution"] = "mutable"
    path.write_text(yaml.safe_dump(data))
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    with pytest.raises(BatchError, match="mutable.*stepping"):
        run_batch(config, base_dir=tmp_path / "work", output=tmp_path / "out")
    assert admissions == ["trading_calendar"]


def test_external_split_owner_stepped_trace_round_trip(tmp_path, monkeypatch, results_instance):  # noqa: F811
    from datetime import datetime, timedelta

    from oms_test_owner import ContractTestOwner
    from test_batch_next_open import engine_bar
    from test_execution_routing import make_recording_engine

    from joseph_mini.trading import day_engine

    class Split:
        algo_id = "stepped"
        capabilities = ()
        features = ("split",)
        owner_needs = ("stepping", "deadline-cancel")

        def child(self, order, at, name):
            command = order.command
            return joseph_exec.ChildOrder(
                symbol=command.symbol,
                side=command.side,
                offset=command.offset,
                type="LIMIT" if name == "wakeup" else command.type,
                quantity=1,
                price=1 if name == "wakeup" else command.price,
                timing=command.timing,
                deadline=at + timedelta(hours=1) if name == "wakeup" else None,
                as_of=at,
                after=command.after,
                order_id=name,
                logical_order_id=command.order_id,
            )

        def on_order(self, order, context):
            context.sink.submit(self.child(order, order.command.as_of, "initial"))
            context.sink.schedule_wakeup(order.command.as_of + timedelta(hours=1))

        def on_later(self, order, context):
            context.sink.submit(self.child(order, context.clock, "wakeup"))

    monkeypatch.setattr(
        day_engine,
        "open_order_owner",
        lambda name, **kwargs: ContractTestOwner(
            **kwargs,
            policy={"margin_per_lot": 1},
            features=("bar", "stepping", "deadline-cancel"),
        ),
    )
    engine, _ = make_recording_engine(joseph_exec.Execution(Split()))
    symbol = "CFFEX.IF2502"
    bars = [engine_bar(2, hour, symbol) for hour in ("10:00", "11:00", "12:00")]
    result = engine.replay_target_day(
        trading_date=bars[0].trading_date,
        opportunities=[(symbol, 3, {symbol}, {symbol: bars[0]})],
        contract_bars=[{symbol: bar} for bar in bars],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    traced = _trace_instance(results_instance)
    day = bars[0].trading_date
    decision_id = f"{day}#0"
    traced = replace(
        traced,
        days=((day, result),),
        split_trace=True,
        logical_orders=result.logical_orders,
        remainders=result.remainders,
        physical_logical_ids=result.physical_logical_ids,
        decisions=[
            {
                "decision_id": decision_id,
                "trading_date": day,
                "timestamp": bars[0].timestamp,
                "symbol": symbol,
                "target_quantity": 3.0,
                "weight": 1.0,
                "inputs": {},
            }
        ],
        sessions=(day,),
    )
    reserve_output(tmp_path)
    write_results(tmp_path, day, day, [traced], date_source="cli")
    tables = read_results(tmp_path).instances[traced.instance_id].tables
    decisions = {row["decision_id"]: row for row in tables["decisions"].to_pylist()}
    logical = {row["logical_order_id"]: row for row in tables["logical_orders"].to_pylist()}
    orders = {row["order_id"]: row for row in tables["orders"].to_pylist()}
    fills = tables["fills"].to_pylist()
    remainders = tables["remainders"].to_pylist()
    assert set(orders) == {"initial", "wakeup"}
    assert len(logical) == 1 and set(decisions) == {decision_id}
    lid = next(iter(logical))
    assert logical[lid]["decision_id"] == decision_id
    assert {row["logical_order_id"] for row in orders.values()} == {lid}
    assert {row["order_id"] for row in fills} == {"initial"}
    assert {row["physical_order_id"] for row in remainders} == {"wakeup"}
    assert orders["initial"]["status"] == "FILLED"
    assert orders["wakeup"]["status"] == "CANCELLED"
    assert orders["initial"]["decision_id"] == decision_id
    assert orders["initial"]["kind"] == "decision"
    assert orders["wakeup"]["decision_id"] == decision_id
    assert orders["wakeup"]["kind"] == "decision"
    for fill in fills:
        assert decisions[logical[orders[fill["order_id"]]["logical_order_id"]]["decision_id"]]
    assert remainders
    for remainder in remainders:
        assert (
            orders[remainder["physical_order_id"]]["logical_order_id"]
            == remainder["logical_order_id"]
            == lid
        )


def test_external_split_partial_fill_cancel_round_trip(tmp_path, monkeypatch, results_instance):  # noqa: F811
    from datetime import datetime

    from oms_test_owner import ContractTestOwner
    from test_batch_next_open import engine_bar
    from test_execution_routing import make_recording_engine

    from joseph_mini.oms.protocols import OrderOwnerAction
    from joseph_mini.trading import day_engine

    class Split:
        algo_id = "partial"
        capabilities = ()
        features = ("split",)
        owner_needs = ("stepping",)

        def on_order(self, order, context):
            command = order.command
            context.sink.submit(
                joseph_exec.ChildOrder(
                    symbol=command.symbol,
                    side=command.side,
                    offset=command.offset,
                    type=command.type,
                    quantity=3,
                    price=command.price,
                    timing=command.timing,
                    as_of=command.as_of,
                    after=command.after,
                    order_id="child",
                    logical_order_id=command.order_id,
                )
            )

    class Owner(ContractTestOwner):
        def step(self, *, at, marks, window_end=False):
            result = super().step(at=at, marks=marks, window_end=window_end)
            if not result.fills:
                return result
            report = result.fills[0].model_copy(update={"quantity": 1.0})
            item = self.physical[report.order_id]
            item.filled = 1.0
            item.value = report.price
            item.terminal = "cancel"
            self.positions[item.order.symbol][self._side(item.order)] = 1.0
            action = OrderOwnerAction(at.date(), at, report.order_id, None, "cancel", "test")
            return replace(result, fills=(report,), actions=(*result.actions, action))

    monkeypatch.setattr(
        day_engine,
        "open_order_owner",
        lambda name, **kwargs: Owner(
            **kwargs, policy={"margin_per_lot": 1}, features=("bar", "stepping")
        ),
    )
    engine, _ = make_recording_engine(joseph_exec.Execution(Split()))
    symbol = "CFFEX.IF2502"
    bars = [engine_bar(2, hour, symbol) for hour in ("10:00", "11:00")]
    day = bars[0].trading_date
    result = engine.replay_target_day(
        trading_date=day,
        opportunities=[(symbol, 3, {symbol}, {symbol: bars[0]})],
        contract_bars=[{symbol: bar} for bar in bars],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    traced = replace(
        _trace_instance(results_instance),
        days=((day, result),),
        split_trace=True,
        logical_orders=result.logical_orders,
        remainders=result.remainders,
        physical_logical_ids=result.physical_logical_ids,
        decisions=[],
        sessions=(day,),
    )
    reserve_output(tmp_path)
    write_results(tmp_path, day, day, [traced], date_source="cli")
    rows = read_results(tmp_path).instances[traced.instance_id].tables["orders"].to_pylist()
    child = next(row for row in rows if row["order_id"] == "child")
    assert (child["quantity"], child["filled_quantity"], child["status"]) == (3.0, 1.0, "CANCELLED")
    assert child["logical_order_id"] == result.physical_logical_ids["child"]


def test_unconfirmed_stepped_child_and_overnight_fill_round_trip(
    tmp_path,
    monkeypatch,
    results_instance,  # noqa: F811
):
    from datetime import datetime, timedelta

    from oms_test_owner import ContractTestOwner
    from test_batch_next_open import engine_bar
    from test_execution_routing import make_recording_engine

    from joseph_mini.trading import day_engine

    class Split:
        algo_id = "overnight"
        capabilities = ()
        features = ("split",)
        owner_needs = ("stepping",)

        def child(self, order, at, name, quantity):
            command = order.command
            return joseph_exec.ChildOrder(
                symbol=command.symbol,
                side=command.side,
                offset=command.offset,
                type="LIMIT",
                quantity=quantity,
                price=1,
                timing=command.timing,
                as_of=at,
                after=command.after,
                order_id=name,
                logical_order_id=command.order_id,
            )

        def on_order(self, order, context):
            context.sink.submit(self.child(order, order.command.as_of, "carried", 1))
            context.sink.schedule_wakeup(order.command.as_of + timedelta(hours=1))

        def on_later(self, order, context):
            context.sink.submit(self.child(order, context.clock, "unconfirmed", 1))

    class Owner(ContractTestOwner):
        @property
        def physical_logical_ids(self):
            return {key: value.order.logical_order_id for key, value in self.physical.items()}

        def step(self, *, at, marks, window_end=False):
            from joseph_api.execution import ExecutionReport

            from joseph_mini.oms.protocols import StepResult

            if at.day == 3 and not getattr(self, "carried_filled", False):
                self.carried_filled = True
                self.positions[symbol] = {"long": 1.0, "short": 0.0}
                report = ExecutionReport(
                    report_id="overnight-fill",
                    order_id="carried",
                    kind="fill",
                    gateway_id="NaiveBarGateway",
                    venue_clock=at,
                    trading_day=at.date(),
                    quantity=1,
                    price=1,
                    fee=0,
                )
                return StepResult((), (), (report,), self.snapshot())
            return super().step(at=at, marks=marks, window_end=False)

    monkeypatch.setattr(
        day_engine,
        "open_order_owner",
        lambda name, **kwargs: Owner(
            **kwargs, policy={"margin_per_lot": 1}, features=("bar", "stepping")
        ),
    )
    engine, _ = make_recording_engine(joseph_exec.Execution(Split()))
    symbol = "CFFEX.IF2502"
    first, later, second = (
        engine_bar(2, "10:00", symbol),
        engine_bar(2, "11:00", symbol),
        engine_bar(3, "10:00", symbol, price=1),
    )
    day1 = engine.replay_target_day(
        trading_date=first.trading_date,
        opportunities=[(symbol, 1, {symbol}, {symbol: first})],
        contract_bars=[{symbol: first}, {symbol: later}],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    day2 = engine.replay_target_day(
        trading_date=second.trading_date,
        opportunities=[(symbol, 1, {symbol}, {symbol: second})],
        contract_bars=[{symbol: second}],
        settlement_price={symbol: 1},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 3, 15),
        next_open=True,
    )
    traced = replace(
        _trace_instance(results_instance),
        days=((first.trading_date, day1), (second.trading_date, day2)),
        split_trace=True,
        logical_orders=day2.logical_orders,
        physical_logical_ids=day2.physical_logical_ids,
        remainders=day2.remainders,
        decisions=[],
        sessions=(first.trading_date, second.trading_date),
    )
    reserve_output(tmp_path)
    write_results(tmp_path, first.trading_date, second.trading_date, [traced], date_source="cli")
    rows = read_results(tmp_path).instances[traced.instance_id].tables["orders"].to_pylist()
    assert not any(row["order_id"] == "unconfirmed" for row in rows)
    carried = [
        row
        for row in rows
        if row["order_id"] == "carried" and row["trading_date"] == second.trading_date
    ]
    assert len(carried) == 1 and carried[0]["status"] == "FILLED"
    assert carried[0]["logical_order_id"] == day2.physical_logical_ids["carried"]


def test_batch_rejects_external_owner_without_account_binding(tmp_path, monkeypatch):
    from oms_test_owner import ContractTestOwner

    from joseph_mini import batch_config

    class UnboundBarOwner(ContractTestOwner):
        owner_id = "unbound-bar"
        features = ("bar", "stepping", "deadline-cancel")
        admitted_gateways = ("NaiveBarGateway",)

    original = batch_config.discover_order_owners
    monkeypatch.setattr(
        batch_config,
        "discover_order_owners",
        lambda: {**original(), "unbound-bar": UnboundBarOwner},
    )
    path = config_path(tmp_path, "unbound-bar")
    with pytest.raises(
        ConfigError, match="joseph batch.*account economics.*unbound-bar.*mini-reference"
    ):
        load_config(path, start="2025-01-02", end="2025-01-03")


def test_planning_port_uses_later_clock_view():
    from datetime import datetime, timedelta

    from joseph_api.execution import LogicalOrder

    from joseph_mini.oms.protocols import PlanningState
    from joseph_mini.trading.day_engine import _ExecutionPlanningPort

    class View:
        def __init__(self, as_of):
            self.as_of = as_of

        def table(self, capability_id):
            return ()

        def snapshot(self, capability_id):
            return {}

    seen = []

    class ViewSplit:
        algo_id = "view-split"
        capabilities = ("index-bars-5m",)
        features = ("split",)
        owner_needs = ("stepping",)

        def on_order(self, order, context):
            seen.append(("decision", context.data.as_of))
            c = order.command
            context.sink.submit(
                joseph_exec.ChildOrder(
                    symbol=c.symbol,
                    side=c.side,
                    offset=c.offset,
                    type=c.type,
                    quantity=1,
                    price=c.price,
                    timing=c.timing,
                    as_of=c.as_of,
                    after=c.after,
                    order_id=f"{c.order_id}:0",
                    logical_order_id=c.order_id,
                )
            )
            context.sink.schedule_wakeup(order.command.as_of + timedelta(minutes=5))

        def on_later(self, order, context):
            seen.append((context.trigger, context.clock, context.data.as_of))

    t0 = datetime(2025, 1, 2, 10, 0)
    t1 = t0 + timedelta(minutes=5)
    port = _ExecutionPlanningPort(joseph_exec.Execution(ViewSplit()))
    port.set_views({t0: View(t0), t1: View(t1)})
    logical = LogicalOrder.model_validate(
        {
            "order_id": "target-2025-01-02-0-0",
            "symbol": "CFFEX.IF2502",
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 2,
            "timing": "next_open",
            "as_of": t0,
            "decision_id": "2025-01-02#0",
            "leg": 0,
        }
    )
    port.plan(logical, trigger="decision", at=t0)
    state = PlanningState(logical.order_id, 2, 0, 2, (), ())
    port.plan(logical, trigger="wakeup", at=t1, state=state)
    assert seen == [("decision", t0), ("wakeup", t1, t1)]


def test_overnight_partial_cancel_and_step_refusal_recorded(monkeypatch):
    from datetime import datetime, timedelta

    from joseph_api.execution import ExecutionReport
    from oms_test_owner import ContractTestOwner
    from test_batch_next_open import engine_bar
    from test_execution_routing import make_recording_engine

    from joseph_mini.oms.protocols import OrderOwnerAction, PhysicalRefusal, StepResult
    from joseph_mini.trading import day_engine

    class Split:
        algo_id = "overnight-refuse"
        capabilities = ()
        features = ("split",)
        owner_needs = ("stepping",)

        def child(self, order, at, name, qty):
            c = order.command
            return joseph_exec.ChildOrder(
                symbol=c.symbol,
                side=c.side,
                offset=c.offset,
                type="MARKET",
                quantity=qty,
                price=None,
                timing=c.timing,
                as_of=at,
                after=c.after,
                order_id=name,
                logical_order_id=c.order_id,
            )

        def on_order(self, order, context):
            if order.command.as_of.hour == 10:
                context.sink.submit(self.child(order, order.command.as_of, "day1-open", 1))
                context.sink.schedule_wakeup(order.command.as_of + timedelta(hours=1))
            else:
                context.sink.submit(self.child(order, order.command.as_of, "carried-partial", 3))
                context.sink.submit(self.child(order, order.command.as_of, "carried-cancel", 2))

        def on_later(self, order, context):
            context.sink.submit(self.child(order, context.clock, "step-refused", 1))

    class Owner(ContractTestOwner):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.window_ends = []
            self.refused_emitted = False
            self.day2_done = False

        def step(self, *, at, marks, window_end=False):
            self.window_ends.append((at.day, window_end))
            if at.day == 2 and at.hour == 11 and not self.refused_emitted:
                self.refused_emitted = True
                base = super().step(at=at, marks=marks, window_end=window_end)
                lid = next(iter(self.logical))
                self.planner.plan(
                    self.logical[lid].order,
                    trigger="wakeup",
                    at=at,
                    state=self._state(lid),
                )
                return replace(base, refused=(PhysicalRefusal("step-refused", "risk refused"),))
            if at.day == 3:
                list(self.session.reports())
                if self.day2_done:
                    return StepResult(snapshot=self.snapshot())
                self.day2_done = True
                self.positions[symbol] = {"long": 2.0, "short": 0.0}
                self.physical["carried-partial"].filled = 1.0
                self.physical["carried-cancel"].terminal = "cancel"
                fill = ExecutionReport(
                    report_id="day2-partial",
                    order_id="carried-partial",
                    kind="fill",
                    gateway_id="NaiveBarGateway",
                    venue_clock=at,
                    trading_day=at.date(),
                    quantity=1,
                    price=100,
                    fee=0,
                )
                cancel = OrderOwnerAction(
                    at.date(), at, "carried-cancel", f"{later.trading_date}#1", "cancel", "cancel"
                )
                return StepResult((cancel,), (), (fill,), self.snapshot())
            return super().step(at=at, marks=marks, window_end=window_end)

    owner_box = []

    def make_owner(name, **kwargs):
        created = Owner(**kwargs, policy={"margin_per_lot": 1}, features=("bar", "stepping"))
        owner_box.append(created)
        return created

    monkeypatch.setattr(day_engine, "open_order_owner", make_owner)
    engine, _ = make_recording_engine(joseph_exec.Execution(Split()))
    symbol = "CFFEX.IF2502"
    first, later, second = (
        engine_bar(2, "10:00", symbol),
        engine_bar(2, "11:00", symbol),
        engine_bar(3, "10:00", symbol),
    )
    day1 = engine.replay_target_day(
        trading_date=first.trading_date,
        opportunities=[
            (symbol, 1, {symbol}, {symbol: first}),
            (symbol, 6, {symbol}, {symbol: later}),
        ],
        contract_bars=[{symbol: first}, {symbol: later}],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    assert all(not flag for day_num, flag in owner_box[0].window_ends if day_num == 2)
    day2 = engine.replay_target_day(
        trading_date=second.trading_date,
        opportunities=[(symbol, 6, {symbol}, {symbol: second})],
        contract_bars=[{symbol: second}],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 3, 15),
        next_open=True,
    )
    assert all(not flag for day_num, flag in owner_box[0].window_ends if day_num == 3)
    day3_bar = engine_bar(4, "15:00", symbol)
    engine.replay_target_day(
        trading_date=day3_bar.trading_date,
        opportunities=[(symbol, 0, {symbol}, {symbol: day3_bar})],
        contract_bars=[{symbol: day3_bar}],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 4, 15),
        next_open=True,
        finalize=True,
    )
    assert any(flag for day_num, flag in owner_box[0].window_ends if day_num == 4)
    day1_orders = {o.order_id: o for o in day1.orders}
    assert day1_orders["step-refused"].status == "REJECTED"
    assert day1_orders["step-refused"].reason == "risk refused"
    day2_orders = {o.order_id: o for o in day2.orders}
    assert (
        day2_orders["carried-partial"].quantity,
        day2_orders["carried-partial"].filled_quantity,
        day2_orders["carried-partial"].status,
        day2_orders["carried-partial"].submitted_at,
    ) == (3.0, 1.0, "PARTIAL", later.timestamp)
    assert (
        day2_orders["carried-cancel"].quantity,
        day2_orders["carried-cancel"].status,
        day2_orders["carried-cancel"].submitted_at,
    ) == (2.0, "CANCELLED", later.timestamp)
    assert (
        day2.physical_logical_ids["carried-partial"] == day1.physical_logical_ids["carried-partial"]
    )
    assert (
        day2.physical_logical_ids["carried-cancel"] == day1.physical_logical_ids["carried-cancel"]
    )
