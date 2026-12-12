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
                    gateway_id="gw-bar",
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
