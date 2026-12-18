import ast
import inspect
from pathlib import Path

import pytest
from cost_stub import Costs

from joseph_mini.oms.guards import owner_plugin_import_violations
from joseph_mini.trading.day_engine import TradingDayEngine

ROOT = Path(__file__).parents[1]
ENGINE = ROOT / "src/joseph_mini/trading/day_engine.py"
FORBIDDEN = {
    "_oms",
    "_held_orders",
    "_known_orders",
    "_cancel_reasons",
    "_reserved_margins",
    "held_orders",
    "known_orders",
    "cancel_reasons",
    "waiting_margins",
}


def engine_violations(source):
    tree = ast.parse(source)
    violations = []

    def visit(node, counting=False):
        if isinstance(node, ast.ClassDef) and node.name == "_CountingSession":
            counting = True
        if isinstance(node, ast.Name) and node.id in FORBIDDEN:
            violations.append(node.id)
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN:
            violations.append(node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and not counting:
            obj = node.func.value
            if (
                isinstance(obj, ast.Name)
                and obj.id in {"_gateway", "session"}
                and node.func.attr in {"submit", "cancel", "reports"}
            ):
                violations.append(node.func.attr)
        for child in ast.iter_child_nodes(node):
            visit(child, counting)

    visit(tree)
    return violations


def host_import_violations(source):
    violations = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "", *(alias.name for alias in node.names)]
        else:
            continue
        if any(
            "reference_owner" in name
            or "MiniReferenceOrderOwner" in name
            or any(part.startswith("joseph_oms_") for part in name.split("."))
            for name in names
        ):
            violations.append(node.lineno)
    return violations


def test_engine_order_state_boundary_and_mutations():
    source = ENGINE.read_text()
    assert not engine_violations(source)
    for name in FORBIDDEN:
        assert engine_violations(source + f"\n{name} = None\n")
        assert engine_violations(source + f"\nengine.{name} = None\n")
    for obj in ("_gateway", "session"):
        for method in ("submit", "cancel", "reports"):
            assert engine_violations(source + f"\n{obj}.{method}()\n")
    engine = TradingDayEngine(
        initial_capital=10000, multiplier=1, margin_rate=0.1, cost_inputs=Costs(multiplier=1)
    )
    assert not FORBIDDEN.intersection(vars(engine))


@pytest.mark.parametrize("relative", ["trading/day_engine.py", "batch.py", "batch_config.py"])
def test_host_import_boundary_and_mutations(relative):
    source = (ROOT / "src/joseph_mini" / relative).read_text()
    assert not host_import_violations(source)
    for mutation in (
        "import reference_owner",
        "from x import MiniReferenceOrderOwner",
        "import joseph_oms_example",
    ):
        assert host_import_violations(source + "\n" + mutation)


def test_owner_import_guard_and_mutations():
    source = (ROOT / "src/joseph_mini/trading/reference_owner.py").read_text()
    assert not owner_plugin_import_violations(source, "joseph_mini.trading")
    for mutation in (
        "import joseph_exec_immediate",
        "import joseph_trading_gw_bar",
        'importlib.import_module("joseph_exec_immediate")',
    ):
        assert owner_plugin_import_violations(source + "\n" + mutation, "joseph_mini.trading")


def test_target_day_signature():
    signature = inspect.signature(TradingDayEngine.replay_target_day)
    expected = {
        "self": inspect.Parameter.empty,
        "trading_date": inspect.Parameter.empty,
        "symbol": None,
        "target_quantity": None,
        "managed_symbols": None,
        "bars": None,
        "opportunities": None,
        "settlement_price": inspect.Parameter.empty,
        "settlement_timestamp": inspect.Parameter.empty,
        "margin_rates": None,
        "finalize": False,
        "next_open": False,
        "contract_bars": None,
        "economic_updates": None,
        "portfolio_transfer": 0.0,
        "funding_timestamp": None,
        "resize_target": None,
    }
    assert list(signature.parameters) == list(expected)
    for name, default in expected.items():
        parameter = signature.parameters[name]
        assert parameter.default == default
        assert parameter.kind == (
            inspect.Parameter.POSITIONAL_OR_KEYWORD
            if name == "self"
            else inspect.Parameter.KEYWORD_ONLY
        )


def test_target_signature_annotations_unchanged():
    import collections.abc
    from collections.abc import Callable, Mapping, Sequence
    from datetime import date, datetime

    from joseph_mini.trading.day_engine import DayResult
    from joseph_mini.trading.models import Bar

    expected = {
        "trading_date": date,
        "symbol": str | None,
        "target_quantity": float | None,
        "managed_symbols": set[str] | None,
        "bars": Sequence[Mapping[str, Bar]] | None,
        "opportunities": Sequence[tuple[str, float, set[str], Mapping[str, Bar]]] | None,
        "settlement_price": float | Mapping[str, float],
        "settlement_timestamp": datetime,
        "margin_rates": Mapping[str, float] | None,
        "finalize": bool,
        "next_open": bool,
        "contract_bars": Sequence[Mapping[str, Bar]] | None,
        "economic_updates": Mapping[datetime, Mapping[str, float]] | None,
        "portfolio_transfer": float,
        "funding_timestamp": datetime | None,
        "resize_target": Callable[[int, str, float, bool, bool], float] | None,
        "return": DayResult,
    }
    assert inspect.get_annotations(TradingDayEngine.replay_target_day) == expected
    assert collections.abc.Callable


class OwnerSpy:
    def __init__(self, owner):
        self.owner = owner
        self.logical = []
        self.physical = []
        self.snapshots = []

    def __getattr__(self, name):
        return getattr(self.owner, name)

    def submit_logical(self, order, **kwargs):
        self.logical.append(order)
        result = self.owner.submit_logical(order, **kwargs)
        self.snapshots.append(self.owner.snapshot())
        return result

    def submit_physical(self, order, **kwargs):
        self.physical.append(order)
        return self.owner.submit_physical(order, **kwargs)


def spy_engine(route=True):
    import joseph_exec
    from gateway_stub import bar_session

    from joseph_mini.oms import open_order_owner
    from joseph_mini.trading.day_engine import _CountingSession, _ExecutionPlanningPort

    costs = Costs(multiplier=1)
    session, feed = bar_session(cost_inputs=costs)
    counter = _CountingSession(session)
    planner = _ExecutionPlanningPort(joseph_exec.open_execution("immediate")) if route else None
    spy = OwnerSpy(open_order_owner("mini-reference", session=counter, planner=planner))
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=costs,
        gateway=counter,
        feed=feed,
        owner=spy,
        route=route,
    )
    return engine, spy


def test_owner_receives_logical_decisions_and_physical_finalization():
    from datetime import date, datetime

    from joseph_api.execution import LogicalOrder, PhysicalOrder
    from test_batch_next_open import engine_bar

    engine, spy = spy_engine()
    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "15:00", symbol)
    engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        symbol=symbol,
        target_quantity=1,
        managed_symbols={symbol},
        bars=[{symbol: bar}],
        settlement_price=100,
        margin_rates={symbol: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        finalize=True,
    )
    assert len(spy.logical) == 1 and isinstance(spy.logical[0], LogicalOrder)
    assert len(spy.physical) == 1 and isinstance(spy.physical[0], PhysicalOrder)
    assert spy.physical[0].order_id.startswith("backtest-finalize-")
    assert spy.physical[0].logical_order_id is None


def test_direct_and_unrouted_orders_are_physical():
    from datetime import date, datetime

    from joseph_api.execution import PhysicalOrder
    from test_batch_next_open import engine_bar

    from joseph_mini.trading.models import Order

    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "10:00", symbol)
    for route in (True, False):
        engine, spy = spy_engine(route=route)
        order = Order(
            order_id="direct",
            timestamp=bar.timestamp,
            symbol=symbol,
            side="BUY",
            offset="OPEN",
            quantity=1,
        )
        engine.replay_day(
            trading_date=date(2025, 1, 2),
            events=[(order, bar)],
            settlement_price=100,
            margin_rates={symbol: 0.1},
            settlement_timestamp=datetime(2025, 1, 2, 15),
        )
        assert not spy.logical
        assert len(spy.physical) == 1 and isinstance(spy.physical[0], PhysicalOrder)
        assert spy.physical[0].logical_order_id is None
    engine, spy = spy_engine(route=False)
    engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        symbol=symbol,
        target_quantity=1,
        managed_symbols={symbol},
        bars=[{symbol: bar}],
        settlement_price=100,
        margin_rates={symbol: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
    )
    assert not spy.logical and len(spy.physical) == 1 and spy.physical[0].logical_order_id is None


def test_release_quantities_during_and_after_next_open():
    from datetime import date, datetime

    from test_batch_next_open import engine_bar

    symbol = "CFFEX.IF2502"
    first = engine_bar(2, "10:00", symbol)
    second = engine_bar(2, "11:00", symbol)
    engine, spy = spy_engine()
    engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        symbol=symbol,
        target_quantity=1,
        managed_symbols={symbol},
        bars=[{symbol: first}],
        contract_bars=[{symbol: second}],
        settlement_price=100,
        margin_rates={symbol: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    before = spy.snapshots[0]
    assert before.positions[0].current_long == 0.0
    assert before.positions[0].estimated_long == 1.0
    assert before.positions[0].current_short == before.positions[0].estimated_short == 0.0
    assert before.margins[0].margin_current == 0.0 < before.margins[0].margin_max
    after = engine.order_owner.snapshot()
    assert after.positions[0].current_long == after.positions[0].estimated_long == 1.0
    assert after.margins[0].margin_current == after.margins[0].margin_max


def test_available_close_excludes_pending_openings():
    from datetime import date, datetime

    from joseph_api.execution import LogicalOrder, PhysicalOrder
    from test_batch_next_open import engine_bar

    symbol = "CFFEX.IF2502"
    engine, spy = spy_engine()
    first = engine_bar(1, "10:00", symbol)
    engine.replay_target_day(
        trading_date=date(2025, 1, 1),
        symbol=symbol,
        target_quantity=4,
        managed_symbols={symbol},
        bars=[{symbol: first}],
        settlement_price=100,
        margin_rates={symbol: 0.1},
        settlement_timestamp=datetime(2025, 1, 1, 15),
    )
    second = engine_bar(2, "10:00", symbol)
    original = spy.submit_logical
    captured = []

    def intercept(order, **kwargs):
        result = original(order, **kwargs)
        opening = LogicalOrder.model_validate(
            {
                "order_id": "pending-open",
                "symbol": symbol,
                "side": "BUY",
                "offset": "OPEN",
                "type": "MARKET",
                "quantity": 2,
                "timing": "next_open",
                "as_of": second.timestamp,
                "decision_id": "2025-01-02#99",
                "leg": 0,
            }
        )
        assert spy.owner.submit_logical(opening, **kwargs).admitted
        snapshot = spy.owner.snapshot()
        assert snapshot.positions[0].current_long == 4
        assert snapshot.positions[0].estimated_long == 3
        close = PhysicalOrder.model_validate(
            {
                "order_id": "backtest-finalize-spoof",
                "symbol": symbol,
                "side": "SELL",
                "offset": "CLOSE",
                "type": "MARKET",
                "quantity": 2,
                "timing": "next_open",
                "as_of": second.timestamp,
                "logical_order_id": None,
            }
        )
        captured.append(spy.owner.submit_physical(close, **kwargs))
        return result

    spy.submit_logical = intercept
    engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        symbol=symbol,
        target_quantity=1,
        managed_symbols={symbol},
        bars=[{symbol: second}],
        settlement_price=100,
        margin_rates={symbol: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    assert len(captured) == 1 and len(captured[0].refused) == 1
    assert "available-to-close" in captured[0].refused[0].reason
    assert "held lots" in captured[0].refused[0].reason


def test_refused_next_open_close_never_submits_dependent_open():
    from datetime import date, datetime

    from test_batch_next_open import engine_bar

    from joseph_mini.oms.protocols import AdmissionResult, PhysicalRefusal

    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    engine, spy = spy_engine()
    first = engine_bar(1, "10:00", old)
    engine.replay_target_day(
        trading_date=date(2025, 1, 1),
        symbol=old,
        target_quantity=1,
        managed_symbols={old},
        bars=[{old: first}],
        settlement_price=100,
        margin_rates={old: 0.1},
        settlement_timestamp=datetime(2025, 1, 1, 15),
    )
    original = spy.submit_logical
    attempted = []

    def refuse_close(order, **kwargs):
        attempted.append(order)
        if order.offset != "OPEN":
            spy.has_open_order = lambda symbol: True
            return AdmissionResult(refused=(PhysicalRefusal(order.order_id, "refused"),))
        return original(order, **kwargs)

    spy.submit_logical = refuse_close
    bars = {symbol: engine_bar(2, "10:00", symbol) for symbol in (old, new)}
    result = engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        opportunities=[(new, 1, {old, new}, bars)],
        settlement_price={old: 100, new: 100},
        margin_rates={old: 0.1, new: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    assert len(attempted) == 1 and attempted[0].offset == "CLOSE"
    assert any(
        item.reason == "not submitted: a closing leg was not placed" for item in result.allocations
    )


def test_unrouted_resting_physical_orders_reserve_margin_and_close_quantity():
    from datetime import date, datetime

    from test_batch_next_open import engine_bar

    symbol = "CFFEX.IF2502"
    engine, spy = spy_engine(route=False)
    first = engine_bar(1, "10:00", symbol)
    second = engine_bar(1, "11:00", symbol)
    observed = []
    original = spy.submit_physical

    def capture(order, **kwargs):
        result = original(order, **kwargs)
        snapshot = spy.owner.snapshot()
        observed.append(
            (
                order,
                snapshot,
                spy.owner.available_to_close(symbol, "SELL", "CLOSE"),
                dict(spy.owner._reserved_margins),
            )
        )
        return result

    spy.submit_physical = capture
    engine.replay_target_day(
        trading_date=date(2025, 1, 1),
        symbol=symbol,
        target_quantity=4,
        managed_symbols={symbol},
        bars=[{symbol: first}],
        contract_bars=[{symbol: second}],
        settlement_price=100,
        margin_rates={symbol: 0.1},
        settlement_timestamp=datetime(2025, 1, 1, 15),
        next_open=True,
    )
    order, snapshot, _, reservations = observed[0]
    assert order.order_id in reservations
    assert snapshot.positions[0].estimated_long == 4
    assert snapshot.margins[0].margin_max > snapshot.margins[0].margin_current
    observed.clear()
    third = engine_bar(2, "10:00", symbol)
    engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        symbol=symbol,
        target_quantity=1,
        managed_symbols={symbol},
        bars=[{symbol: third}],
        settlement_price=100,
        margin_rates={symbol: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    assert observed[0][0].offset == "CLOSE"
    assert observed[0][2] == 1


def test_mini_day_logical_status_cancel_and_step_fills():
    from datetime import datetime

    from joseph_api.execution import ExecutionReport, LogicalOrder
    from test_batch_next_open import engine_bar

    from joseph_mini.oms.vectors import _RecordingSession
    from joseph_mini.trading.accounting import FuturesFillAccounting
    from joseph_mini.trading.day_context import MiniDayContext
    from joseph_mini.trading.ledger import LedgerStore
    from joseph_mini.trading.position import PositionManager
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    symbol = "CFFEX.IF2502"
    at = datetime(2025, 1, 2, 10)
    session = _RecordingSession()
    ledger, positions = LedgerStore(1000, init_timestamp=at), PositionManager()
    context = MiniDayContext(
        at.date(),
        ledger,
        positions,
        FuturesFillAccounting(ledger=ledger, position_manager=positions),
        {symbol: 1},
        {symbol: 0.1},
        Costs(multiplier=1),
        True,
        False,
        True,
    )
    context.latest_bars[symbol] = engine_bar(2, "10:00", symbol)
    owner = MiniReferenceOrderOwner(session=session)
    owner.begin_day(context)

    def submit(oid, quantity):
        order = LogicalOrder.model_validate(
            {
                "order_id": oid,
                "symbol": symbol,
                "side": "BUY",
                "offset": "OPEN",
                "type": "MARKET",
                "quantity": quantity,
                "timing": "next_open",
                "as_of": at,
                "decision_id": "2025-01-02#1",
                "leg": 0,
            }
        )
        return owner.submit_logical(order, marks={symbol: 100}, at=at)

    synchronous = ExecutionReport.model_validate(
        {
            "report_id": "sync-fill",
            "order_id": "sync",
            "kind": "fill",
            "gateway_id": "NaiveBarGateway",
            "venue_clock": at,
            "trading_day": at.date(),
            "price": 100,
            "quantity": 1,
            "fee": 0,
        }
    )
    session.batches.append([synchronous])
    sync_order = LogicalOrder.model_validate(
        {
            "order_id": "sync",
            "symbol": symbol,
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 1,
            "timing": "same_close",
            "as_of": at,
            "decision_id": "2025-01-02#0",
            "leg": 0,
        }
    )
    assert owner.submit_logical(sync_order, marks={symbol: 100}, at=at).admitted
    assert owner.step(at=at, marks={symbol: 100}).fills == (synchronous,)
    assert owner.step(at=at, marks={symbol: 100}).fills == ()
    assert submit("filled", 1).admitted
    assert owner.logical_status("filled").status == "ACCEPTED"
    fill = ExecutionReport.model_validate(
        {
            "report_id": "fill",
            "order_id": "filled",
            "kind": "fill",
            "gateway_id": "NaiveBarGateway",
            "venue_clock": at,
            "trading_day": at.date(),
            "price": 100,
            "quantity": 1,
            "fee": 0,
        }
    )
    session.batches.append([fill])
    assert owner.step(at=at, marks={symbol: 100}).fills == (fill,)
    assert owner.step(at=at, marks={symbol: 100}).fills == ()
    assert owner.logical_status("filled").status == "FILLED"
    assert submit("partial", 2).admitted
    partial = fill.model_copy(update={"report_id": "partial-fill", "order_id": "partial"})
    session.batches.append([partial])
    assert owner.step(at=at, marks={symbol: 100}).fills == (partial,)
    assert owner._reserved_margins["partial"].required_margin == pytest.approx(10)
    partial_snapshot = owner.snapshot()
    assert partial_snapshot.positions[0].estimated_long == pytest.approx(4)
    assert session.cancelled == []
    assert submit("rejected", 1000).refused
    assert owner.logical_status("rejected").status == "REJECTED"
    assert submit("cancelled", 1).admitted
    owner.cancel_order("cancelled", reason="manual", at=at)
    assert session.cancelled == ["cancelled"]
    assert owner._cancel_reasons["cancelled"] == "manual"
    cancel = ExecutionReport.model_validate(
        {
            "report_id": "cancel",
            "order_id": "cancelled",
            "kind": "cancel",
            "gateway_id": "NaiveBarGateway",
            "venue_clock": at,
            "reason": "venue",
        }
    )
    session.batches.append([cancel])
    owner.step(at=at, marks={symbol: 100})
    assert owner.logical_status("cancelled").status == "CANCELLED"
    assert owner.logical_status("cancelled").terminal_reason == "manual"


def test_contract_only_injected_owner_replays_target_day():
    from datetime import date, datetime

    from joseph_api.execution import ExecutionReport, OrderBookSnapshot, PhysicalOrder
    from test_batch_next_open import engine_bar

    from joseph_mini.oms.protocols import AdmissionResult, StepResult

    class ContractOwner:
        owner_id = "contract"
        features = ()
        admitted_gateways = ()

        def __init__(self):
            self.calls = set()
            self.order = None

        def submit_logical(self, order, *, marks, at):
            self.calls.add("submit_logical")
            self.order = PhysicalOrder.model_validate(
                {
                    **order.model_dump(exclude={"decision_id", "leg"}),
                    "logical_order_id": order.order_id,
                }
            )
            return AdmissionResult(admitted=(self.order,))

        def submit_physical(self, order, *, marks, at):
            raise AssertionError("unexpected physical submission")

        def cancel_order(self, order_id, *, reason, at):
            raise AssertionError("unexpected cancellation")

        def step(self, *, at, marks, window_end=False):
            self.calls.add("step")
            if self.order is None:
                return StepResult()
            order, self.order = self.order, None
            return StepResult(
                fills=(
                    ExecutionReport.model_validate(
                        {
                            "report_id": "fill-1",
                            "order_id": order.order_id,
                            "kind": "fill",
                            "gateway_id": "NaiveBarGateway",
                            "venue_clock": at,
                            "trading_day": at.date(),
                            "price": 100,
                            "quantity": order.quantity,
                            "fee": order.quantity * 0.1,
                        }
                    ),
                )
            )

        def snapshot(self):
            self.calls.add("snapshot")
            return OrderBookSnapshot()

        def logical_status(self, logical_order_id):
            raise AssertionError("unexpected status")

        def has_open_order(self, symbol):
            self.calls.add("has_open_order")
            return False

        def checkpoint(self):
            self.calls.add("checkpoint")

        def restore(self, checkpoint):
            pass

    owner = ContractOwner()
    engine = TradingDayEngine(
        initial_capital=100,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1, fixed_per_lot=0.1),
        owner=owner,
    )
    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "10:00", symbol)
    resized = []

    def resize(index, symbol, quantity, active, pending):
        resized.append((index, symbol, quantity, active, pending))
        return 20

    result = engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        symbol=symbol,
        target_quantity=100,
        managed_symbols={symbol},
        bars=[{symbol: bar}],
        settlement_price=100,
        margin_rates={symbol: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        resize_target=resize,
    )
    assert owner.calls >= {"submit_logical", "step", "snapshot", "has_open_order", "checkpoint"}
    assert resized == [(0, symbol, 100, False, False)]
    assert result.allocations[0].admitted_quantity == pytest.approx(100 / 10.1)
    assert len(result.fills) == 1 and result.fills[0].fill_quantity == pytest.approx(100 / 10.1)
    assert result.positions[0].quantity == pytest.approx(100 / 10.1)
    assert result.capital == pytest.approx(100 - 10 / 10.1)


def test_gateway_rejected_close_suppresses_open():
    from datetime import date, datetime

    from joseph_api.execution import ExecutionReport
    from test_batch_next_open import engine_bar

    engine, spy = spy_engine()
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    first = engine_bar(1, "10:00", old)
    engine.replay_target_day(
        trading_date=date(2025, 1, 1),
        symbol=old,
        target_quantity=1,
        managed_symbols={old},
        bars=[{old: first}],
        settlement_price=100,
        margin_rates={old: 0.1},
        settlement_timestamp=datetime(2025, 1, 1, 15),
    )
    counter = spy.owner.session
    original_submit, original_reports = counter.submit, counter.reports
    queued, submissions, admissions = [], [], []

    def submit(command):
        submissions.append(command)
        if command.offset != "OPEN":
            queued.append(
                ExecutionReport.model_validate(
                    {
                        "report_id": "rejected-close",
                        "order_id": command.order_id,
                        "kind": "reject",
                        "gateway_id": "NaiveBarGateway",
                        "venue_clock": command.as_of,
                        "reason": "venue rejected",
                    }
                )
            )
        else:
            original_submit(command)

    def reports():
        yield from original_reports()
        while queued:
            yield queued.pop(0)

    counter.submit, counter.reports = submit, reports
    original_logical = spy.submit_logical

    def capture(order, **kwargs):
        result = original_logical(order, **kwargs)
        admissions.append(result)
        return result

    spy.submit_logical = capture
    bars = {symbol: engine_bar(2, "10:00", symbol) for symbol in (old, new)}
    result = engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        opportunities=[(new, 1, {old, new}, bars)],
        settlement_price={old: 100, new: 100},
        margin_rates={old: 0.1, new: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    assert len(submissions) == 1 and submissions[0].offset == "CLOSE"
    assert not admissions[0].admitted and admissions[0].refused[0].reason == "venue rejected"
    assert any(
        a.reason == "not submitted: a closing leg was not placed" for a in result.allocations
    )


def test_next_open_dependency_uses_planned_physical_id():
    from datetime import date, datetime

    from test_batch_next_open import engine_bar

    engine, spy = spy_engine()
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    first = engine_bar(1, "10:00", old)
    engine.replay_target_day(
        trading_date=date(2025, 1, 1),
        symbol=old,
        target_quantity=1,
        managed_symbols={old},
        bars=[{old: first}],
        settlement_price=100,
        margin_rates={old: 0.1},
        settlement_timestamp=datetime(2025, 1, 1, 15),
    )
    planner = spy.owner.planner
    planner.features = ()
    original_plan = planner.plan

    def plan(order, **kwargs):
        result = original_plan(order, **kwargs)
        if order.offset != "OPEN":
            from dataclasses import replace

            return replace(
                result,
                orders=tuple(
                    item.model_copy(update={"order_id": "renamed-close"}) for item in result.orders
                ),
            )
        return result

    planner.plan = plan
    bars = {symbol: engine_bar(2, "10:00", symbol) for symbol in (old, new)}
    engine.replay_target_day(
        trading_date=date(2025, 1, 2),
        opportunities=[(new, 1, {old, new}, bars)],
        settlement_price={old: 100, new: 100},
        margin_rates={old: 0.1, new: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=True,
    )
    assert spy.logical[-1].after == ("renamed-close",)


@pytest.mark.parametrize("vanish", [False, True])
def test_contract_owner_carries_overnight_open_and_full_close(vanish):
    from datetime import date, datetime

    from joseph_api.execution import ExecutionReport, OrderBookSnapshot, PhysicalOrder
    from test_batch_next_open import engine_bar

    from joseph_mini.oms.protocols import AdmissionResult, StepResult

    class ContractOwner:
        owner_id = "contract"
        features = ()
        admitted_gateways = ()

        def __init__(self):
            self.pending = None
            self.quantity = 0.0

        def submit_logical(self, order, *, marks, at):
            self.pending = PhysicalOrder.model_validate(
                {
                    **order.model_dump(exclude={"decision_id", "leg"}),
                    "logical_order_id": order.order_id,
                }
            )
            return AdmissionResult(admitted=(self.pending,))

        def submit_physical(self, order, *, marks, at):
            raise AssertionError("unexpected physical order")

        def cancel_order(self, order_id, *, reason, at):
            raise AssertionError("unexpected cancellation")

        def step(self, *, at, marks, window_end=False):
            if self.pending is None or at.date() <= self.pending.as_of.date():
                return StepResult()
            order, self.pending = self.pending, None
            self.quantity += order.quantity * (1 if order.offset == "OPEN" else -1)
            return StepResult(
                fills=(
                    ExecutionReport.model_validate(
                        {
                            "report_id": "fill-" + order.order_id,
                            "order_id": order.order_id,
                            "kind": "fill",
                            "gateway_id": "NaiveBarGateway",
                            "venue_clock": at,
                            "trading_day": at.date(),
                            "price": 100,
                            "quantity": order.quantity,
                            "fee": 0.1,
                        }
                    ),
                )
            )

        def snapshot(self):
            rows = (
                []
                if vanish and self.quantity == 0
                else [
                    {
                        "symbol": symbol,
                        "current_long": self.quantity,
                        "current_short": 0,
                        "estimated_long": self.quantity,
                        "estimated_short": 0,
                    }
                ]
            )
            return OrderBookSnapshot.model_validate({"positions": rows})

        def logical_status(self, logical_order_id):
            raise AssertionError("unexpected status")

        def has_open_order(self, symbol):
            return self.pending is not None

        def checkpoint(self):
            return (self.pending, self.quantity)

        def restore(self, checkpoint):
            self.pending, self.quantity = checkpoint

    symbol = "CFFEX.IF2502"
    owner = ContractOwner()
    engine = TradingDayEngine(
        initial_capital=100,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1, fixed_per_lot=0.1),
        owner=owner,
    )

    def replay(day, target):
        bar = engine_bar(day, "10:00", symbol)
        return engine.replay_target_day(
            trading_date=date(2025, 1, day),
            symbol=symbol,
            target_quantity=target,
            managed_symbols={symbol},
            bars=[{symbol: bar}],
            settlement_price=100,
            margin_rates={symbol: 0.1},
            settlement_timestamp=datetime(2025, 1, day, 15),
            next_open=True,
        )

    day1 = replay(1, 1)
    assert not day1.fills and owner.pending is not None
    day2 = replay(2, 0)
    assert len(day2.fills) == 1 and day2.fills[0].offset == "OPEN"
    assert day2.positions[0].quantity == 1 and day2.capital == pytest.approx(99.9)
    assert owner.pending is not None and owner.pending.offset == "CLOSE"
    day3 = replay(3, 0)
    assert len(day3.fills) == 1 and day3.fills[0].offset == "CLOSE"
    assert not day3.positions and day3.capital == pytest.approx(99.8)


def test_gateway_rejected_forced_finalization_raises():
    from datetime import date, datetime

    from joseph_api.execution import ExecutionReport
    from test_batch_next_open import engine_bar

    engine, spy = spy_engine()
    counter = spy.owner.session
    submit, reports = counter.submit, counter.reports
    queued = []

    def reject_final(command):
        if command.order_id.startswith("backtest-finalize-"):
            queued.append(
                ExecutionReport.model_validate(
                    {
                        "report_id": "forced-rejected",
                        "order_id": command.order_id,
                        "kind": "reject",
                        "gateway_id": "NaiveBarGateway",
                        "venue_clock": command.as_of,
                        "reason": "rejected",
                    }
                )
            )
        else:
            submit(command)

    def drain():
        yield from reports()
        while queued:
            yield queued.pop(0)

    counter.submit, counter.reports = reject_final, drain
    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "15:00", symbol)
    with pytest.raises(ValueError, match="forced close returned no fill for CFFEX.IF2502"):
        engine.replay_target_day(
            trading_date=date(2025, 1, 2),
            symbol=symbol,
            target_quantity=1,
            managed_symbols={symbol},
            bars=[{symbol: bar}],
            settlement_price=100,
            margin_rates={symbol: 0.1},
            settlement_timestamp=datetime(2025, 1, 2, 15),
            finalize=True,
        )


@pytest.mark.parametrize("description", ["present", "absent", "none", "single-ambiguous"])
def test_contract_owner_carries_multi_symbol_fill_batch(description):
    from datetime import date, datetime

    from joseph_api.execution import ExecutionReport, OrderBookSnapshot, PhysicalOrder
    from test_batch_next_open import engine_bar

    from joseph_mini.oms.protocols import AdmissionResult, StepResult

    class ContractOwner:
        owner_id = "contract"
        features = ()
        admitted_gateways = ()

        def __init__(self):
            self.pending = []
            self.positions = {}
            self.orders = {}

        def submit_logical(self, order, *, marks, at):
            physical = PhysicalOrder.model_validate(
                {
                    **order.model_dump(exclude={"decision_id", "leg"}),
                    "logical_order_id": order.order_id,
                }
            )
            self.pending.append(physical)
            self.orders[physical.order_id] = physical
            return AdmissionResult(admitted=(physical,))

        def submit_physical(self, order, *, marks, at):
            raise AssertionError("unexpected submission")

        def cancel_order(self, order_id, *, reason, at):
            raise AssertionError("unexpected cancellation")

        def step(self, *, at, marks, window_end=False):
            if not self.pending or at.date() <= self.pending[0].as_of.date():
                return StepResult()
            pending, self.pending = self.pending, []
            result = []
            self.positions.update((order.symbol, order.quantity) for order in pending)
            for order in reversed(pending):
                quantities = (1, 1) if order.quantity == 2 else (1,)
                for index, quantity in enumerate(quantities):
                    result.append(
                        ExecutionReport.model_validate(
                            {
                                "report_id": f"fill-{order.order_id}-{index}",
                                "order_id": order.order_id,
                                "kind": "fill",
                                "gateway_id": "NaiveBarGateway",
                                "venue_clock": at,
                                "trading_day": at.date(),
                                "price": 101 + index if order.quantity == 2 else 100,
                                "quantity": quantity,
                                "fee": (0.2, 0.3)[index] if order.quantity == 2 else 0.1,
                            }
                        )
                    )
            if description == "single-ambiguous":
                result = result[:1]
            return StepResult(fills=tuple(result))

        def snapshot(self):
            return OrderBookSnapshot.model_validate(
                {
                    "positions": [
                        {
                            "symbol": symbol,
                            "current_long": quantity,
                            "current_short": 0,
                            "estimated_long": quantity,
                            "estimated_short": 0,
                        }
                        for symbol, quantity in self.positions.items()
                    ]
                }
            )

        def logical_status(self, logical_order_id):
            raise AssertionError("unexpected status")

        def has_open_order(self, symbol):
            return any(order.symbol == symbol for order in self.pending)

        def checkpoint(self):
            return list(self.pending), dict(self.positions)

        def restore(self, checkpoint):
            self.pending, self.positions = checkpoint

    symbols = ("CFFEX.IF2502", "CFFEX.IH2502")
    owner = ContractOwner()
    if description not in ("absent", "single-ambiguous"):

        def describe_order(order_id):
            if description == "none":
                return None
            order = owner.orders[order_id]
            return order.symbol, order.side, order.offset

        owner.describe_order = describe_order
    engine = TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1, fixed_per_lot=0.1),
        owner=owner,
    )
    bars = {symbol: engine_bar(1, "10:00", symbol) for symbol in symbols}
    common = {
        "settlement_price": dict.fromkeys(symbols, 100),
        "margin_rates": dict.fromkeys(symbols, 0.1),
        "next_open": True,
    }
    day1 = engine.replay_target_day(
        trading_date=date(2025, 1, 1),
        opportunities=[
            (symbol, quantity, {symbol}, bars) for symbol, quantity in zip(symbols, (1, 2))
        ],
        settlement_timestamp=datetime(2025, 1, 1, 15),
        **common,
    )
    assert not day1.fills and len(owner.pending) == 2
    bars = {symbol: engine_bar(2, "10:00", symbol) for symbol in symbols}

    def replay_day2():
        return engine.replay_target_day(
            trading_date=date(2025, 1, 2),
            opportunities=[
                (symbol, quantity, {symbol}, bars) for symbol, quantity in zip(symbols, (1, 2))
            ],
            settlement_timestamp=datetime(2025, 1, 2, 15),
            **common,
        )

    if description != "present":
        with pytest.raises(
            ValueError, match="cannot attribute carried fill without owner.describe_order"
        ):
            replay_day2()
        return
    day2 = replay_day2()
    assert [(f.symbol, f.fill_quantity, f.fill_price, f.fee) for f in day2.fills] == [
        (symbols[1], 1, 101, 0.2),
        (symbols[1], 1, 102, 0.3),
        (symbols[0], 1, 100, 0.1),
    ]
    assert {(p.symbol, p.quantity) for p in day2.positions} == set(zip(symbols, (1, 2)))
    assert day2.capital == pytest.approx(996.4)


def test_contract_owner_rejects_mixed_known_and_carried_fill_batch(monkeypatch):
    from datetime import date, datetime

    from joseph_api.execution import ExecutionReport, OrderBookSnapshot
    from test_batch_next_open import engine_bar

    from joseph_mini.oms.protocols import AdmissionResult, StepResult
    from joseph_mini.trading.accounting import FuturesFillAccounting
    from joseph_mini.trading.models import Order

    class ContractOwner:
        owner_id = "contract"
        features = ()
        admitted_gateways = ()

        def __init__(self):
            self.order = None

        def submit_logical(self, order, *, marks, at):
            raise AssertionError("unexpected logical order")

        def submit_physical(self, order, *, marks, at):
            self.order = order
            return AdmissionResult(admitted=(order,))

        def cancel_order(self, order_id, *, reason, at):
            raise AssertionError("unexpected cancellation")

        def step(self, *, at, marks, window_end=False):
            if self.order is None:
                return StepResult()
            return StepResult(
                fills=tuple(
                    ExecutionReport.model_validate(
                        {
                            "report_id": report_id,
                            "order_id": order_id,
                            "kind": "fill",
                            "gateway_id": "NaiveBarGateway",
                            "venue_clock": at,
                            "trading_day": at.date(),
                            "price": 100,
                            "quantity": quantity,
                            "fee": 0,
                        }
                    )
                    for report_id, order_id, quantity in (
                        ("known-open", self.order.order_id, 2),
                        ("carried-close", "overnight-close", 1),
                    )
                )
            )

        def snapshot(self):
            return OrderBookSnapshot.model_validate(
                {
                    "positions": [
                        {
                            "symbol": symbol,
                            "current_long": 1,
                            "current_short": 0,
                            "estimated_long": 1,
                            "estimated_short": 0,
                        }
                    ]
                }
            )

        def logical_status(self, logical_order_id):
            raise AssertionError("unexpected status")

        def has_open_order(self, symbol):
            return False

        def checkpoint(self):
            return self.order

        def restore(self, checkpoint):
            self.order = checkpoint

    symbol = "CFFEX.IF2502"
    owner = ContractOwner()
    applied = []
    apply = FuturesFillAccounting.apply

    def capture(self, fill, **kwargs):
        applied.append(fill)
        return apply(self, fill, **kwargs)

    monkeypatch.setattr(FuturesFillAccounting, "apply", capture)
    engine = TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        owner=owner,
    )
    bar = engine_bar(2, "10:00", symbol)
    order = Order(
        order_id="known",
        timestamp=bar.timestamp,
        symbol=symbol,
        side="BUY",
        offset="OPEN",
        quantity=2,
    )
    with pytest.raises(
        ValueError, match="cannot attribute carried fill without owner.describe_order"
    ):
        engine.replay_day(
            trading_date=date(2025, 1, 2),
            events=[(order, bar)],
            settlement_price=100,
            margin_rates={symbol: 0.1},
            settlement_timestamp=datetime(2025, 1, 2, 15),
        )
    assert not applied


@pytest.mark.parametrize(
    "case",
    [
        "oversize",
        "wrong-parent",
        "duplicate",
        "split",
        "altered",
        "renamed",
        "deadline",
        "cash_budget",
        "funding_order_ids",
    ],
)
def test_logical_batch_preflight_refuses_all_before_gateway(case):
    from datetime import datetime

    from joseph_api.execution import LogicalOrder, PhysicalOrder
    from test_batch_next_open import engine_bar

    from joseph_mini.oms.protocols import PlanResult
    from joseph_mini.oms.vectors import _RecordingSession
    from joseph_mini.trading.accounting import FuturesFillAccounting
    from joseph_mini.trading.day_context import MiniDayContext
    from joseph_mini.trading.ledger import LedgerStore
    from joseph_mini.trading.position import PositionManager
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    symbol, at = "CFFEX.IF2502", datetime(2025, 1, 2, 10)
    order = LogicalOrder.model_validate(
        {
            "order_id": "logical",
            "symbol": symbol,
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 2,
            "timing": "next_open",
            "as_of": at,
            "decision_id": "2025-01-02#0",
            "leg": 0,
        }
    )
    child = PhysicalOrder.model_validate(
        {
            **order.model_dump(exclude={"decision_id", "leg"}),
            "order_id": "child",
            "quantity": 1,
            "logical_order_id": "logical",
        }
    )
    second = child.model_copy(update={"order_id": "other"})
    if case == "oversize":
        second = second.model_copy(update={"quantity": 2})
    elif case == "wrong-parent":
        second = second.model_copy(update={"logical_order_id": "wrong"})
    elif case == "duplicate":
        second = second.model_copy(update={"order_id": "child"})
    elif case in ("altered", "renamed", "deadline"):
        child = child.model_copy(update={"order_id": "logical", "quantity": 2})
        updates = {
            "altered": {"side": "SELL"},
            "renamed": {"order_id": "renamed"},
            "deadline": {"deadline": at},
        }
        child = child.model_copy(update=updates[case])

    amount = case in ("cash_budget", "funding_order_ids")
    if amount:
        child = PhysicalOrder.model_validate(
            {
                **child.model_dump(exclude={"quantity"}),
                case: 100 if case == "cash_budget" else ("funding",),
            }
        )
    single = amount or case in ("altered", "renamed", "deadline")

    class Planner:
        features = ("single-physical",) if single else ()

        def plan(self, *args, **kwargs):
            return PlanResult((child,) if single else (child, second))

    session = _RecordingSession()
    ledger, positions = LedgerStore(1000, init_timestamp=at), PositionManager()
    context = MiniDayContext(
        at.date(),
        ledger,
        positions,
        FuturesFillAccounting(ledger=ledger, position_manager=positions),
        {symbol: 1},
        {symbol: 0.1},
        Costs(multiplier=1),
        True,
        False,
        True,
    )
    context.latest_bars[symbol] = engine_bar(2, "10:00", symbol)
    owner = MiniReferenceOrderOwner(session=session, planner=Planner())
    owner.begin_day(context)
    result = owner.submit_logical(order, marks={symbol: 100}, at=at)
    assert not result.admitted and len(result.refused) == (1 if single else 2)
    assert not session.submitted
    if amount:
        assert result.refused[0].reason == "fixed quantity required"
        assert owner.logical_status(order.order_id).status == "REJECTED"
    if case == "deadline":
        assert result.refused[0].reason == "deadline-cancel is unsupported"
    assert owner.logical_status(order.order_id).terminal_reason == result.refused[0].reason


@pytest.mark.parametrize("case", ["multiple", "renamed"])
def test_legacy_execution_rejects_invalid_children(case):
    from datetime import datetime

    import joseph_exec
    from joseph_api.execution import LogicalOrder

    from joseph_mini.trading.day_engine import _ExecutionPlanningPort

    class Legacy:
        def execute(self, planned, *, data, submit):
            if case == "renamed":
                submit(planned.command.model_copy(update={"order_id": "altered"}))
            else:
                submit(planned.command)
                submit(planned.command)

    at = datetime(2025, 1, 2, 10)
    order = LogicalOrder.model_validate(
        {
            "order_id": "logical",
            "symbol": "CFFEX.IF2502",
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 1,
            "timing": "same_close",
            "as_of": at,
            "decision_id": "2025-01-02#0",
            "leg": 0,
        }
    )
    with pytest.raises(joseph_exec.ExecutionRefused):
        _ExecutionPlanningPort(Legacy()).plan(order, trigger="decision", at=at)


@pytest.mark.parametrize("case", ["fee", "finalize", "retry"])
def test_contract_owner_failure_safety(case):
    from datetime import date, datetime

    from joseph_api.execution import ExecutionReport, OrderBookSnapshot, PhysicalOrder
    from test_batch_next_open import engine_bar

    from joseph_mini.oms.protocols import AdmissionResult, StepResult
    from joseph_mini.trading.models import Order

    class ContractOwner:
        def __init__(self):
            self.pending = None
            self.submissions = 0

        def checkpoint(self):
            return self.pending, self.submissions

        def restore(self, state):
            self.pending, self.submissions = state

        def snapshot(self):
            return OrderBookSnapshot()

        def has_open_order(self, symbol):
            return False

        def submit_logical(self, order, *, marks, at):
            return self.submit_physical(
                PhysicalOrder.model_validate(
                    {
                        **order.model_dump(exclude={"decision_id", "leg"}),
                        "logical_order_id": order.order_id,
                    }
                ),
                marks=marks,
                at=at,
            )

        def submit_physical(self, order, *, marks, at):
            self.pending = order
            self.submissions += 1
            return AdmissionResult(admitted=(order,))

        def step(self, *, at, marks, window_end=False):
            if self.pending is None or (case == "finalize" and self.pending.offset == "CLOSE"):
                return StepResult()
            order, self.pending = self.pending, None
            if case == "retry":
                raise ValueError("external failure")
            report = ExecutionReport.model_validate(
                {
                    "report_id": "fill",
                    "order_id": order.order_id,
                    "kind": "fill",
                    "gateway_id": "NaiveBarGateway",
                    "venue_clock": at,
                    "trading_day": at.date(),
                    "price": 100,
                    "quantity": order.quantity,
                    "fee": None if case == "fee" else 0.0,
                }
            )
            return StepResult(fills=(report,))

    symbol = "CFFEX.IF2502"
    owner = ContractOwner()
    engine = TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        owner=owner,
    )
    bar = engine_bar(2, "15:00", symbol)
    common = {
        "trading_date": date(2025, 1, 2),
        "settlement_price": 100,
        "margin_rates": {symbol: 0.1},
        "settlement_timestamp": datetime(2025, 1, 2, 15),
    }
    if case == "finalize":
        with pytest.raises(ValueError, match="forced close returned no fill"):
            engine.replay_target_day(
                symbol=symbol,
                target_quantity=1,
                managed_symbols={symbol},
                bars=[{symbol: bar}],
                finalize=True,
                **common,
            )
    else:
        order = Order(
            order_id="direct",
            timestamp=bar.timestamp,
            symbol=symbol,
            side="BUY",
            offset="OPEN",
            quantity=1,
        )
        with pytest.raises(
            ValueError, match="fill fee is required" if case == "fee" else "external failure"
        ):
            engine.replay_day(events=[(order, bar)], **common)
        assert owner.pending is None and owner.submissions == 0
        if case == "retry":
            with pytest.raises(ValueError, match="open a new engine"):
                engine.replay_day(events=[(order, bar)], **common)


@pytest.mark.parametrize("mini_day", [False, True])
def test_physical_deadline_refused_before_submission(mini_day):
    from datetime import datetime

    from joseph_api.execution import PhysicalOrder

    from joseph_mini.oms.vectors import _RecordingSession
    from joseph_mini.trading.accounting import FuturesFillAccounting
    from joseph_mini.trading.day_context import MiniDayContext
    from joseph_mini.trading.ledger import LedgerStore
    from joseph_mini.trading.position import PositionManager
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    symbol, at = "CFFEX.IF2502", datetime(2025, 1, 2, 10)
    order = PhysicalOrder.model_validate(
        {
            "order_id": "deadline",
            "symbol": symbol,
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 1,
            "timing": "next_open",
            "as_of": at,
            "deadline": at,
        }
    )
    session = _RecordingSession()
    owner = MiniReferenceOrderOwner(session=session)
    if mini_day:
        ledger, positions = LedgerStore(1000, init_timestamp=at), PositionManager()
        owner.begin_day(
            MiniDayContext(
                at.date(),
                ledger,
                positions,
                FuturesFillAccounting(ledger=ledger, position_manager=positions),
                {symbol: 1},
                {symbol: 0.1},
                Costs(multiplier=1),
                True,
                False,
                True,
            )
        )
    result = owner.submit_physical(order, marks={symbol: 100}, at=at)
    assert not result.admitted
    assert [(r.order_id, r.reason) for r in result.refused] == [
        ("deadline", "deadline-cancel is unsupported")
    ]
    assert not session.submitted


def test_standalone_deadline_preflight_refuses_entire_batch():
    from datetime import datetime

    from joseph_api.execution import PhysicalOrder

    from joseph_mini.oms.vectors import _RecordingSession
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    at = datetime(2025, 1, 2, 10)
    order = PhysicalOrder.model_validate(
        {
            "order_id": "first",
            "symbol": "CFFEX.IF2502",
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 1,
            "timing": "next_open",
            "as_of": at,
        }
    )
    deadline_order = order.model_copy(update={"order_id": "second", "deadline": at})
    session = _RecordingSession()
    owner = MiniReferenceOrderOwner(session=session)
    result = owner._admit((order, deadline_order))
    assert not result.admitted
    assert [(r.order_id, r.reason) for r in result.refused] == [
        ("first", "deadline-cancel is unsupported"),
        ("second", "deadline-cancel is unsupported"),
    ]
    assert not session.submitted
