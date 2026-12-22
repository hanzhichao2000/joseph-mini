from datetime import datetime

from cost_stub import Costs
from gateway_stub import gateway_engine
from test_batch_next_open import engine_bar


class CountingExecution:
    def __init__(self):
        self.orders = []

    def execute(self, order, *, data, submit):
        self.orders.append((order, data))
        submit(order.command)


def test_target_order_is_routed_through_execution():
    execution = CountingExecution()
    engine = gateway_engine(
        initial_capital=100,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        execution=execution,
    )
    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "10:00", symbol)
    engine.replay_target_day(
        trading_date=bar.trading_date,
        opportunities=[(symbol, 1, {symbol}, {symbol: bar})],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
    )
    assert len(execution.orders) == 1
    order, data = execution.orders[0]
    assert order.decision_id == "2025-01-02#0"
    assert order.leg == 0
    assert not hasattr(order.command, "timing")
    assert data is None


class RecordingGateway:
    def __init__(self, session):
        self.session = session
        self.commands = []

    def submit(self, command):
        self.commands.append(command)
        self.session.submit(command)

    def __getattr__(self, name):
        return getattr(self.session, name)


def make_recording_engine(execution, **settings):
    from gateway_stub import bar_session

    from joseph_mini.trading.day_engine import TradingDayEngine

    costs = Costs(multiplier=1)
    session, feed = bar_session(cost_inputs=costs, **settings)
    gateway = RecordingGateway(session)
    engine = TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=1,
        cost_inputs=costs,
        gateway=gateway,
        feed=feed,
        execution=execution,
    )
    return engine, gateway


def replay_target(engine, day, symbol, quantity, bars, *, next_open=False, finalize=False):
    return engine.replay_target_day(
        trading_date=datetime(2025, 1, day).date(),
        opportunities=[(symbol, quantity, set(bars), bars)],
        settlement_price=dict.fromkeys(bars, 100),
        margin_rates=dict.fromkeys(bars, 1),
        settlement_timestamp=datetime(2025, 1, day, 15),
        next_open=next_open,
        finalize=finalize,
    )


import pytest


@pytest.mark.parametrize("next_open", [False, True])
def test_roll_commands_preserve_intent_and_dependencies(next_open):
    execution = CountingExecution()
    engine, gateway = make_recording_engine(
        execution, fill_timing="next_open" if next_open else "same_close"
    )
    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    first = engine_bar(1, "10:00", old)
    if next_open:
        engine.replay_target_day(
            trading_date=first.trading_date,
            opportunities=[
                (old, 1, {old}, {old: first}),
                (old, 1, {old}, {old: engine_bar(1, "11:00", old)}),
            ],
            settlement_price={old: 100},
            margin_rates={old: 1},
            settlement_timestamp=datetime(2025, 1, 1, 15),
            next_open=True,
        )
    else:
        replay_target(engine, 1, old, 1, {old: first})
    gateway.commands.clear()
    execution.orders.clear()
    bars = {s: engine_bar(2, "10:00", s) for s in (old, new)}
    replay_target(engine, 2, new, 1, bars, next_open=next_open)
    assert len(execution.orders) == len(gateway.commands) == 2
    planned = [item[0] for item in execution.orders]
    assert [(p.decision_id, p.leg) for p in planned] == [("2025-01-02#0", 0), ("2025-01-02#0", 1)]
    assert [p.command for p in planned] == gateway.commands
    close, opening = gateway.commands
    assert close.order_id == "target-2025-01-02-0-0"
    assert opening.order_id == "target-2025-01-02-0-1"
    assert not hasattr(close, "timing") and not hasattr(opening, "timing")
    assert opening.after == ((close.order_id,) if next_open else ())


def test_decision_views_are_isolated_between_engines():
    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "10:00", symbol)
    first, second = CountingExecution(), CountingExecution()
    engine_a, _ = make_recording_engine(first)
    engine_b, _ = make_recording_engine(second)
    view_a, view_b = object(), object()
    engine_a.set_decision_views({bar.timestamp: view_a})
    engine_b.set_decision_views({bar.timestamp: view_b})
    replay_target(engine_a, 2, symbol, 1, {symbol: bar})
    replay_target(engine_b, 2, symbol, 1, {symbol: bar})
    assert first.orders[0][1] is view_a
    assert second.orders[0][1] is view_b


def test_planning_selects_view_at_order_time_not_planning_time():
    from joseph_api.execution import LogicalOrder

    from joseph_mini.trading.day_engine import _ExecutionPlanningPort

    execution = CountingExecution()
    planner = _ExecutionPlanningPort(execution)
    order_time = datetime(2025, 1, 2, 10)
    planning_time = datetime(2025, 1, 2, 11)
    order_view, planning_view = object(), object()
    planner.set_views({order_time: order_view, planning_time: planning_view})
    order = LogicalOrder.model_validate(
        {
            "order_id": "view-test",
            "symbol": "CFFEX.IF2502",
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 1,
            "price": None,
            "as_of": order_time,
            "decision_id": "2025-01-02#0",
            "leg": 0,
        }
    )
    planner.plan(order, trigger="decision", at=planning_time)
    assert execution.orders[0][1] is order_view


def test_missing_decision_view_fails_before_submission():
    import joseph_exec
    from joseph_exec_immediate import Immediate

    class Probe(Immediate):
        def on_order(self, order, context):
            context.data.rows("example-bars")
            super().on_order(order, context)

    engine, gateway = make_recording_engine(joseph_exec.Execution(Probe()))
    symbol = "CFFEX.IF2502"
    with pytest.raises(joseph_exec.ExecutionError, match="no bounded as-of view on this path"):
        replay_target(engine, 2, symbol, 1, {symbol: engine_bar(2, "10:00", symbol)})
    assert not gateway.commands


def test_margin_rejection_never_reaches_gateway(monkeypatch):
    from joseph_mini.experimental.hard_risk import MarginCheckResult, SimpleMarginChecker

    monkeypatch.setattr(
        SimpleMarginChecker,
        "check_margin",
        lambda *args: MarginCheckResult(False, 1, 0, "rejected"),
    )
    execution = CountingExecution()
    engine, gateway = make_recording_engine(execution)
    symbol = "CFFEX.IF2502"
    result = replay_target(engine, 2, symbol, 1, {symbol: engine_bar(2, "10:00", symbol)})
    assert len(execution.orders) == 1
    assert not gateway.commands
    assert result.orders[0].status == "REJECTED"


def test_window_end_retains_position_without_execution():
    execution = CountingExecution()
    engine, gateway = make_recording_engine(execution)
    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "15:00", symbol)
    result = replay_target(engine, 2, symbol, 1, {symbol: bar}, finalize=True)
    assert len(execution.orders) == 1
    assert len(gateway.commands) == 1
    assert result.positions[0].quantity == 1
    assert not any(
        command.order_id.startswith("backtest-finalize-") for command in gateway.commands
    )


def test_skipped_close_does_not_send_open_to_algorithm():
    from datetime import date

    from gateway_stub import gateway_replay

    from joseph_mini.trading.models import Fill
    from joseph_mini.trading.position import PositionManager

    old, new = "CFFEX.IF2502", "CFFEX.IH2502"
    held = PositionManager()
    held.update(
        Fill(
            timestamp=datetime(2025, 1, 1, 11),
            symbol=old,
            side="BUY",
            offset="OPEN",
            fill_id="f",
            order_id="o",
            fill_price=100,
            fill_quantity=1,
            trading_date=date(2025, 1, 1),
        ),
        multiplier=1,
    )
    bars = {s: engine_bar(2, "14:55", s) for s in (old, new)}
    execution = CountingExecution()
    result = gateway_replay(
        trading_date=date(2025, 1, 2),
        events=[],
        initial_capital=1000,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        settlement_price={old: 100, new: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={old: 1, new: 1},
        should_submit=lambda order, *_: order.offset == "OPEN",
        _target=([(new, 1, {old, new}, bars)], set()),
        _next_open=True,
        _positions=held,
        _execution=execution,
    )
    assert not execution.orders
    assert result.allocations[-1].reason == "not submitted: a closing leg was not placed"


def test_direct_orders_bypass_execution():
    from joseph_mini.trading.models import Order

    execution = CountingExecution()
    engine, gateway = make_recording_engine(execution)
    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "10:00", symbol)
    order = Order(
        order_id="direct",
        timestamp=bar.timestamp,
        symbol=symbol,
        side="BUY",
        offset="OPEN",
        quantity=1,
    )
    engine.replay_day(
        trading_date=bar.trading_date,
        events=[(order, bar)],
        settlement_price={symbol: 100},
        margin_rates={symbol: 1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
    )
    assert not execution.orders
    assert [command.order_id for command in gateway.commands] == ["direct"]


def test_decision_receives_matching_private_view():
    from gateway_stub import gateway_replay

    symbol = "CFFEX.IF2502"
    bar = engine_bar(2, "10:00", symbol)
    view = object()
    execution = CountingExecution()
    gateway_replay(
        trading_date=bar.trading_date,
        events=[],
        initial_capital=1000,
        multiplier=1,
        margin_rate=1,
        cost_inputs=Costs(multiplier=1),
        settlement_price={symbol: 100},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={symbol: 1},
        _target=([(symbol, 1, {symbol}, {symbol: bar})], set()),
        _execution=execution,
        _decision_views={bar.timestamp: view},
    )
    assert execution.orders[0][1] is view
