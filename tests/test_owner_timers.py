"""Owner timers on the timer path: child deadlines and planner wake-ups step the owner."""

from datetime import date, datetime, timedelta

import joseph_exec
import pytest
import yaml
from test_execution_routing import make_recording_engine
from test_minute_interval_clock import build, run  # noqa: F401
from test_weight_timers import fills as batch_fills
from test_weight_timers import timer_config  # noqa: F401

from joseph_mini import batch, batch_config
from joseph_mini.experimental.hard_risk import (
    DefaultHardRiskPolicy,
    ExperimentalMiniReferenceOrderOwner,
)
from joseph_mini.trading import day_engine
from joseph_mini.trading.models import Bar

A, B = "CFFEX.IF2502", "CFFEX.IH2502"


def at(clock, day=2):
    return datetime.fromisoformat(f"2025-01-{day:02}T{clock}")


def bar(clock, symbol=A, price=100.0, day=2):
    """A one-minute bar ending at ``clock`` whose open is ``price``."""
    end = at(clock, day)
    return Bar(
        timestamp=end,
        open_time=end - timedelta(minutes=1),
        trading_date=end.date(),
        symbol=symbol,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=1000,
    )


class Split:
    """Plans one child per call; ``plan`` maps a call to ``(quantity, deadline, wake-up)``."""

    algo_id = "timed"
    capabilities = ()
    features = ("split",)
    owner_needs = ("stepping", "deadline-cancel")

    def __init__(self, plan):
        self.plan = plan
        self.later = []

    def child(self, order, clock, name, quantity, deadline):
        command = order.command
        return joseph_exec.ChildOrder(
            symbol=command.symbol,
            side=command.side,
            offset=command.offset,
            type=command.type,
            quantity=quantity,
            price=command.price,
            deadline=deadline,
            as_of=clock,
            after=command.after,
            order_id=f"{command.order_id}-{name}",
            logical_order_id=command.order_id,
        )

    def emit(self, order, sink, clock, name):
        quantity, deadline, wakeup = self.plan(order.command, clock)
        if quantity:
            sink.submit(self.child(order, clock, name, quantity, deadline))
        if wakeup is not None:
            sink.schedule_wakeup(wakeup)

    def on_order(self, order, context):
        self.emit(order, context.sink, order.command.as_of, "first")

    def on_later(self, order, context):
        self.later.append((context.trigger, context.clock, context.state.remaining_quantity))
        self.emit(order, context.sink, context.clock, f"wake{len(self.later)}")


class CapableOwner(ExperimentalMiniReferenceOrderOwner):
    features = ("bar", "stepping", "deadline-cancel")
    admitted_gateways = ("NaiveBarGateway",)

    def __init__(self, **kwargs):
        kwargs.setdefault("hard_risk", DefaultHardRiskPolicy())
        super().__init__(**kwargs)
        self.steps = []

    def step(self, *, at, marks, window_end=False):
        self.steps.append((at, dict(marks)))
        return super().step(at=at, marks=marks, window_end=window_end)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(
        day_engine, "open_order_owner", lambda name, **kwargs: CapableOwner(**kwargs)
    )

    def make(plan, *, timers=True):
        algo = Split(plan)
        engine, _ = make_recording_engine(joseph_exec.Execution(algo), fill_timing="next_open")
        engine._owner_wakeups = timers
        return engine, algo

    return make


def replay(engine, opportunities, bars, day=2, arrivals=None):
    symbols = {item.symbol for group in bars for item in group.values()}
    timed = {}
    if arrivals is not None:
        stamps = [max(item.timestamp for item in group[3].values()) for group in opportunities]
        timed = {"arrivals": arrivals, "submissions": [(stamp, stamp) for stamp in stamps]}
    method = engine.replay_batch_day if timed else engine.replay_target_day
    return method(
        **timed,
        trading_date=date(2025, 1, day),
        opportunities=opportunities,
        contract_bars=bars,
        settlement_price=dict.fromkeys(symbols, 100),
        margin_rates=dict.fromkeys(symbols, 1),
        settlement_timestamp=at("15:00:00", day),
        next_open=True,
    )


def target(symbol, quantity, decision):
    return (symbol, quantity, {symbol}, {symbol: decision})


def actions(result):
    return [
        (a.timestamp, a.order_id.rsplit("-", 1)[-1], a.action, a.reason) for a in result.actions
    ]


def fills(result):
    return [(f.symbol, f.timestamp, f.fill_price, f.fill_quantity) for f in result.fills]


def test_deadline_cancels_a_working_child_at_a_time_without_a_bar(engine):
    replayer, _ = engine(lambda command, clock: (1, at("10:15:00"), None))
    decision = bar("10:00:00")
    result = replay(
        replayer, [target(A, 1, decision)], [{A: decision}, {A: bar("10:30:00", price=101)}]
    )
    assert actions(result) == [(at("10:15:00"), "first", "cancel", "deadline")]
    assert fills(result) == []
    (order,) = result.orders
    assert (order.status, order.reason) == ("CANCELLED", "deadline")
    owner = replayer.order_owner
    assert [stamp for stamp, _ in owner.steps].count(at("10:15:00")) == 1
    assert owner.pending_wakeups() == ()


def test_the_bar_path_keeps_refusing_deadlines(engine):
    replayer, _ = engine(lambda command, clock: (1, at("10:15:00"), None), timers=False)
    decision = bar("10:00:00")
    result = replay(replayer, [target(A, 1, decision)], [{A: decision}, {A: bar("10:30:00")}])
    assert result.actions == () and result.fills == ()
    (summary,) = result.logical_orders
    assert (summary.status, summary.terminal_reason) == (
        "REJECTED",
        "deadline-cancel is unsupported",
    )


def test_a_deadline_equal_to_the_admission_time_is_refused(engine):
    replayer, _ = engine(lambda command, clock: (1, clock, None))
    decision = bar("10:00:00")
    result = replay(replayer, [target(A, 1, decision)], [{A: decision}, {A: bar("10:30:00")}])
    assert result.fills == () and result.actions == ()
    (summary,) = result.logical_orders
    assert (summary.status, summary.terminal_reason) == (
        "REJECTED",
        "deadline must be later than the admission time",
    )
    assert replayer.order_owner.pending_wakeups() == ()


def test_a_wakeup_not_after_now_is_refused():
    owner = CapableOwner(session=None, planner=None)
    owner._day = type("Day", (), {"owner_timers": True})()
    assert owner._timer_refusal((), at("10:00:00"), at("10:00:00")) == (
        "next_wakeup must be later than the current time"
    )
    assert owner._timer_refusal((), at("10:00:01"), at("10:00:00")) is None


@pytest.mark.parametrize(
    ("wakeup", "filled_at"),
    [("10:15:00", "10:30:00"), ("10:29:30", "11:00:00")],
    ids=["on-grid", "inside-a-bar"],
)
def test_a_wakeup_without_market_data_steps_once_and_sees_only_earlier_bars(
    engine, wakeup, filled_at
):
    def plan(command, clock):
        first = clock == command.as_of
        return (1, None, at(wakeup)) if first else (1, None, None)

    replayer, algo = engine(plan)
    decision = bar("10:00:00", price=100)
    bars = [{A: decision}, {A: bar("10:01:00", price=100)}]
    bars += [{A: bar("10:30:00", price=130)}, {A: bar("11:00:00", price=150)}]
    result = replay(replayer, [target(A, 2, decision)], bars)
    assert algo.later == [("wakeup", at(wakeup), 1.0)]
    owner = replayer.order_owner
    woken = [marks for stamp, marks in owner.steps if stamp == at(wakeup)]
    assert woken == [{A: 100}]
    price = {"10:30:00": 130.0, "11:00:00": 150.0}[filled_at]
    assert fills(result) == [
        (A, at("10:01:00"), 100.0, 1.0),
        (A, at(filled_at), price, 1.0),
    ]
    assert actions(result) == [(at(wakeup), "0", "wakeup", "next_wakeup")]
    (summary,) = result.logical_orders
    assert (summary.status, summary.filled_quantity) == ("FILLED", 2.0)


def test_a_wakeup_ignores_a_bar_that_becomes_visible_after_it(engine):
    def plan(command, clock):
        return (1, None, at("10:15:00")) if clock == command.as_of else (0, None, None)

    replayer, _ = engine(plan)
    decision = bar("10:00:00", price=100)
    late = bar("10:15:00", price=120)
    bars = [{A: decision}, {A: bar("10:01:00")}, {A: late}, {A: bar("10:30:00")}]
    replay(replayer, [target(A, 2, decision)], bars, arrivals={(A, late.timestamp): at("10:16:00")})
    woken = [marks for stamp, marks in replayer.order_owner.steps if stamp == at("10:15:00")]
    assert woken == [{A: 100}]


def test_same_instant_new_deadlines_survive_and_due_ones_cancel(engine):
    deadlines = {A: at("10:30:00"), B: at("11:30:00")}
    replayer, _ = engine(lambda command, clock: (1, deadlines[command.symbol], None))
    first, second = bar("10:00:00", A), bar("10:30:00", B)
    bars = [{A: first}, {B: second}, {A: bar("11:00:00", A), B: bar("11:00:00", B, 110)}]
    result = replay(replayer, [target(A, 1, first), target(B, 1, second)], bars)
    cancelled = [(a.timestamp, a.reason) for a in result.actions if a.action == "cancel"]
    assert cancelled == [(at("10:30:00"), "deadline")]
    assert fills(result) == [(B, at("11:00:00"), 110.0, 1.0)]
    steps = [stamp for stamp, _ in replayer.order_owner.steps]
    assert steps.count(at("10:30:00")) == 1


def test_a_carried_deadline_is_requeued_from_the_owner_checkpoint(engine):
    replayer, _ = engine(lambda command, clock: (1, at("10:15:00", day=3), None))
    decision = bar("14:58:00")
    replay(replayer, [target(A, 1, decision)], [{A: decision}])
    owner = replayer.order_owner
    assert owner.pending_wakeups() == (at("10:15:00", day=3),)
    # The next day runs on an owner restored from the end-of-day checkpoint.
    restored = CapableOwner(session=replayer._session_counter, planner=replayer._planner)
    restored.restore(owner.checkpoint())
    assert restored.pending_wakeups() == (at("10:15:00", day=3),)
    replayer._owner = restored
    result = replay(replayer, [], [{A: bar("10:30:00", day=3)}], day=3)
    assert actions(result) == [(at("10:15:00", day=3), "first", "cancel", "deadline")]
    assert fills(result) == []
    assert restored.pending_wakeups() == ()
    assert [stamp for stamp, _ in restored.steps].count(at("10:15:00", day=3)) == 1


def test_a_carried_wakeup_replans_after_the_next_days_first_bars(engine):
    def plan(command, clock):
        first = clock == command.as_of
        return (1, None, at("15:30:00")) if first else (1, None, None)

    replayer, algo = engine(plan)
    decision = bar("14:58:00")
    first = replay(replayer, [target(A, 2, decision)], [{A: decision}, {A: bar("14:59:00")}])
    assert fills(first) == [(A, at("14:59:00"), 100.0, 1.0)]
    assert replayer.order_owner.pending_wakeups() == (at("15:30:00"),)
    bars = [{A: bar("09:31:00", price=110, day=3)}, {A: bar("10:30:00", price=120, day=3)}]
    result = replay(replayer, [], bars, day=3)
    # The wake-up runs once, at the first stamp of the next day, after its bar is visible.
    assert algo.later == [("wakeup", at("09:31:00", day=3), 1.0)]
    woken = [marks for stamp, marks in replayer.order_owner.steps if stamp.day == 3]
    assert woken[0] == {A: 110}
    assert [stamp for stamp, _ in replayer.order_owner.steps].count(at("09:31:00", day=3)) == 1
    assert actions(result) == [(at("09:31:00", day=3), "0", "wakeup", "next_wakeup")]
    assert fills(result) == [(A, at("10:30:00", day=3), 120.0, 1.0)]
    (summary,) = result.logical_orders
    assert (summary.status, summary.filled_quantity) == ("FILLED", 2.0)


def test_batch_records_owner_deadline_cancels_and_wakeups(tmp_path, monkeypatch, timer_config):  # noqa: F811
    def plan(command, clock):
        # The 13:01 entry child expires at 13:01:30, before the 13:02 bar could fill it; the
        # 13:30 wake-up, which has no bar of its own, resubmits it for the next bar.
        if clock.strftime("%H:%M:%S") == "13:01:00" and clock == command.as_of:
            return (command.quantity, clock + timedelta(seconds=30), clock + timedelta(minutes=29))
        return (command.quantity, None, None)

    class Timed(Split):
        algo_id = "owner-timed"

        def __init__(self):
            super().__init__(plan)

    algorithms = joseph_exec.discover_execution_algos
    monkeypatch.setattr(
        joseph_exec, "discover_execution_algos", lambda: {**algorithms(), "owner-timed": Timed}
    )
    monkeypatch.setattr(joseph_exec, "open_execution", lambda name: joseph_exec.Execution(Timed()))
    for module in (batch, batch_config):
        owners = module.discover_order_owners
        monkeypatch.setattr(
            module,
            "discover_order_owners",
            lambda owners=owners: {**owners(), "capable": CapableOwner},
        )
    monkeypatch.setattr(
        day_engine, "open_order_owner", lambda name, **kwargs: CapableOwner(**kwargs)
    )
    path = timer_config()
    data = yaml.safe_load(path.read_text())
    data.update(execution="owner-timed", order_owner="capable")
    path.write_text(yaml.safe_dump(data))
    result = run(tmp_path, path)
    assert batch_fills(result) == [
        ("CFFEX.IF2502", "2025-01-02 14:55", 3003.0),
        ("CFFEX.IF2502", "2025-01-02 14:56", 3004.0),
        ("CFFEX.IF2503", "2025-01-03 14:55", 3003.0),
        ("CFFEX.IF2503", "2025-01-03 14:56", 3004.0),
    ]
    rows = result.instances["strategy-1"].tables["actions"].to_pylist()
    assert [(row["timestamp"][:19], row["action"], row["reason"]) for row in rows] == [
        (f"2025-01-0{day}T{clock}", action, reason)
        for day in (2, 3)
        for clock, action, reason in (
            ("13:01:30", "cancel", "deadline"),
            ("13:30:00", "wakeup", "next_wakeup"),
        )
    ]
