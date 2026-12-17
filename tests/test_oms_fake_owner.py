from datetime import datetime

from joseph_api.execution import (
    ExecutionReport,
    LogicalOrder,
    OrderBookMargin,
    OrderBookPosition,
    OrderBookSnapshot,
    PhysicalOrder,
)

from joseph_mini.oms import (
    AdmissionResult,
    CheckedSessionPort,
    LogicalOrderSummary,
    OrderOwner,
    OrderOwnerAction,
    PlanningPort,
    PlanResult,
    RemainderRecord,
    StepResult,
)


class Session:
    def submit(self, command):
        pass

    def cancel(self, order_id):
        pass

    def reports(self):
        return iter(())


class Planner:
    algo_id = "algo"
    features = ("single-physical",)
    owner_needs = ()

    def plan(self, order, *, trigger, at, state=None, remainder=None):
        return PlanResult()


class FakeOwner:
    owner_id = "fake"
    features = ("bar",)
    admitted_gateways = ("NaiveBarGateway",)

    def __init__(self):
        self.calls = []
        self.status = "PENDING"

    def submit_logical(self, order, *, marks, at):
        self.calls.append(("logical", order))
        return AdmissionResult()

    def submit_physical(self, order, *, marks, at):
        self.calls.append(("physical", order))
        return AdmissionResult(admitted=(order,))

    def cancel_order(self, order_id, *, reason, at):
        self.calls.append((order_id, reason, at))

    def step(self, *, at, marks, window_end=False):
        return StepResult(
            actions=(OrderOwnerAction(at.date(), at, "o", "d", "submit", "accepted"),),
            remainders=(RemainderRecord("l", "o", 1, 0, 1, "deadline"),),
            fills=(
                ExecutionReport(
                    report_id="r",
                    order_id="o",
                    kind="fill",
                    gateway_id="NaiveBarGateway",
                    venue_clock=at,
                    trading_day=at.date(),
                    quantity=1,
                    price=2,
                ),
            ),
            snapshot=self.snapshot(),
        )

    def snapshot(self):
        return OrderBookSnapshot(
            positions=(
                OrderBookPosition(
                    symbol="X", current_long=1, estimated_long=2, current_short=3, estimated_short=4
                ),
            ),
            margins=(OrderBookMargin(account_id="a", margin_current=5, margin_max=6),),
        )

    def logical_status(self, logical_order_id):
        return LogicalOrderSummary(logical_order_id, "d", 1, 0, 1, 0, None, self.status, None, 0)

    def has_open_order(self, symbol):
        return False

    def checkpoint(self):
        return (self.status, tuple(self.calls))

    def restore(self, checkpoint):
        self.status, calls = checkpoint
        self.calls = list(calls)


def test_fake_owner_contract():
    now = datetime(2026, 1, 1)
    fields = {
        "order_id": "o",
        "symbol": "X",
        "side": "BUY",
        "offset": "OPEN",
        "type": "MARKET",
        "quantity": 1,
        "timing": "next_open",
        "as_of": now,
    }
    logical = LogicalOrder(**fields, decision_id="d", leg=0)
    physical = PhysicalOrder(**fields, logical_order_id=None)
    owner = FakeOwner()
    assert isinstance(owner, OrderOwner)
    assert isinstance(Session(), CheckedSessionPort)
    assert isinstance(Planner(), PlanningPort)
    assert not isinstance(object(), OrderOwner)
    assert isinstance(owner.submit_logical(logical, marks={}, at=now), AdmissionResult)
    assert owner.submit_physical(physical, marks={}, at=now).admitted == (physical,)
    owner.cancel_order("o", reason="reason", at=now)
    assert owner.calls[-1] == ("o", "reason", now)
    step = owner.step(at=now, marks={})
    assert isinstance(step, StepResult)
    assert step.actions[0].reason == "accepted"
    assert step.remainders[0].abandoned_quantity == 1
    assert step.fills[0].report_id == "r"
    snapshot = owner.snapshot()
    p, m = snapshot.positions[0], snapshot.margins[0]
    assert (
        p.current_long,
        p.estimated_long,
        p.current_short,
        p.estimated_short,
        m.margin_current,
        m.margin_max,
    ) == (1, 2, 3, 4, 5, 6)
    assert step.snapshot == snapshot
    for status in ("PENDING", "ACCEPTED", "PARTIAL", "FILLED", "CANCELLED", "REJECTED"):
        owner.status = status
        assert owner.logical_status("o").status == status
    checkpoint = owner.checkpoint()
    owner.status = "PENDING"
    owner.restore(checkpoint)
    assert owner.checkpoint() == checkpoint
