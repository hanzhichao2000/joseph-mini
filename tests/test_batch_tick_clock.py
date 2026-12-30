"""Synthetic scheduling checks against the actual host clock queue."""

from datetime import datetime, timedelta
from inspect import signature

import pytest

from joseph_mini.batch_tick_clock import drain_tick_clock
from joseph_mini.oms.run_clock import RunClockError, RunClockQueue

AT = datetime(2025, 1, 2, 10)
requires_group_hooks = pytest.mark.skipif(
    "after_ticks" not in signature(RunClockQueue.drain).parameters,
    reason="requires the clock queue with group reconciliation hooks",
)


class ScriptedSession:
    def __init__(self, trace):
        self.trace = trace
        self.pending = []

    def advance(self, *, until):
        self.trace.append(("activate", until))
        self.pending.append(("fill", until))


@requires_group_hooks
def test_pure_tick_group_reconciles_before_single_step():
    queue = RunClockQueue(watermarked=True)
    queue.push(AT, "tick", 2, "B")
    queue.push(AT, "tick", 1, "A")
    queue.push(AT + timedelta(microseconds=1), "tick", 3, "B")
    queue.close_input()
    trace = []
    session = ScriptedSession(trace)

    def reconcile(at):
        trace.append(("reconcile", at, tuple(session.pending)))
        session.pending.clear()

    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: trace.append(("tick", event.payload)),
        reconcile=reconcile,
        step=lambda at: trace.append(("step", at, tuple(session.pending))),
    )
    assert trace == [
        ("reconcile", AT, ()),
        ("tick", "A"),
        ("reconcile", AT, ()),
        ("tick", "B"),
        ("activate", AT),
        ("reconcile", AT, (("fill", AT),)),
        ("step", AT, ()),
        ("reconcile", AT + timedelta(microseconds=1), ()),
        ("tick", "B"),
        ("activate", AT + timedelta(microseconds=1)),
        ("reconcile", AT + timedelta(microseconds=1), (("fill", AT + timedelta(microseconds=1)),)),
        ("step", AT + timedelta(microseconds=1), ()),
    ]


@requires_group_hooks
def test_failure_stops_before_step_and_leaves_queue_failed():
    queue = RunClockQueue(watermarked=True)
    queue.push(AT, "tick", 1, "A")
    queue.close_input()
    steps = []
    session = ScriptedSession([])

    def reconcile(at):
        if session.pending:
            raise ValueError("booking failed")

    with pytest.raises(ValueError, match="booking failed"):
        drain_tick_clock(
            queue,
            session=session,
            on_tick=lambda event: None,
            reconcile=reconcile,
            step=steps.append,
        )
    assert steps == []
    with pytest.raises(RunClockError, match="stopped"):
        drain_tick_clock(
            queue,
            session=session,
            on_tick=lambda event: None,
            reconcile=reconcile,
            step=steps.append,
        )


@requires_group_hooks
def test_mixed_events_fail_before_callback_or_step():
    queue = RunClockQueue(watermarked=True)
    queue.push(AT, "timer", 1, None)
    queue.close_input()
    calls = []
    with pytest.raises(ValueError, match="pure tick"):
        drain_tick_clock(
            queue,
            session=ScriptedSession(calls),
            on_tick=calls.append,
            reconcile=calls.append,
            step=calls.append,
        )
    assert calls == []


@requires_group_hooks
def test_checked_session_fresh_contract_partial_and_window(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from joseph_api.execution import ExecutionReport, OrderCommand

    end = AT + timedelta(seconds=3)
    later = AT + timedelta(seconds=4)

    def tick(symbol, at, sequence, depth):
        return checked.Tick(symbol, at, at, at, at, sequence, str(depth).encode())

    groups = [
        checked.TickGroup((tick("A", AT + timedelta(seconds=1), 1, 8),)),
        checked.TickGroup((tick("B", AT + timedelta(seconds=2), 2, 2),)),
        checked.TickGroup((tick("A", end, 3, 8),)),
        checked.TickGroup((tick("B", later, 4, 3),)),
    ]

    class Source:
        def __init__(self):
            self.pending = list(groups)

        def next_group(self, *, until):
            if not self.pending or self.pending[0].ticks[0].visible_at > until:
                return None
            return self.pending.pop(0)

    class Plugin:
        gateway_id = "synthetic"

        def __init__(self):
            self.pending = []

        def submit_checked(self, command, *, submitted_at):
            pass

        def cancel_checked(self, order_id, *, reason, cancelled_at):
            self.pending.append(
                ExecutionReport(
                    report_id="cancel",
                    order_id=order_id,
                    gateway_id=self.gateway_id,
                    kind="cancel",
                    venue_clock=cancelled_at,
                    reason=reason,
                )
            )

        def activation_at(self, order_id):
            return AT

        def match_group(self, group, *, eligible):
            if "b" in eligible:
                row = group.ticks[-1]
                self.pending.append(
                    ExecutionReport(
                        report_id="fill",
                        order_id="b",
                        gateway_id=self.gateway_id,
                        kind="fill",
                        venue_clock=row.visible_at,
                        quantity=int(row.payload),
                        price=101,
                        fee=2,
                        trading_day=AT.date(),
                    )
                )

        def drain_reports(self):
            reports, self.pending = self.pending, []
            return iter(reports)

    source, plugin = Source(), Plugin()

    def source_factory():
        return source

    def factory(**kwargs):
        return plugin

    source_factory.checked_tick_v1 = True
    factory.checked_tick_v1 = True
    monkeypatch.setattr(checked, "discover_gateways", lambda: {"synthetic": factory})
    session = checked.open_checked_session(
        "synthetic",
        config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", AT, end),
        source_factory=source_factory,
        plugin_params={},
    )
    session.submit(
        OrderCommand(
            order_id="b",
            symbol="B",
            side="BUY",
            offset="OPEN",
            type="MARKET",
            quantity=5,
            as_of=AT,
        ),
        submitted_at=AT,
    )
    queue = RunClockQueue(watermarked=True)
    for group in groups:
        row = group.ticks[0]
        queue.push(row.visible_at, "tick", row.sequence, row.symbol)
    queue.advance_watermark(end)

    class ScriptedOwner:
        def __init__(self):
            self.reports = []
            self.steps = []

        def reconcile_reports(self, *, at, marks):
            self.reports.extend(session.reports())

        def step(self, at):
            self.steps.append(at)

    owner = ScriptedOwner()
    views = []

    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: views.append((event.payload, len(owner.reports))),
        reconcile=lambda at: owner.reconcile_reports(at=at, marks={}),
        step=owner.step,
        until=end,
    )
    assert views == [("A", 0), ("B", 0), ("A", 1)]
    assert [(r.kind, r.quantity, r.fee) for r in owner.reports] == [("fill", 2, 2)]
    assert owner.steps == [AT + timedelta(seconds=i) for i in (1, 2, 3)]
    session.finish()
    assert [r.reason for r in session.reports()] == ["window end"]
    assert source.pending == [groups[-1]]


def test_missing_clock_hooks_fail_before_callbacks():
    class OldQueue:
        def drain(self, on_event, on_step, *, until=None):
            raise AssertionError("must not drain")

    calls = []
    with pytest.raises(ValueError, match="report ordering"):
        drain_tick_clock(
            OldQueue(),
            session=ScriptedSession(calls),
            on_tick=calls.append,
            reconcile=calls.append,
            step=calls.append,
        )
    assert calls == []


@requires_group_hooks
def test_checked_session_keeps_remainder_across_day_and_finishes_only_at_window(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from joseph_api.execution import ExecutionReport, OrderCommand

    first = AT + timedelta(seconds=1)
    second = AT + timedelta(days=1, seconds=1)
    end = AT + timedelta(days=1, seconds=2)
    outside = AT + timedelta(days=1, seconds=3)

    def tick(symbol, at, sequence, quantity):
        return checked.Tick(symbol, at, at, at, at, sequence, str(quantity).encode())

    groups = [
        checked.TickGroup((tick("B", first, 1, 2),)),
        checked.TickGroup((tick("A", second, 2, 9), tick("B", second, 3, 2))),
        checked.TickGroup((tick("B", outside, 4, 2),)),
    ]

    class Source:
        def __init__(self):
            self.groups = list(groups)

        def next_group(self, *, until):
            if not self.groups or self.groups[0].ticks[0].visible_at > until:
                return None
            return self.groups.pop(0)

    class Plugin:
        gateway_id = "synthetic"

        def __init__(self):
            self.pending = []
            self.cancelled = []

        def submit_checked(self, command, *, submitted_at):
            pass

        def cancel_checked(self, order_id, *, reason, cancelled_at):
            self.cancelled.append((order_id, reason, cancelled_at))
            self.pending.append(
                ExecutionReport(
                    report_id="cancel",
                    order_id=order_id,
                    gateway_id=self.gateway_id,
                    kind="cancel",
                    venue_clock=cancelled_at,
                    reason=reason,
                )
            )

        def activation_at(self, order_id):
            return AT

        def match_group(self, group, *, eligible):
            if "b" in eligible:
                row = group.ticks[-1]
                self.pending.append(
                    ExecutionReport(
                        report_id=f"fill-{row.sequence}",
                        order_id="b",
                        gateway_id=self.gateway_id,
                        kind="fill",
                        venue_clock=row.visible_at,
                        quantity=int(row.payload),
                        price=101,
                        fee=2,
                        trading_day=row.visible_at.date(),
                    )
                )

        def drain_reports(self):
            reports, self.pending = self.pending, []
            return iter(reports)

    source, plugin = Source(), Plugin()

    def source_factory():
        return source

    def factory(**kwargs):
        return plugin

    source_factory.checked_tick_v1 = True
    factory.checked_tick_v1 = True
    monkeypatch.setattr(checked, "discover_gateways", lambda: {"synthetic": factory})
    session = checked.open_checked_session(
        "synthetic",
        config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", AT, end),
        source_factory=source_factory,
        plugin_params={},
    )
    session.submit(
        OrderCommand(
            order_id="b",
            symbol="B",
            side="BUY",
            offset="OPEN",
            type="MARKET",
            quantity=6,
            as_of=AT,
        ),
        submitted_at=AT,
    )
    queue = RunClockQueue(watermarked=True)
    for group in groups:
        for row in group.ticks:
            queue.push(row.visible_at, "tick", row.sequence, row.symbol)
    reports, steps, visible = [], [], []

    def reconcile(at):
        reports.extend(session.reports())

    queue.advance_watermark(first)
    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: visible.append(len(reports)),
        reconcile=reconcile,
        step=steps.append,
        until=first,
    )
    assert [(r.report_id, r.quantity) for r in reports] == [("fill-1", 2)]
    assert plugin.cancelled == []
    queue.advance_watermark(end)
    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: visible.append(len(reports)),
        reconcile=reconcile,
        step=steps.append,
        until=end,
    )
    assert [(r.report_id, r.quantity) for r in reports] == [("fill-1", 2), ("fill-3", 2)]
    assert visible == [0, 1, 1]
    assert steps == [first, second]
    assert plugin.cancelled == []
    session.finish()
    reports.extend(session.reports())
    assert plugin.cancelled == [("b", "window end", end)]
    assert reports[-1].reason == "window end"
    assert source.groups == [groups[-1]]
    with pytest.raises(checked.GatewayError, match="closed|outside"):
        session.finish()
