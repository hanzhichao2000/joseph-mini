"""Synthetic driver proofs against the watermarked host clock."""

from datetime import UTC, datetime, timedelta
from inspect import signature

import pytest

from joseph_mini.batch_tick_day import drive_tick_day
from joseph_mini.oms.run_clock import RunClockQueue

T = datetime(2026, 1, 2, 10, tzinfo=UTC)
needs_hooks = pytest.mark.skipif(
    "after_ticks" not in signature(RunClockQueue.drain).parameters,
    reason="requires watermarked tick group hooks",
)


class Port:
    def __init__(self):
        self.trace = []
        self.visible = []
        self.pending = []
        self.closed = False

    def begin_clock(self, at):
        assert not self.closed
        self.trace.append(("begin", at))

    def reconcile(self, at):
        self.visible.extend(self.pending)
        self.pending.clear()
        self.trace.append(("reconcile", at, tuple(self.visible)))

    def update_mark(self, symbol, price, *, source_time, at):
        self.trace.append(("mark", symbol, price, source_time, at))

    def advance(self, *, until):
        self.trace.append(("advance", until))
        self.pending.append("old-fill")

    def submit(self, order, *, at):
        self.trace.append(("submit", order, at, tuple(self.visible)))

    def step(self, at):
        self.trace.append(("step", at))

    def finish(self, at):
        self.trace.append(("finish", at))
        self.closed = True


def prepared(*events, end):
    queue = RunClockQueue(watermarked=True)
    for clock, sequence, symbol in events:
        queue.push(clock, "tick", sequence, symbol)
    queue.advance_watermark(end)
    return queue


def mark(event):
    return event.payload, 101.0, event.clock


@needs_hooks
def test_prefix_intents_submitted_only_after_group_reconcile_and_single_step():
    queue = prepared((T, 1, "B"), (T, 0, "A"), end=T)
    port, seen = Port(), []

    def decide(event):
        seen.append((event.payload, tuple(port.visible)))
        return ["order-" + event.payload]

    drive_tick_day(
        queue,
        port=port,
        start=T,
        end=T,
        final_window=True,
        mark_for=mark,
        decide=decide,
        after_step=lambda at: port.trace.append(("checkpoint", at)),
    )
    assert seen == [("A", ()), ("B", ())]
    assert port.trace == [
        ("begin", T),
        ("reconcile", T, ()),
        ("mark", "A", 101.0, T, T),
        ("reconcile", T, ()),
        ("mark", "B", 101.0, T, T),
        ("advance", T),
        ("reconcile", T, ("old-fill",)),
        ("submit", "order-A", T, ("old-fill",)),
        ("reconcile", T, ("old-fill",)),
        ("submit", "order-B", T, ("old-fill",)),
        ("reconcile", T, ("old-fill",)),
        ("step", T),
        ("checkpoint", T),
        ("finish", T),
    ]


@needs_hooks
@pytest.mark.parametrize("with_event", [False, True])
def test_day_end_boundary_without_market_event_and_no_finish_on_intermediate_day(with_event):
    end = T + timedelta(seconds=1)
    queue = prepared(*([(T, 0, "A")] if with_event else []), end=end)
    port, observed = Port(), []
    drive_tick_day(
        queue,
        port=port,
        start=T,
        end=end,
        final_window=False,
        mark_for=mark,
        decide=lambda event: observed.append(event.payload) or [],
    )
    assert observed == (["A"] if with_event else [])
    assert port.trace[-5:] == [
        ("begin", end),
        ("reconcile", end, tuple(port.visible[:-1])),
        ("advance", end),
        ("reconcile", end, tuple(port.visible)),
        ("step", end),
    ]
    assert not any(row[0] == "finish" for row in port.trace)


@needs_hooks
def test_outside_window_is_never_processed():
    end = T + timedelta(seconds=1)
    later = end + timedelta(microseconds=1)
    queue = prepared((T, 0, "A"), (later, 1, "B"), end=end)
    port, seen = Port(), []
    drive_tick_day(
        queue,
        port=port,
        start=T,
        end=end,
        final_window=True,
        mark_for=mark,
        decide=lambda event: seen.append(event.payload) or [],
    )
    assert seen == ["A"] and queue.peek().payload == "B"
    assert all(
        row[1] <= end for row in port.trace if row[0] in {"begin", "advance", "step", "finish"}
    )
    assert port.trace[-1] == ("finish", end)


@needs_hooks
def test_incomplete_input_rejects_before_any_host_call():
    queue = RunClockQueue(watermarked=True)
    queue.push(T, "tick", 0, "A")
    port = Port()
    with pytest.raises(ValueError, match="not closed"):
        drive_tick_day(
            queue,
            port=port,
            start=T,
            end=T,
            final_window=False,
            mark_for=mark,
            decide=lambda event: [],
        )
    assert port.trace == []


def test_missing_port_is_refused_before_input_or_callback():
    calls = []
    with pytest.raises(ValueError, match="unavailable"):
        drive_tick_day(
            object(),
            port=object(),
            start=T,
            end=T,
            final_window=False,
            mark_for=lambda event: calls.append(event),
            decide=lambda event: [],
        )
    assert calls == []


@needs_hooks
def test_memory_input_checked_session_intents_and_synthetic_fee(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from joseph_api.execution import ExecutionReport, OrderCommand
    from test_batch_tick_memory import A, B, Source, encode, identity, trading_day_at

    from joseph_mini.batch_tick_memory import admit_tick_memory

    start = datetime(2026, 1, 2, 10, tzinfo=UTC)
    end = start + timedelta(seconds=1)
    trace, reports, views = [], [], []

    class Plugin:
        gateway_id = "example"
        fixed_per_lot = 2
        proportional_rate = 0

        def __init__(self):
            self.pending = []

        def submit_checked(self, command, *, submitted_at):
            trace.append(("physical", command.order_id, submitted_at))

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
            return start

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
                        quantity=1,
                        price=100,
                        fee=self.fixed_per_lot + self.proportional_rate * 100,
                        trading_day=start.date(),
                    )
                )

        def drain_reports(self):
            pending, self.pending = self.pending, []
            return iter(pending)

    plugin = Plugin()

    def factory(**kwargs):
        return plugin

    factory.checked_tick_v1 = True
    monkeypatch.setattr(checked, "discover_gateways", lambda: {"example": factory})
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    queue.close_input()
    session = checked.open_checked_session(
        "example",
        config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", start, end),
        source_factory=admitted,
        plugin_params={},
    )

    class PortWithSession:
        def begin_clock(self, at):
            trace.append(("begin", at))

        def reconcile(self, at):
            reports.extend(session.reports())

        def update_mark(self, symbol, price, *, source_time, at):
            pass

        def advance(self, *, until):
            trace.append(("advance", until))
            session.advance(until=until)

        def submit(self, order, *, at):
            session.submit(order, submitted_at=at)

        def step(self, at):
            trace.append(("step", at))

        def finish(self, at):
            trace.append(("finish", at))
            session.finish()
            reports.extend(session.reports())

    def decide(event):
        views.append((event.source_sequence, tuple(r.report_id for r in reports)))
        if event.source_sequence == 1:
            return [
                OrderCommand(
                    order_id="b",
                    symbol=B,
                    side="BUY",
                    offset="OPEN",
                    type="MARKET",
                    quantity=2,
                    as_of=start,
                )
            ]
        return []

    drive_tick_day(
        queue,
        port=PortWithSession(),
        start=start,
        end=end,
        final_window=True,
        mark_for=lambda event: (event.payload.symbol, 100.0, event.payload.event_at),
        decide=decide,
    )
    assert [x[0] for x in views] == [0, 1, 2, 3]
    assert all(not report_ids for _, report_ids in views)
    assert trace == [
        ("begin", start),
        ("advance", start),
        ("physical", "b", start),
        ("step", start),
        ("begin", end),
        ("advance", end),
        ("step", end),
        ("finish", end),
    ]
    assert [(r.kind, r.quantity, r.fee, r.reason) for r in reports] == [
        ("fill", 1, 2, None),
        ("cancel", None, None, "window end"),
    ]
    assert A != B


@needs_hooks
def test_callback_failure_does_not_send_earlier_intent_or_finish():
    queue = prepared((T, 0, "A"), (T, 1, "B"), end=T)
    port = Port()

    def decide(event):
        if event.payload == "B":
            raise RuntimeError("decision failed")
        return ["unsent"]

    with pytest.raises(RuntimeError, match="decision failed"):
        drive_tick_day(
            queue, port=port, start=T, end=T, final_window=True, mark_for=mark, decide=decide
        )
    assert not any(row[0] in {"advance", "submit", "step", "finish"} for row in port.trace)


@needs_hooks
def test_two_days_keep_same_session_until_final_window():
    class SharedSession:
        def __init__(self):
            self.advances = []
            self.finish_count = 0

        def advance(self, *, until):
            self.advances.append(until)

        def finish(self, at):
            self.finish_count += 1

    session = SharedSession()

    class DailyPort(Port):
        def advance(self, *, until):
            session.advance(until=until)
            self.trace.append(("advance", until))

        def finish(self, at):
            session.finish(at)
            super().finish(at)

    first_end = T + timedelta(seconds=1)
    second_start = T + timedelta(days=1)
    second_end = second_start + timedelta(seconds=1)
    first_port, second_port = DailyPort(), DailyPort()
    first_queue = prepared((T, 0, "A"), end=first_end)
    drive_tick_day(
        first_queue,
        port=first_port,
        start=T,
        end=first_end,
        final_window=False,
        mark_for=mark,
        decide=lambda event: [],
    )
    assert session.finish_count == 0
    second_queue = prepared((second_start, 1, "B"), end=second_end)
    drive_tick_day(
        second_queue,
        port=second_port,
        start=second_start,
        end=second_end,
        final_window=True,
        mark_for=mark,
        decide=lambda event: [],
    )
    assert session.advances == [T, first_end, second_start, second_end]
    assert session.finish_count == 1


@needs_hooks
def test_failed_reconcile_after_first_submit_prevents_more_sends_or_finish():
    queue = prepared((T, 0, "A"), (T, 1, "B"), end=T)

    class FailingPort(Port):
        def reconcile(self, at):
            if any(row[0] == "submit" for row in self.trace):
                raise RuntimeError("report reconciliation failed")
            super().reconcile(at)

    port = FailingPort()
    with pytest.raises(RuntimeError, match="report reconciliation failed"):
        drive_tick_day(
            queue,
            port=port,
            start=T,
            end=T,
            final_window=True,
            mark_for=mark,
            decide=lambda event: [event.payload],
        )
    assert [row[1] for row in port.trace if row[0] == "submit"] == ["A"]
    assert not any(row[0] in {"step", "finish"} for row in port.trace)


@needs_hooks
def test_empty_day_boundary_failure_invalidates_owned_input_and_cursor():
    pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_memory import Source, encode, identity, trading_day_at

    from joseph_mini.batch_tick_memory import admit_tick_memory

    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    cursor = admitted()
    end = T - timedelta(microseconds=1)
    queue.advance_watermark(end)

    class FailingPort(Port):
        def advance(self, *, until):
            raise RuntimeError("boundary advance failed")

    port = FailingPort()
    with pytest.raises(RuntimeError, match="boundary advance failed"):
        drive_tick_day(
            queue,
            port=port,
            start=end,
            end=end,
            final_window=True,
            mark_for=mark,
            decide=lambda event: [],
        )
    assert not any(row[0] in {"step", "finish"} for row in port.trace)
    with pytest.raises(ValueError, match="has failed"):
        cursor.next_group(until=T)
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()


@needs_hooks
def test_finish_failure_invalidates_owned_input_and_cursor():
    pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_memory import Source, encode, identity, trading_day_at

    from joseph_mini.batch_tick_memory import admit_tick_memory

    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    cursor = admitted()
    end = T - timedelta(microseconds=1)
    queue.advance_watermark(end)

    class FailingPort(Port):
        def finish(self, at):
            raise RuntimeError("finish failed")

    with pytest.raises(RuntimeError, match="finish failed"):
        drive_tick_day(
            queue,
            port=FailingPort(),
            start=end,
            end=end,
            final_window=True,
            mark_for=mark,
            decide=lambda event: [],
        )
    with pytest.raises(ValueError, match="has failed"):
        cursor.next_group(until=T)
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()


@needs_hooks
@pytest.mark.parametrize("fail_at", ["advance", "finish"])
def test_caught_cursor_failure_at_boundary_does_not_succeed_or_continue(fail_at):
    pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_memory import Source, encode, identity, trading_day_at

    from joseph_mini.batch_tick_memory import admit_tick_memory

    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    cursor = admitted()
    end = T - timedelta(microseconds=1)
    queue.advance_watermark(end)

    class CatchingPort(Port):
        def advance(self, *, until):
            self.trace.append(("advance", until))
            if fail_at == "advance":
                try:
                    cursor.next_group(until=None)
                except TypeError:
                    pass

        def finish(self, at):
            self.trace.append(("finish", at))
            if fail_at == "finish":
                try:
                    cursor.next_group(until=None)
                except TypeError:
                    pass

    port = CatchingPort()
    with pytest.raises(ValueError, match="has failed"):
        drive_tick_day(
            queue,
            port=port,
            start=end,
            end=end,
            final_window=True,
            mark_for=mark,
            decide=lambda event: [],
        )
    if fail_at == "advance":
        assert not any(row[0] in {"step", "finish"} for row in port.trace)
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()
    with pytest.raises(ValueError, match="has failed"):
        cursor.next_group(until=T)


@pytest.mark.parametrize("driver", [None, lambda queue: None])
@pytest.mark.parametrize(
    "options", [{"advance_before_tick": True}, {"deadline_supported": True}, {"oms_auto": object()}]
)
def test_advanced_profile_requires_compatible_scheduler_before_callbacks(
    monkeypatch, driver, options
):
    from types import SimpleNamespace

    from joseph_mini import batch_tick_day

    monkeypatch.setattr(
        batch_tick_day, "import_module", lambda _: SimpleNamespace(drive_tick_clocks=driver)
    )
    port = Port()
    with pytest.raises(ValueError, match="native tick clock scheduler"):
        drive_tick_day(
            prepared((T, 0, "A"), end=T),
            port=port,
            start=T,
            end=T,
            final_window=True,
            mark_for=mark,
            decide=lambda _: (),
            **options,
        )
    assert port.trace == []


def test_auto_outcomes_follow_the_source_decision_through_refusal_and_fallback(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch_tick_auto
    from joseph_mini.batch_results import _TickAutoTrace
    from joseph_mini.batch_tick_day import _NativeQueue, _NativeTickHost
    from joseph_mini.tick_strategy import TickOrderIntent

    queue = prepared(end=T)
    port = Port()
    refused = []
    port.record_auto_refusal = lambda parent, reason, at: refused.append((parent, reason))
    port.classify_automatic_refusal = lambda reason, at: "risk_capacity"
    trace = _TickAutoTrace()
    host = _NativeTickHost(
        queue,
        _NativeQueue(queue),
        port,
        mark,
        lambda event: (),
        None,
        None,
        False,
        SimpleNamespace(allow_close_today_fallback=True),
        trace.record,
    )
    monkeypatch.setattr(batch_tick_auto, "explicit_limit_reason", lambda *args: None)
    monkeypatch.setattr(batch_tick_auto, "fallback_close_today_quantity", lambda *args: 2)
    plans = {
        "hedge": {
            "legs": [{"quantity": 2, "offset": "OPEN", "kind": "hedge_open"}],
            "refused_quantity": 0,
            "reason": None,
        },
        "final": {"legs": [], "refused_quantity": 3, "reason": "daily limit"},
    }
    monkeypatch.setattr(
        batch_tick_auto, "plan_tick_auto", lambda order, *args: plans[order.order_id]
    )

    def submit(order, *, at):
        if order.offset == "OPEN":
            return SimpleNamespace(admitted=(), refused=(SimpleNamespace(reason="risk"),))
        return SimpleNamespace(admitted=(order,), refused=())

    port.submit = submit
    first = TickOrderIntent("hedge", "A", "BUY", "AUTO", "MARKET", 2, None, T)
    last = TickOrderIntent("final", "A", "BUY", "AUTO", "MARKET", 3, None, T)
    a, b = {"order_ids": ["manual", "hedge"]}, {"order_ids": ["final"]}
    trace.stage(a, (first,))
    trace.stage(b, (last,))
    host.submit_intent(first, T)
    host.submit_intent(last, T)
    assert not trace.pending
    assert a["order_ids"] == ["manual", "hedge#auto#0", "hedge#auto#1"]
    assert a["auto_orders"] == [
        {
            "parent_order_id": "hedge",
            "quantity": 2,
            "refused_quantity": 0,
            "reason": None,
            "children": [
                {"order_id": "hedge#auto#0", "offset": "OPEN", "quantity": 2, "reason": "risk"},
                {
                    "order_id": "hedge#auto#1",
                    "offset": "CLOSE_TODAY",
                    "quantity": 2,
                    "reason": None,
                },
            ],
        }
    ]
    assert b["order_ids"] == []
    assert b["auto_orders"] == [
        {
            "parent_order_id": "final",
            "quantity": 3,
            "refused_quantity": 3,
            "reason": "daily limit",
            "children": [],
        }
    ]
    assert refused == [("final", "automatic refused quantity 3: daily limit")]
