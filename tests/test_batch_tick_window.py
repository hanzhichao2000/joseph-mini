"""Independent in-memory days are admitted before one checked window is exposed."""

from dataclasses import replace
from datetime import timedelta

import pytest
from joseph_dal import CoverageCell
from test_batch_tick_memory import PIN, B, Source, T, encode, identity

from joseph_mini.batch_tick_memory import TickMemoryDay, admit_tick_window

DAY2_PIN = "77129a842dc4185854af58052ad3e3e3f16362720de767c2b6fc3889fa62f506"
ALTERED_PIN = "4bda5c2ea29fbb0e3ca63b44bc9a7e9f73d41d38d121e8e694b988197450c504"


class SecondDay(Source):
    def __init__(self, *, alter=False):
        super().__init__()
        self.alter = alter

    def rows(self, demand):
        for cell, stamp, row in super().rows(demand):
            day = cell.day + timedelta(days=1)
            for key in ("event_at", "received_at", "available_at"):
                row[key] += timedelta(days=1)
            row["trading_day"] = day
            if self.alter:
                row["depth"] += 10
            yield CoverageCell(cell.capability_id, day, cell.symbol), stamp + timedelta(days=1), row


def calendar(*, symbol, at):
    return at.date()


def plans(*, second_pin=DAY2_PIN, alter=False):
    later = T + timedelta(days=1)
    return (
        TickMemoryDay(identity(), T, T + timedelta(seconds=1), Source()),
        TickMemoryDay(
            replace(identity(), revision=second_pin, day=later.date()),
            later,
            later + timedelta(seconds=1),
            SecondDay(alter=alter),
        ),
    )


def admit(*, second_pin=DAY2_PIN, alter=False):
    return admit_tick_window(
        plans(second_pin=second_pin, alter=alter),
        expected_days=(T.date(), (T + timedelta(days=1)).date()),
        encode=encode,
        trading_day_at=calendar,
    )


def capabilities():
    pytest.importorskip("joseph_trading_gw.checked")
    from inspect import signature

    from joseph_mini.oms.run_clock import RunClockQueue

    if "after_ticks" not in signature(RunClockQueue.drain).parameters:
        pytest.skip("requires clock group reconciliation")


def test_two_days_keep_distinct_pins_and_one_source_sequence():
    capabilities()
    admitted = admit()
    assert tuple(item.revision for item in admitted.identities) == (PIN, DAY2_PIN)
    queue = admitted.schedule()
    cursor = admitted()
    groups = [cursor.next_group(until=T + timedelta(days=2)) for _ in range(4)]
    assert [group.ticks[-1].sequence for group in groups] == [1, 3, 1, 3]
    assert [group.ticks[0].sequence for group in groups] == [0, 2, 0, 2]
    assert queue.peek().payload.sequence == 0
    with pytest.raises(AttributeError):
        admitted.identities = ()


def test_second_bad_pin_revokes_first_day_before_queue_is_published(monkeypatch):
    capabilities()
    import joseph_mini.batch_tick_memory as module

    original = module.admit_tick_memory
    first = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        first.append(result)
        return result

    monkeypatch.setattr(module, "admit_tick_memory", capture)
    with pytest.raises(ValueError, match="expected pin"):
        admit(second_pin="0" * 64)
    assert len(first) == 1
    with pytest.raises(ValueError, match="has failed"):
        first[0].schedule()
    with pytest.raises(ValueError, match="has failed"):
        first[0]()


def test_invalid_day_plan_is_rejected_before_source_rows():
    capabilities()

    class Never(Source):
        def rows(self, demand):
            raise AssertionError("source read")

    first, second = plans()
    invalid = (replace(first, source=Never()), second)
    with pytest.raises(ValueError, match="ordered"):
        admit_tick_window(
            invalid,
            expected_days=(first.identity.day, first.identity.day),
            encode=encode,
            trading_day_at=calendar,
        )


def test_window_rejects_tick_outside_planned_boundary():
    capabilities()
    first, second = plans()
    first = replace(first, end=T + timedelta(microseconds=1))
    with pytest.raises(ValueError, match="crosses"):
        admit_tick_window(
            (first, second),
            expected_days=(first.identity.day, second.identity.day),
            encode=encode,
            trading_day_at=calendar,
        )


def test_future_input_change_does_not_change_first_day_trace():
    capabilities()
    from joseph_mini.batch_tick_clock import drain_tick_clock

    def prefix(alter):
        admitted = admit(second_pin=ALTERED_PIN if alter else DAY2_PIN, alter=alter)
        queue, cursor = admitted.schedule(), None
        cursor = admitted()
        trace = []

        class Session:
            def advance(self, *, until):
                while (group := cursor.next_group(until=until)) is not None:
                    trace.append(("group", tuple(t.sequence for t in group.ticks)))

        end = T + timedelta(seconds=1)
        queue.advance_watermark(end)
        drain_tick_clock(
            queue,
            session=Session(),
            on_tick=lambda event: trace.append(
                ("tick", event.payload.symbol, event.source_sequence)
            ),
            reconcile=lambda at: None,
            step=lambda at: trace.append(("step", at)),
            until=end,
        )
        assert queue.peek().clock > end
        return trace

    assert prefix(False) == prefix(True)


def test_same_checked_session_partial_overnight_and_final_cancel(monkeypatch):
    capabilities()
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from joseph_api.execution import ExecutionReport, OrderCommand

    from joseph_mini.batch_tick_clock import drain_tick_clock

    admitted = admit()
    queue = admitted.schedule()
    reports, steps = [], []

    class Plugin:
        gateway_id = "example"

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
            return T

        def match_group(self, group, *, eligible):
            if "b" in eligible:
                row = next(t for t in reversed(group.ticks) if t.symbol == B)
                self.pending.append(
                    ExecutionReport(
                        report_id=f"fill-{row.visible_at.isoformat()}",
                        order_id="b",
                        gateway_id=self.gateway_id,
                        kind="fill",
                        venue_clock=row.visible_at,
                        quantity=1,
                        price=100,
                        fee=2,
                        trading_day=row.visible_at.date(),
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
    end1 = T + timedelta(seconds=1)
    end2 = T + timedelta(days=1, seconds=1)
    session = checked.open_checked_session(
        "example",
        config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", T, end2),
        source_factory=admitted,
        plugin_params={},
    )
    session.submit(
        OrderCommand(
            order_id="b", symbol=B, side="BUY", offset="OPEN", type="MARKET", quantity=4, as_of=T
        ),
        submitted_at=T,
    )

    def reconcile(at):
        reports.extend(session.reports())

    queue.advance_watermark(end1)
    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: None,
        reconcile=reconcile,
        step=steps.append,
        until=end1,
    )
    assert [r.quantity for r in reports] == [1]
    assert queue.peek().clock > end1
    queue.advance_watermark(end2)
    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: None,
        reconcile=reconcile,
        step=steps.append,
        until=end2,
    )
    assert [r.quantity for r in reports] == [1, 1, 1]
    session.finish()
    assert [report.reason for report in session.reports()] == ["window end"]
    assert len(steps) == 4


def test_raw_groups_cannot_forge_an_admitted_input():
    from joseph_mini.batch_tick_memory import AdmittedTickMemory

    with pytest.raises(ValueError, match="must come from admission"):
        AdmittedTickMemory((), ())


def test_second_day_session_gap_revokes_first_day_before_queue_or_bad_encoding(monkeypatch):
    capabilities()
    from joseph_dal import admit_memory

    import joseph_mini.batch_tick_memory as module

    class BadSecondDay(SecondDay):
        def rows(self, demand):
            for cell, stamp, row in super().rows(demand):
                if row["sequence"] >= 2:
                    row["available_at"] = T + timedelta(days=1, seconds=2)
                yield cell, stamp, row

    first, second = plans()
    source = BadSecondDay()
    demand = [
        CoverageCell(second.identity.capability, second.identity.day, symbol)
        for symbol in second.identity.symbols
    ]
    pin = admit_memory(demand, source).revisions[0].record.revision_id
    second = replace(
        second,
        identity=replace(second.identity, revision=pin),
        source=source,
        end=second.end + timedelta(seconds=2),
    )
    captured = []
    encoded = []
    original = module.admit_tick_memory

    def capture(*args, **kwargs):
        item = original(*args, **kwargs)
        captured.append(item)
        return item

    def exact_calendar(*, symbol, at):
        if at == T + timedelta(days=1, seconds=2):
            raise ValueError("clock outside trading session")
        return at.date()

    monkeypatch.setattr(module, "admit_tick_memory", capture)
    with pytest.raises(ValueError, match="outside trading session"):
        admit_tick_window(
            (first, second),
            expected_days=(first.identity.day, second.identity.day),
            encode=lambda row: encoded.append(row["trading_day"]) or b"ok",
            trading_day_at=exact_calendar,
        )
    assert encoded and set(encoded) == {first.identity.day}
    assert len(captured) == 1
    with pytest.raises(ValueError, match="has failed"):
        captured[0].schedule()
    with pytest.raises(ValueError, match="has failed"):
        captured[0]()
