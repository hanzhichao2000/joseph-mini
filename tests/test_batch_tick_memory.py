"""In-memory two-contract input uses real DAL admission and a separately pinned digest."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from joseph_dal import CapabilityDeclaration, CoverageCell, admit_memory

from joseph_mini.batch_tick_memory import TickMemoryIdentity, admit_tick_memory

T = datetime(2026, 1, 2, 10, tzinfo=UTC)
A, B = "CFFEX.IF2502", "CFFEX.IH2502"
PIN = "3641dadf65f93ac40bb64104bc9eb540c75f580fe5601a74e271ede8de852588"


class Source:
    provider_id = "fixture"
    availability = "observed"
    allow_multiple_rows = True
    declaration = CapabilityDeclaration(
        capability_id="example-ticks",
        source="synthetic",
        schema_version="tick-v1",
        history_mode="by_date",
    )

    def __init__(self, mutate=lambda cell, row: (cell, row)):
        self.mutate = mutate

    def rows(self, demand):
        for seq, symbol in enumerate((B, A, A, B)):
            t = T + timedelta(seconds=seq // 2)
            cell = CoverageCell("example-ticks", T.date(), symbol)
            row = {
                "symbol": symbol,
                "sequence": seq,
                "event_at": t,
                "received_at": t,
                "available_at": t,
                "depth": seq + 1,
                "trading_day": T.date(),
            }
            cell, row = self.mutate(cell, row)
            yield cell, t, row


def identity():
    return TickMemoryIdentity(
        "example-ticks",
        PIN,
        "synthetic",
        "tick-v1",
        "fixture",
        T.date(),
        frozenset((A, B)),
        "observed",
    )


def trading_day_at(*, symbol, at):
    return T.date()


def encode(row):
    return str(row["depth"]).encode()


def require_checked():
    pytest.importorskip("joseph_trading_gw.checked")


def test_memory_admission_restores_original_source_order_and_one_cursor():
    require_checked()
    demand = [CoverageCell("example-ticks", T.date(), x) for x in (A, B)]
    evidence = admit_memory(demand, Source())
    assert [row["sequence"] for _, row in evidence.events()] == [1, 0, 2, 3]
    assert evidence.revisions[0].record.revision_id == PIN
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    admitted.schedule()
    cursor = admitted()
    first = cursor.next_group(until=T)
    assert [(t.symbol, t.sequence) for t in first.ticks] == [(B, 0), (A, 1)]
    assert cursor.next_group(until=T) is None
    second = cursor.next_group(until=T + timedelta(seconds=1))
    assert [(t.symbol, t.sequence) for t in second.ticks] == [(A, 2), (B, 3)]
    assert cursor.next_group(until=T + timedelta(seconds=1)) is None
    with pytest.raises(ValueError, match="completed schedule"):
        admitted()


@pytest.mark.parametrize(
    "field,value",
    [
        ("revision", "0" * 64),
        ("source", "wrong"),
        ("schema", "wrong"),
        ("provider", "wrong"),
        ("availability", "wrong"),
        ("symbols", frozenset((A,))),
    ],
)
def test_identity_mismatch_is_rejected(field, value):
    require_checked()
    with pytest.raises(ValueError):
        admit_tick_memory(
            replace(identity(), **{field: value}),
            Source(),
            encode=encode,
            trading_day_at=trading_day_at,
        )


def test_mismatched_row_and_cell_are_rejected_before_dal_loses_the_cell():
    require_checked()

    def mutate(cell, row):
        row["symbol"] = A if cell.symbol == B else B
        return cell, row

    with pytest.raises(ValueError, match="coverage cell"):
        admit_tick_memory(identity(), Source(mutate), encode=encode, trading_day_at=trading_day_at)


def test_conflicting_sequences_are_rejected():
    require_checked()

    def mutate(cell, row):
        row["sequence"] = 0
        return cell, row

    with pytest.raises(ValueError, match="sequence"):
        admit_tick_memory(identity(), Source(mutate), encode=encode, trading_day_at=trading_day_at)


def test_gap_in_source_sequence_is_rejected_even_with_matching_pin():
    require_checked()

    def mutate(cell, row):
        row["sequence"] += 1 if row["sequence"] >= 2 else 0
        return cell, row

    source = Source(mutate)
    cells = [CoverageCell("example-ticks", T.date(), x) for x in (A, B)]
    pin = admit_memory(cells, source).revisions[0].record.revision_id
    with pytest.raises(ValueError, match="sequence has gaps"):
        admit_tick_memory(
            replace(identity(), revision=pin), source, encode=encode, trading_day_at=trading_day_at
        )


def test_receipt_group_with_inconsistent_visibility_is_rejected():
    require_checked()

    def mutate(cell, row):
        if row["sequence"] == 1:
            row["available_at"] += timedelta(microseconds=1)
        return cell, row

    source = Source(mutate)
    cells = [CoverageCell("example-ticks", T.date(), x) for x in (A, B)]
    pin = admit_memory(cells, source).revisions[0].record.revision_id
    with pytest.raises(ValueError, match="incompatible visibility"):
        admit_tick_memory(
            replace(identity(), revision=pin), source, encode=encode, trading_day_at=trading_day_at
        )


def test_unknown_checked_session_fails_before_source_access(monkeypatch):
    import joseph_mini.batch_tick_memory as module

    real_import = module.import_module

    def no_checked(name):
        if name == "joseph_trading_gw.checked":
            raise ImportError("unavailable")
        return real_import(name)

    monkeypatch.setattr(module, "import_module", no_checked)

    class Never(Source):
        def rows(self, demand):
            raise AssertionError("source read")

    with pytest.raises(ValueError, match="unavailable"):
        admit_tick_memory(identity(), Never(), encode=encode, trading_day_at=trading_day_at)


def test_same_admitted_input_drives_checked_session_and_prefix_clock(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from inspect import signature

    from joseph_mini.batch_tick_clock import drain_tick_clock
    from joseph_mini.oms.run_clock import RunClockQueue

    if "after_ticks" not in signature(RunClockQueue.drain).parameters:
        pytest.skip("requires clock group reconciliation")
    trace = []

    class Plugin:
        gateway_id = "example"

        def submit_checked(self, command, *, submitted_at):
            pass

        def cancel_checked(self, order_id, *, reason, cancelled_at):
            pass

        def activation_at(self, order_id):
            return None

        def match_group(self, group, *, eligible):
            trace.append(("match", group.ticks[-1].sequence))

        def drain_reports(self):
            return iter(())

    def factory(**kwargs):
        return Plugin()

    factory.checked_tick_v1 = True
    monkeypatch.setattr(checked, "discover_gateways", lambda: {"example": factory})
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    queue.close_input()
    session = checked.open_checked_session(
        "example",
        config=checked.CheckedConfig(
            "tick", "next_fresh_tick", "microsecond", T, T + timedelta(seconds=1)
        ),
        source_factory=admitted,
        plugin_params={},
    )
    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: trace.append(("tick", event.source_sequence)),
        reconcile=lambda at: list(session.reports()),
        step=lambda at: trace.append(("step", at)),
    )
    assert trace == [
        ("tick", 0),
        ("tick", 1),
        ("match", 1),
        ("step", T),
        ("tick", 2),
        ("tick", 3),
        ("match", 3),
        ("step", T + timedelta(seconds=1)),
    ]
    with pytest.raises(ValueError, match="exclusively owned queue"):
        admitted.schedule(queue)


def test_missing_sequence_is_rejected():
    require_checked()

    def mutate(cell, row):
        row.pop("sequence")
        return cell, row

    with pytest.raises(ValueError, match="sequence"):
        admit_tick_memory(identity(), Source(mutate), encode=encode, trading_day_at=trading_day_at)


def test_row_receipt_must_match_admitted_stamp():
    require_checked()

    def mutate(cell, row):
        row["received_at"] += timedelta(microseconds=1)
        return cell, row

    source = Source(mutate)
    cells = [CoverageCell("example-ticks", T.date(), x) for x in (A, B)]
    pin = admit_memory(cells, source).revisions[0].record.revision_id
    with pytest.raises(ValueError, match="receipt"):
        admit_tick_memory(
            replace(identity(), revision=pin), source, encode=encode, trading_day_at=trading_day_at
        )


def test_trading_day_must_match_independent_calendar():
    require_checked()
    with pytest.raises(ValueError, match="trading day"):
        admit_tick_memory(
            identity(),
            Source(),
            encode=encode,
            trading_day_at=lambda **kwargs: T.date() + timedelta(days=1),
        )


def test_wrong_trading_day_in_row_is_rejected():
    require_checked()

    def mutate(cell, row):
        row["trading_day"] = T.date() + timedelta(days=1)
        return cell, row

    with pytest.raises(ValueError, match="trading day"):
        admit_tick_memory(identity(), Source(mutate), encode=encode, trading_day_at=trading_day_at)


def test_overnight_receipt_uses_calendar_trading_day():
    require_checked()

    class Overnight(Source):
        def rows(self, demand):
            for cell, stamp, row in super().rows(demand):
                for field in ("event_at", "received_at", "available_at"):
                    row[field] -= timedelta(days=1)
                yield cell, stamp - timedelta(days=1), row

    source = Overnight()
    cells = [CoverageCell("example-ticks", T.date(), x) for x in (A, B)]
    pin = admit_memory(cells, source).revisions[0].record.revision_id
    admitted = admit_tick_memory(
        replace(identity(), revision=pin), source, encode=encode, trading_day_at=trading_day_at
    )
    admitted.schedule()
    assert (
        admitted().next_group(until=T - timedelta(days=1)).ticks[0].received_at.date() != T.date()
    )


def test_encoder_cannot_mutate_admitted_row():
    require_checked()

    def encoder(row):
        row["symbol"] = "different"
        return b"value"

    with pytest.raises(TypeError):
        admit_tick_memory(identity(), Source(), encode=encoder, trading_day_at=trading_day_at)


def test_external_queue_is_refused_without_partial_write_and_input_is_poisoned():
    require_checked()
    from joseph_mini.oms.run_clock import RunClockQueue

    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    foreign = RunClockQueue(watermarked=True)
    foreign.push(T, "tick", 1, "preexisting")
    with pytest.raises(ValueError, match="exclusively owned"):
        admitted.schedule(foreign)
    assert foreign.peek().payload == "preexisting"
    with pytest.raises(ValueError, match="has failed"):
        admitted()
    with pytest.raises(ValueError, match="has failed"):
        admitted.schedule()


def test_open_before_schedule_fails_closed():
    require_checked()
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    with pytest.raises(ValueError, match="completed schedule"):
        admitted()
    with pytest.raises(ValueError, match="has failed"):
        admitted.schedule()


def test_schedule_failure_never_publishes_partial_queue(monkeypatch):
    require_checked()
    from joseph_mini.oms import run_clock

    created = []

    class BrokenQueue:
        def __init__(self, *, watermarked):
            self.items = []
            created.append(self)

        def drain(self, on_event, on_step, *, until=None, before_event=None, after_ticks=None):
            pass

        def push(self, *args):
            if self.items:
                raise ValueError("duplicate")
            self.items.append(args)

    monkeypatch.setattr(run_clock, "RunClockQueue", BrokenQueue)
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    with pytest.raises(ValueError, match="duplicate"):
        admitted.schedule()
    assert len(created[0].items) == 1
    with pytest.raises(ValueError, match="has failed"):
        admitted()
    with pytest.raises(ValueError, match="has failed"):
        admitted.schedule()


def test_failure_after_source_open_revokes_both_cursor_and_owned_queue():
    require_checked()
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    cursor = admitted()
    with pytest.raises(ValueError, match="exclusively owned"):
        admitted.schedule(object())
    with pytest.raises(ValueError, match="has failed"):
        cursor.next_group(until=T)
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()
    with pytest.raises(ValueError, match="has failed"):
        queue.advance_watermark(T)


def test_failed_queue_callback_revokes_cursor_and_remaining_schedule():
    require_checked()
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    cursor = admitted()
    queue.close_input()

    def fail(event):
        raise RuntimeError("day failed")

    with pytest.raises(RuntimeError, match="day failed"):
        queue.drain(fail, lambda at: None)
    with pytest.raises(ValueError, match="has failed"):
        cursor.next_group(until=T)
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()


def test_owned_queue_and_cursor_survive_separate_watermarks():
    require_checked()
    from inspect import signature

    from joseph_mini.batch_tick_clock import drain_tick_clock
    from joseph_mini.oms.run_clock import RunClockQueue

    if "after_ticks" not in signature(RunClockQueue.drain).parameters:
        pytest.skip("requires clock group reconciliation")
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    cursor = admitted()
    matched, seen = [], []

    class Session:
        def advance(self, *, until):
            while (group := cursor.next_group(until=until)) is not None:
                matched.append(group.ticks[-1].sequence)

    session = Session()
    queue.advance_watermark(T)
    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: seen.append(event.source_sequence),
        reconcile=lambda at: None,
        step=lambda at: None,
        until=T,
    )
    assert seen == [0, 1] and matched == [1]
    later = T + timedelta(seconds=1)
    queue.advance_watermark(later)
    drain_tick_clock(
        queue,
        session=session,
        on_tick=lambda event: seen.append(event.source_sequence),
        reconcile=lambda at: None,
        step=lambda at: None,
        until=later,
    )
    assert seen == [0, 1, 2, 3] and matched == [1, 3]


def test_old_clock_rejected_before_scheduling_and_source_open(monkeypatch):
    require_checked()
    from joseph_mini.oms import run_clock

    pushes = []

    class OldQueue:
        def __init__(self, *, watermarked):
            pass

        def drain(self, on_event, on_step, *, until=None):
            pass

        def push(self, *args):
            pushes.append(args)

    monkeypatch.setattr(run_clock, "RunClockQueue", OldQueue)
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    with pytest.raises(ValueError, match="group hooks are unavailable"):
        admitted.schedule()
    assert pushes == []
    with pytest.raises(ValueError, match="has failed"):
        admitted()


def test_caught_input_failure_inside_callback_stops_queue_before_step():
    require_checked()
    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    cursor = admitted()
    queue.close_input()
    steps = []

    def event_callback(event):
        try:
            admitted.schedule(object())
        except ValueError:
            pass

    with pytest.raises(ValueError, match="has failed"):
        queue.drain(event_callback, steps.append)
    assert steps == []
    with pytest.raises(ValueError, match="has failed"):
        cursor.next_group(until=T)


class SessionClockSource(Source):
    def __init__(self, clocks):
        super().__init__()
        self.clocks = clocks

    def rows(self, demand):
        for cell, _, row in super().rows(demand):
            if row["sequence"] >= 2:
                row.update(self.clocks)
            yield cell, row["received_at"], row


def session_calendar(*, symbol, at):
    assert symbol in (A, B)
    if T <= at <= T + timedelta(seconds=1):
        return T.date()
    if T + timedelta(seconds=3) <= at <= T + timedelta(seconds=4):
        return T.date()
    raise ValueError("clock outside trading session")


def admit_session_source(source, calendar=session_calendar, encoder=encode):
    cells = [CoverageCell("example-ticks", T.date(), symbol) for symbol in (A, B)]
    pin = admit_memory(cells, source).revisions[0].record.revision_id
    return admit_tick_memory(
        replace(identity(), revision=pin), source, encode=encoder, trading_day_at=calendar
    )


@pytest.mark.parametrize("field", ["event_at", "received_at", "available_at"])
def test_memory_rejects_each_clock_in_session_gap_before_encoding(field):
    require_checked()
    encoded = []
    source = SessionClockSource({field: T + timedelta(seconds=2)})
    with pytest.raises(ValueError, match="outside trading session"):
        admit_session_source(source, encoder=lambda row: encoded.append(row) or b"ok")
    assert encoded == []


@pytest.mark.parametrize("field", ["event_at", "received_at", "available_at"])
def test_memory_rejects_each_clock_resolved_to_wrong_trading_day(field):
    require_checked()
    target = T + timedelta(seconds=4)
    source = SessionClockSource({field: target})
    encoded = []

    def wrong_day(*, symbol, at):
        day = session_calendar(symbol=symbol, at=at)
        return day + timedelta(days=1) if at == target else day

    with pytest.raises(ValueError, match="trading day"):
        admit_session_source(source, calendar=wrong_day, encoder=lambda row: encoded.append(row))
    assert encoded == []


@pytest.mark.parametrize(
    "at", [T, T + timedelta(seconds=1), T + timedelta(seconds=3), T + timedelta(seconds=4)]
)
def test_memory_accepts_exact_session_boundaries(at):
    require_checked()
    source = SessionClockSource({"event_at": at, "received_at": at, "available_at": at})
    admitted = admit_session_source(source)
    admitted.schedule()
    cursor = admitted()
    first = cursor.next_group(until=T)
    assert first is not None
    if at == T:
        assert len(first.ticks) == 4
    else:
        assert cursor.next_group(until=at).ticks[0].visible_at == at


def test_memory_accepts_delayed_visibility_in_later_session():
    require_checked()
    source = SessionClockSource(
        {
            "event_at": T + timedelta(seconds=1),
            "received_at": T + timedelta(seconds=3),
            "available_at": T + timedelta(seconds=4),
        }
    )
    admitted = admit_session_source(source)
    admitted.schedule()
    cursor = admitted()
    assert cursor.next_group(until=T) is not None
    assert cursor.next_group(until=T + timedelta(seconds=3)) is None
    assert cursor.next_group(until=T + timedelta(seconds=4)).ticks[0].visible_at == T + timedelta(
        seconds=4
    )


def test_memory_checks_visible_time_separately():
    require_checked()
    calls = []

    def recording(*, symbol, at):
        calls.append((symbol, at))
        return session_calendar(symbol=symbol, at=at)

    source = SessionClockSource(
        {
            "event_at": T + timedelta(seconds=1),
            "received_at": T + timedelta(seconds=3),
            "available_at": T + timedelta(seconds=4),
        }
    )
    admit_session_source(source, calendar=recording)
    assert calls[-4:] == [
        (B, T + timedelta(seconds=1)),
        (B, T + timedelta(seconds=3)),
        (B, T + timedelta(seconds=4)),
        (B, T + timedelta(seconds=4)),
    ]


@pytest.mark.parametrize("availability", ["night_close", "day_open"])
def test_memory_accepts_overnight_trading_day_across_natural_dates(availability):
    require_checked()
    midnight = T.replace(hour=0)
    night_open = midnight - timedelta(hours=3)
    night_close = midnight + timedelta(hours=1)
    visible = night_close if availability == "night_close" else T

    class Overnight(Source):
        def rows(self, demand):
            for cell, _, row in super().rows(demand):
                row.update(event_at=night_open, received_at=midnight, available_at=visible)
                yield cell, midnight, row

    def calendar(*, symbol, at):
        assert symbol in (A, B)
        if night_open <= at <= night_close or T <= at <= T + timedelta(seconds=1):
            return T.date()
        raise ValueError("clock outside trading session")

    source = Overnight()
    admitted = admit_session_source(source, calendar=calendar)
    admitted.schedule()
    tick = admitted().next_group(until=visible).ticks[0]
    assert tick.event_at.date() != T.date()
    assert tick.received_at.date() == T.date()
    assert tick.visible_at == visible


def test_memory_rejects_overnight_clock_just_after_close():
    require_checked()
    midnight = T.replace(hour=0)
    night_open = midnight - timedelta(hours=3)
    night_close = midnight + timedelta(hours=1)

    class Overnight(Source):
        def rows(self, demand):
            for cell, _, row in super().rows(demand):
                row.update(
                    event_at=night_open,
                    received_at=midnight,
                    available_at=night_close + timedelta(microseconds=1),
                )
                yield cell, midnight, row

    def calendar(*, symbol, at):
        if night_open <= at <= night_close:
            return T.date()
        raise ValueError("clock outside trading session")

    encoded = []
    with pytest.raises(ValueError, match="outside trading session"):
        admit_session_source(
            Overnight(), calendar=calendar, encoder=lambda row: encoded.append(row)
        )
    assert encoded == []


def test_memory_rejects_overnight_receipt_mapped_to_previous_day():
    require_checked()
    midnight = T.replace(hour=0)
    night_open = midnight - timedelta(hours=3)
    night_close = midnight + timedelta(hours=1)

    class Overnight(Source):
        def rows(self, demand):
            for cell, _, row in super().rows(demand):
                row.update(event_at=night_open, received_at=midnight, available_at=night_close)
                yield cell, midnight, row

    def wrong_day(*, symbol, at):
        assert symbol in (A, B)
        return T.date() - timedelta(days=1) if at == midnight else T.date()

    encoded = []
    with pytest.raises(ValueError, match="trading day"):
        admit_session_source(
            Overnight(), calendar=wrong_day, encoder=lambda row: encoded.append(row)
        )
    assert encoded == []
