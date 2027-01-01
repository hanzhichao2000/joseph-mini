from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from joseph_mini.oms import (
    BarInput,
    InputRequirement,
    RunClockError,
    RunClockQueue,
    SessionWindow,
    TimerDecision,
    TimerReplay,
    TimerReplayError,
    TimerSubscription,
    TradingSessions,
)

ZONE = ZoneInfo("Asia/Shanghai")
MINUTE = timedelta(minutes=1)
NIGHT_SESSIONS = TradingSessions(
    "Asia/Shanghai",
    (
        SessionWindow(time(21), time(23), previous_evening=True),
        SessionWindow(time(9), time(10, 15)),
        SessionWindow(time(10, 30), time(11, 30)),
        SessionWindow(time(13, 30), time(15)),
    ),
)
DAY_SESSIONS = TradingSessions(
    "Asia/Shanghai", (SessionWindow(time(9, 30), time(11, 30)), SessionWindow(time(13), time(15)))
)
HOLIDAYS = {date(2025, 1, d) for d in range(28, 32)} | {date(2025, 2, d) for d in range(1, 5)}


def at(day, hour, minute=0, second=0):
    return datetime.combine(day, time(hour, minute, second), tzinfo=ZONE)


def calendar(first, last, closed=frozenset(), same_day_known=frozenset()):
    """Rows known at 18:00 of the previous trading day unless listed in ``same_day_known``."""
    rows = {}
    previous = first - timedelta(days=3)
    current = first
    while current <= last:
        trading = current.weekday() < 5 and current not in closed
        known_day = current if current in same_day_known else previous
        rows[current] = (trading, at(known_day, 18))
        if trading:
            previous = current
        current += timedelta(days=1)
    return rows


class Recorder:
    def __init__(self, targets=None, fail_submit_at=None):
        self.decisions = []
        self.views = {}
        self.submits = []
        self.targets = targets or (lambda invocation: {})
        self.fail_submit_at = fail_submit_at

    def decide(self, invocation, view):
        self.decisions.append(invocation.identity)
        self.views[invocation.identity] = view
        return self.targets(invocation)

    def submit(self, clock, batch):
        if clock == self.fail_submit_at:
            self.fail_submit_at = None
            raise RuntimeError("process stopped before submission")
        self.submits.append((clock, [(inv.identity, dict(t)) for inv, t in batch]))


def replay(subscriptions, recorder, *, sessions=DAY_SESSIONS, rows=None, start, end, **kw):
    rows = rows if rows is not None else calendar(start - timedelta(days=7), end)
    return TimerReplay(
        subscriptions,
        sessions=sessions,
        calendar=rows,
        start=start,
        end=end,
        decide=recorder.decide,
        submit=recorder.submit,
        **kw,
    )


def by_status(records, status):
    return [
        (r["subscription_id"], r["boundary"], r["reason"]) for r in records if r["status"] == status
    ]


def test_pure_timer_replay_fires_each_boundary_once_across_lunch_night_and_holiday():
    start, end = date(2025, 1, 27), date(2025, 2, 5)
    subs = [
        TimerSubscription("every-30m", "periodic", every=timedelta(minutes=30)),
        TimerSubscription("before-close", "session_relative", anchor="close", offset=-5 * MINUTE),
        TimerSubscription("lunch-once", "once", at=at(start, 12)),
        TimerSubscription("holiday-once", "once", at=at(date(2025, 1, 29), 10)),
    ]
    recorder = Recorder()
    rows = calendar(date(2025, 1, 20), end, closed=HOLIDAYS)
    records = replay(subs, recorder, sessions=NIGHT_SESSIONS, rows=rows, start=start, end=end).run()

    day_fires = ["09:30", "10:00", "11:00", "11:30", "14:00", "14:30", "15:00"]
    night = [at(date(2025, 1, 24), 21, m).isoformat() for m in (30,)] + [
        at(date(2025, 1, 24), h, m).isoformat() for h, m in ((22, 0), (22, 30), (23, 0))
    ]
    expected = (
        [f"every-30m@{b}" for b in night]
        + [f"every-30m@{start.isoformat()}T{hm}:00+08:00" for hm in day_fires]
        + [f"every-30m@2025-02-05T{hm}:00+08:00" for hm in day_fires]
        + [f"before-close@{d}T14:55:00+08:00" for d in ("2025-01-27", "2025-02-05")]
    )
    assert sorted(recorder.decisions) == sorted(expected)
    assert len(recorder.decisions) == len(set(recorder.decisions))
    assert sorted(
        r["subscription_id"] + "@" + r["boundary"] for r in records if r["status"] == "fired"
    ) == sorted(expected)

    skipped = by_status(records, "skipped")
    lunch = {
        (b, reason) for s, b, reason in skipped if s == "every-30m" and b.startswith("2025-01-27T1")
    }
    assert {
        ("2025-01-27T12:00:00+08:00", "session break"),
        ("2025-01-27T12:30:00+08:00", "session break"),
        ("2025-01-27T13:00:00+08:00", "session break"),
        ("2025-01-27T13:30:00+08:00", "session endpoint excluded"),
    } <= lunch
    assert ("lunch-once", "2025-01-27T12:00:00+08:00", "session break") in skipped
    assert ("holiday-once", "2025-01-29T10:00:00+08:00", "non-trading day") in skipped
    holiday_skips = {
        b[:10] for s, b, reason in skipped if s == "every-30m" and reason == "non-trading day"
    }
    assert {d.isoformat() for d in HOLIDAYS} <= holiday_skips
    assert (
        "every-30m",
        "2025-01-27T21:00:00+08:00",
        "previous-evening session not held after a market closure",
    ) in skipped
    assert all(r["reason"] for r in records if r["status"] != "fired")
    assert [clock for clock, _ in recorder.submits] == sorted(
        {clock for clock, _ in recorder.submits}
    )


def test_calendar_known_at_is_provenance_only():
    day = date(2025, 1, 2)
    rows = calendar(date(2024, 12, 26), day, same_day_known={day})
    sub = TimerSubscription("open", "session_relative", anchor="open")
    recorder = Recorder()
    (record,) = replay([sub], recorder, rows=rows, start=day, end=day).run()
    assert recorder.decisions == ["open@2025-01-02T09:30:00+08:00"]
    assert record["status"] == "fired"
    assert record["calendar_known_at"] == "2025-01-02T18:00:00+08:00"
    with pytest.raises(TimerReplayError, match="no row for 2025-01-01"):
        replay(
            [sub],
            Recorder(),
            rows={day: (True, at(date(2024, 12, 31), 18))},
            start=date(2025, 1, 1),
            end=day,
        )


def test_cancel_and_expiry_stop_later_boundaries_with_reason():
    day = date(2025, 1, 2)
    subs = [
        TimerSubscription("a", "once", at=at(day, 10)),
        TimerSubscription("b", "periodic", every=timedelta(hours=1)),
        TimerSubscription("c", "periodic", every=timedelta(hours=1), expires_at=at(day, 11)),
    ]
    recorder = Recorder(
        lambda inv: TimerDecision(cancel=("b",)) if inv.subscription_id == "a" else {}
    )
    records = replay(subs, recorder, start=day, end=day).run()
    fired = {
        (r["subscription_id"], r["boundary"][11:16]) for r in records if r["status"] == "fired"
    }
    assert fired == {("a", "10:00"), ("c", "10:30")}
    cancelled = {(s, b[11:16], reason) for s, b, reason in by_status(records, "cancelled")}
    assert ("b", "10:30", "cancelled at 2025-01-02T10:00:00+08:00") in cancelled
    assert ("b", "11:30", "cancelled at 2025-01-02T10:00:00+08:00") in cancelled
    assert ("c", "11:30", "subscription expired") in cancelled
    assert ("c", "14:30", "subscription expired") in cancelled


def test_cancel_carries_into_a_later_window_sharing_the_ledger():
    first, second = date(2025, 1, 2), date(2025, 1, 3)
    subs = [
        TimerSubscription("a", "once", at=at(first, 10)),
        TimerSubscription("b", "periodic", every=timedelta(hours=1)),
    ]
    recorder = Recorder(
        lambda inv: TimerDecision(cancel=("b",)) if inv.subscription_id == "a" else {}
    )
    rows = calendar(first - timedelta(days=7), second)
    window = replay(subs, recorder, rows=rows, start=first, end=first)
    window.run()
    records = replay(
        subs, recorder, rows=rows, start=second, end=second, ledger=window.ledger
    ).run()
    assert [name for name, _, _ in by_status(records, "fired")] == ["a"]
    assert recorder.decisions == ["a@2025-01-02T10:00:00+08:00"]
    assert {reason for _, _, reason in by_status(records, "cancelled")} == {
        "cancelled at 2025-01-02T10:00:00+08:00"
    }


def test_resolved_symbols_gate_readiness_targets_and_scope():
    day = date(2025, 1, 2)
    contract = {"IF": "IF2503"}

    def resolve(symbol, invocation):
        return contract.get(symbol, symbol)

    entry = TimerSubscription(
        "entry", "once", at=at(day, 13, 1), requires=(InputRequirement("IF", MINUTE),)
    )
    bars = [BarInput("IF2506", MINUTE, at(day, 13, 1), 1.0, 1.0)]
    with pytest.raises(TimerReplayError, match=r"required input IF \(IF2503\)"):
        replay([entry], Recorder(), start=day, end=day, bars=bars, resolve=resolve).run()
    bars.append(BarInput("IF2503", MINUTE, at(day, 13, 1), 1.0, 1.0, at(day, 13, 2)))
    with pytest.raises(TimerReplayError, match=r"required input IF \(IF2503\)"):
        replay([entry], Recorder(), start=day, end=day, bars=bars, resolve=resolve).run()
    bars[-1] = BarInput("IF2503", MINUTE, at(day, 13, 1), 1.0, 1.0)
    target = TimerSubscription("entry", "once", at=at(day, 13, 1), on_missing_input="skip")
    recorder = Recorder(lambda inv: {"IF": 0.5, "IH": 0.5})
    records = replay(
        [target],
        recorder,
        start=day,
        end=day,
        bars=bars,
        resolve=resolve,
        target_interval=MINUTE,
    ).run()
    assert by_status(records, "skipped") == [
        (
            "entry",
            "2025-01-02T13:01:00+08:00",
            "target IH 0:01:00 ending 2025-01-02T13:01:00+08:00 missing at 2025-01-02T13:01:00+08:00",
        )
    ]
    assert recorder.submits == []
    subs = [
        TimerSubscription("entry", "once", at=at(day, 13, 1)),
        TimerSubscription("risk", "once", at=at(day, 13, 1), scope=("IF2503",)),
    ]
    recorder = Recorder(lambda inv: {"IF": 1.0} if inv.subscription_id == "entry" else {})
    with pytest.raises(TimerReplayError, match="overlapping managed scope for IF2503"):
        replay(subs, recorder, start=day, end=day, resolve=resolve).run()
    subs[1] = TimerSubscription("risk", "once", at=at(day, 13, 1), scope=("IF2506",))
    recorder = Recorder(lambda inv: {"IF": 1.0} if inv.subscription_id == "entry" else {})
    replay(subs, recorder, start=day, end=day, resolve=resolve).run()
    assert [batch for _, batch in recorder.submits] == [
        [("entry@2025-01-02T13:01:00+08:00", {"IF": 1.0}), ("risk@2025-01-02T13:01:00+08:00", {})]
    ]


def test_cancel_survives_restart_before_submission():
    day = date(2025, 1, 2)
    subs = [
        TimerSubscription("a", "once", at=at(day, 10)),
        TimerSubscription("b", "periodic", every=timedelta(hours=1)),
    ]

    def decide(inv):
        if inv.subscription_id == "a":
            return TimerDecision(targets={"X": 1.0}, cancel=("b",))
        return {}

    first = Recorder(decide, fail_submit_at=at(day, 10))
    run = replay(subs, first, start=day, end=day)
    with pytest.raises(RuntimeError, match="before submission"):
        run.run()
    saved = {key: dict(value) for key, value in run.ledger.items()}
    assert saved["a@2025-01-02T10:00:00+08:00"]["cancel"] == ["b"]

    second = Recorder(decide)
    records = replay(subs, second, start=day, end=day, ledger=saved).run()
    assert [d for d in second.decisions if d.startswith("b@")] == []
    later = {
        (r["boundary"][11:16], r["status"], r["reason"])
        for r in records
        if r["subscription_id"] == "b" and r["boundary"][11:16] > "10:00"
    }
    reason = "cancelled at 2025-01-02T10:00:00+08:00"
    expected = {(t, "cancelled", reason) for t in ("10:30", "11:30", "13:30", "14:30")}
    assert later == expected | {("12:30", "skipped", "session break")}
    submitted = [ident for _, batch in second.submits for ident, _ in batch]
    assert submitted == ["a@2025-01-02T10:00:00+08:00"]


def test_unknown_cancel_fails_again_on_restart_without_submitting():
    day = date(2025, 1, 2)
    sub = TimerSubscription("a", "once", at=at(day, 10))

    def decide(inv):
        return TimerDecision(targets={"X": 1.0}, cancel=("missing",))

    first = Recorder(decide)
    run = replay([sub], first, start=day, end=day)
    with pytest.raises(TimerReplayError, match="unknown subscription missing"):
        run.run()
    saved = {key: dict(value) for key, value in run.ledger.items()}
    assert saved["a@2025-01-02T10:00:00+08:00"]["status"] == "failed"

    second = Recorder(decide)
    with pytest.raises(TimerReplayError, match="unknown subscription missing"):
        replay([sub], second, start=day, end=day, ledger=saved).run()
    assert first.submits == second.submits == []
    assert second.decisions == []


def test_restart_between_decision_and_submission_neither_misses_nor_repeats():
    day = date(2025, 1, 2)
    sub = TimerSubscription("hourly", "periodic", every=timedelta(hours=1))
    targets = lambda inv: {"IF2506": float(inv.boundary.hour)}
    first = Recorder(targets, fail_submit_at=at(day, 11, 30))
    run = replay([sub], first, start=day, end=day)
    with pytest.raises(RuntimeError, match="before submission"):
        run.run()
    saved = {key: dict(value) for key, value in run.ledger.items()}
    assert saved["hourly@2025-01-02T11:30:00+08:00"]["status"] == "fired"
    assert saved["hourly@2025-01-02T11:30:00+08:00"]["submitted"] is False

    second = Recorder(targets)
    resumed = replay([sub], second, start=day, end=day, ledger=saved)
    resumed.run()
    assert not set(first.decisions) & set(second.decisions)
    submitted = [ident for _, batch in first.submits + second.submits for ident, _ in batch]
    assert sorted(submitted) == sorted(first.decisions + second.decisions)
    assert len(submitted) == len(set(submitted)) == 4
    assert (
        at(day, 11, 30),
        [("hourly@2025-01-02T11:30:00+08:00", {"IF2506": 11.0})],
    ) in second.submits

    third = Recorder(targets)
    replay([sub], third, start=day, end=day, ledger=dict(resumed.ledger)).run()
    assert third.decisions == [] and third.submits == []


def bars(symbols, minutes, day=date(2025, 1, 2), known=None):
    known = known or {}
    return [
        BarInput(
            s,
            MINUTE,
            at(day, 13, m),
            open=100.0 + m,
            close=200.0 + m,
            known_at=known.get((s, m)),
        )
        for s in symbols
        for m in minutes
    ]


def once(name, day, minute, second=0, **kw):
    return TimerSubscription(name, "once", at=at(day, 13, minute, second), **kw)


def test_five_contracts_at_one_minute_decide_once_in_any_source_order():
    day = date(2025, 1, 2)
    symbols = ["IF2502", "IF2503", "IF2506", "IF2509", "IF2512"]
    traces = []
    for ordering in (symbols, list(reversed(symbols))):
        recorder = Recorder()
        records = replay(
            [once("t", day, 1)], recorder, start=day, end=day, bars=bars(ordering, [1])
        ).run()
        assert recorder.decisions == ["t@2025-01-02T13:01:00+08:00"]
        traces.append((records, [b.symbol for b in recorder.views[recorder.decisions[0]].bars]))
    assert traces[0] == traces[1]


def test_missing_required_bar_fails_by_default_and_can_skip_without_substitution():
    day = date(2025, 1, 2)
    need = (InputRequirement("IF2506", MINUTE),)
    data = bars(["IF2506"], [1]) + bars(["IF2509"], [1, 2])
    with pytest.raises(
        TimerReplayError, match=r"IF2506 0:01:00 ending 2025-01-02T13:02:00\+08:00 missing"
    ):
        replay([once("t", day, 2, requires=need)], Recorder(), start=day, end=day, bars=data).run()

    recorder = Recorder()
    subs = [
        once("t1", day, 1, requires=need),
        once("t2", day, 2, requires=need, on_missing_input="skip"),
    ]
    records = replay(subs, recorder, start=day, end=day, bars=data).run()
    assert recorder.decisions == ["t1@2025-01-02T13:01:00+08:00"]
    first, second = records
    assert first["event_time"] == first["visible_time"] == "2025-01-02T13:01:00+08:00"
    assert first["scheduled_time"] == first["fired_time"] == "2025-01-02T13:01:00+08:00"
    assert second["status"] == "skipped" and "IF2506" in second["reason"]


def test_late_bar_enters_a_later_bucket_without_extra_decision():
    day = date(2025, 1, 2)
    need = (InputRequirement("IF2506", MINUTE),)
    data = bars(["IF2506"], [1, 2, 3], known={("IF2506", 2): at(day, 13, 2, 30)})
    recorder = Recorder()
    subs = [
        once("t2", day, 2, requires=need, on_missing_input="skip"),
        once("t2b", day, 2, 45, requires=need),
    ]
    records = replay(subs, recorder, start=day, end=day, bars=data).run()
    assert recorder.decisions == ["t2b@2025-01-02T13:02:45+08:00"]
    assert records[0]["status"] == "skipped"
    assert records[1]["event_time"] == "2025-01-02T13:02:00+08:00"
    assert records[1]["visible_time"] == "2025-01-02T13:02:30+08:00"
    assert records[1]["fired_time"] == "2025-01-02T13:02:45+08:00"
    view = recorder.views["t2b@2025-01-02T13:02:45+08:00"]
    assert [b.timestamp.minute for b in view.bars] == [1, 2]


def test_future_bars_do_not_change_earlier_decisions():
    day = date(2025, 1, 2)
    need = (InputRequirement("IF2506", MINUTE),)
    subs = [once("t1", day, 1, requires=need), once("t2", day, 2, requires=need)]
    results = []
    for future in ([], bars(["IF2506"], [3, 4]), [*bars(["IF2506", "IF2509"], [3, 4])]):
        recorder = Recorder(lambda inv: {"IF2506": 1.0})
        records = replay(
            subs, recorder, start=day, end=day, bars=bars(["IF2506"], [1, 2]) + future
        ).run()
        results.append((records, {k: v.bars for k, v in recorder.views.items()}, recorder.submits))
    assert results[0] == results[1] == results[2]


def test_same_instant_subscriptions_fire_in_declaration_order_and_reject_overlap():
    day = date(2025, 1, 2)
    targets = {"z": {"IF2506": 1.0}, "a": {"IF2509": -1.0}}
    recorder = Recorder(lambda inv: targets[inv.subscription_id])
    replay([once("z", day, 1), once("a", day, 1)], recorder, start=day, end=day).run()
    assert recorder.decisions == ["z@2025-01-02T13:01:00+08:00", "a@2025-01-02T13:01:00+08:00"]
    assert recorder.submits == [
        (
            at(day, 13, 1),
            [
                ("z@2025-01-02T13:01:00+08:00", {"IF2506": 1.0}),
                ("a@2025-01-02T13:01:00+08:00", {"IF2509": -1.0}),
            ],
        )
    ]
    overlap = Recorder(lambda inv: {"IF2506": 1.0})
    with pytest.raises(TimerReplayError, match="overlapping targets for IF2506 .* z and a"):
        replay([once("z", day, 1), once("a", day, 1)], overlap, start=day, end=day).run()
    assert overlap.submits == []
    with pytest.raises(TimerReplayError, match="duplicate timer subscription"):
        replay([once("z", day, 1), once("z", day, 2)], Recorder(), start=day, end=day)


def test_decision_error_keeps_the_strategy_message():
    day = date(2025, 1, 2)

    def decide(invocation, view):
        raise ValueError("verified clock mismatch")

    run = TimerReplay(
        [once("t", day, 1)],
        sessions=DAY_SESSIONS,
        calendar=calendar(day - timedelta(days=7), day),
        start=day,
        end=day,
        decide=decide,
        submit=lambda clock, batch: None,
    )
    with pytest.raises(TimerReplayError, match="decision failed: verified clock mismatch"):
        run.run()


def test_watermarked_queue_closes_a_clock_only_after_the_watermark():
    t, t1 = datetime(2025, 1, 2, 13, 1), datetime(2025, 1, 2, 13, 2)
    queue = RunClockQueue(watermarked=True)
    queue.push(t, "bar-known-at", 0, "a")
    trace = []
    drain = lambda: queue.drain(lambda e: trace.append(e.payload), trace.append)
    drain()
    assert trace == []
    queue.advance_watermark(t)
    with pytest.raises(RunClockError, match="closed watermark"):
        queue.push(t, "timer", 0, "late")
    queue.push(t1, "tick", 0, "b")
    drain()
    assert trace == ["a", t]
    with pytest.raises(RunClockError, match="before"):
        queue.advance_watermark(datetime(2025, 1, 2, 13))
    queue.close_input()
    with pytest.raises(RunClockError, match="after input closed"):
        queue.push(datetime(2025, 1, 2, 13, 5), "tick", 1, "c")
    drain()
    assert trace == ["a", t, "b", t1]
    with pytest.raises(RunClockError, match="watermarked"):
        RunClockQueue().advance_watermark(t)


def test_failed_event_stops_the_run_clock():
    t = datetime(2025, 1, 2, 13, 1)
    queue = RunClockQueue()
    queue.push(t, "tick", 0, "a")
    queue.push(t, "timer", 0, "b")

    def on_event(event):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        queue.drain(on_event, lambda clock: None)
    for operation in (
        lambda: queue.drain(lambda e: None, lambda c: None),
        queue.pop,
        lambda: queue.push(datetime(2025, 1, 2, 13, 2), "tick", 1, "c"),
    ):
        with pytest.raises(RunClockError, match="stopped: event .* failed"):
            operation()


def test_weight_timers_carry_cancels_and_number_decisions_per_day():
    from joseph_mini.batch_timers import WeightTimers

    days = [date(2025, 1, 2), date(2025, 1, 3)]
    seen = []

    class Strategy:
        def decide_timer(self, invocation, view):
            seen.append(invocation.identity)
            if invocation.subscription_id == "a":
                return TimerDecision(cancel=("b",))
            return {"IF": 0.1, "IH": 0.2}

    host = WeightTimers(
        Strategy(),
        (
            TimerSubscription("a", "once", at=at(days[0], 10, 30)),
            TimerSubscription("b", "periodic", every=timedelta(hours=1)),
        ),
        DAY_SESSIONS,
        calendar(days[0] - timedelta(days=7), days[1]),
        1,
    )
    rows = [
        {"symbol": symbol, "timestamp": at(days[0], 10, 30), "open": 1.0, "close": 1.0}
        for symbol in ("IF", "IH")
    ]
    for day in days:
        host.day(day, rows if day == days[0] else [], lambda at: None)
    assert seen == ["a@2025-01-02T10:30:00+08:00", "b@2025-01-02T10:30:00+08:00"]
    assert [item["decision_id"] for item in host.decisions] == ["2025-01-02#0", "2025-01-02#1"]
    assert {r["reason"] for r in host.not_executed if r["status"] == "cancelled"} == {
        "cancelled at 2025-01-02T10:30:00+08:00"
    }
    assert any(r["boundary"].startswith("2025-01-03") for r in host.not_executed)


def test_closed_queue_accepts_only_later_host_timers():
    t = datetime(2025, 1, 2, 13, 1)
    queue = RunClockQueue()
    queue.push(t, "timer", 0, "a")
    queue.close_input()
    trace = []

    def on_event(event):
        trace.append(event.payload)
        if event.payload == "a":
            queue.push(t + MINUTE, "timer", 1, "later")
            for clock in (t, t - MINUTE):
                with pytest.raises(RunClockError, match="not after"):
                    queue.push(clock, "timer", 2, "stale")
            for kind in ("bar-known-at", "tick"):
                with pytest.raises(RunClockError, match="after input closed"):
                    queue.push(t + MINUTE, kind, 3, "market")

    queue.drain(on_event, trace.append)
    assert trace == ["a", t, "later", t + MINUTE]


def requesting(schedule_at, cancel=()):
    """``a`` at 10:00 schedules the given subscriptions; others decide one lot."""

    def decide(inv):
        if inv.subscription_id == "a":
            return TimerDecision(targets={"X": 1.0}, cancel=cancel, schedule=schedule_at)
        return {inv.subscription_id.upper(): 1.0}

    return decide


def test_runtime_schedule_fires_later_after_initial_timers_and_survives_restart():
    day = date(2025, 1, 2)
    subs = [
        TimerSubscription("a", "once", at=at(day, 10)),
        TimerSubscription("b", "once", at=at(day, 14)),
    ]
    schedule = (
        TimerSubscription("r", "once", at=at(day, 14)),
        TimerSubscription("p", "periodic", every=timedelta(minutes=30), scope=("P",)),
    )
    decide = requesting(schedule)
    full = Recorder(decide)
    run = replay(subs, full, start=day, end=day)
    records = run.run()
    assert [s.subscription_id for s in run.subscriptions] == ["a", "b", "r", "p"]
    # Initial subscriptions keep the lower source sequence at a shared instant.
    assert [d for d in full.decisions if d.startswith(("b@", "r@", "p@2025-01-02T14:00"))] == [
        "b@2025-01-02T14:00:00+08:00",
        "r@2025-01-02T14:00:00+08:00",
        "p@2025-01-02T14:00:00+08:00",
    ]
    assert full.decisions[0] == "a@2025-01-02T10:00:00+08:00"
    assert min(d for d in full.decisions if d.startswith("p@")) == "p@2025-01-02T10:30:00+08:00"
    saved = run.ledger["a@2025-01-02T10:00:00+08:00"]
    assert [item["id"] for item in saved["schedule"]] == ["r", "p"]
    assert saved["schedule"][1]["every"] == "PT30M" and saved["schedule"][1]["scope"] == ["P"]
    assert by_status(records, "fired")[:2] == [
        ("a", "2025-01-02T10:00:00+08:00", None),
        ("p", "2025-01-02T10:30:00+08:00", None),
    ]

    first = Recorder(decide, fail_submit_at=at(day, 11))
    interrupted = replay(subs, first, start=day, end=day)
    with pytest.raises(RuntimeError, match="before submission"):
        interrupted.run()
    stored = {key: dict(value) for key, value in interrupted.ledger.items()}
    second = Recorder(decide)
    resumed = replay(subs, second, start=day, end=day, ledger=stored)
    assert resumed.run() == records
    assert dict(resumed.ledger) == dict(run.ledger)
    assert first.decisions + second.decisions == full.decisions
    assert first.submits + second.submits == full.submits


def test_runtime_schedule_scope_rejects_overlap():
    day = date(2025, 1, 2)
    subs = [
        TimerSubscription("a", "once", at=at(day, 10)),
        TimerSubscription("b", "once", at=at(day, 14)),
    ]
    schedule = (TimerSubscription("r", "once", at=at(day, 14), scope=("X",)),)

    def decide(inv):
        if inv.subscription_id == "a":
            return TimerDecision(schedule=schedule)
        return {"X": 1.0}

    with pytest.raises(TimerReplayError, match="overlapping targets for X"):
        replay(subs, Recorder(decide), start=day, end=day).run()


@pytest.mark.parametrize(
    ("schedule", "cancel", "message"),
    [
        ((TimerSubscription("r", "once", at=at(date(2025, 1, 2), 9, 45)),), (), "not strictly"),
        ((TimerSubscription("r", "once", at=at(date(2025, 1, 2), 10)),), (), "not strictly"),
        ((TimerSubscription("b", "once", at=at(date(2025, 1, 2), 11)),), (), "duplicate .* b"),
        (
            (
                TimerSubscription("r", "once", at=at(date(2025, 1, 2), 11)),
                TimerSubscription("r", "once", at=at(date(2025, 1, 2), 13, 30)),
            ),
            (),
            "duplicate .* r",
        ),
        ((TimerSubscription("c", "once", at=at(date(2025, 1, 2), 11)),), (), "duplicate .* c"),
        (
            (TimerSubscription("r", "once", at=at(date(2025, 1, 2), 11)),),
            ("r",),
            "cancels subscription r requested by the same decision",
        ),
    ],
)
def test_invalid_runtime_schedule_fails_and_fails_again_on_restart(schedule, cancel, message):
    day = date(2025, 1, 2)
    subs = [
        TimerSubscription("c", "once", at=at(day, 9, 45)),
        TimerSubscription("a", "once", at=at(day, 10)),
        TimerSubscription("b", "once", at=at(day, 14)),
    ]

    def decide(inv):
        if inv.subscription_id == "c":
            return TimerDecision(cancel=("c",))
        return requesting(schedule, cancel)(inv)

    first = Recorder(decide)
    run = replay(subs, first, start=day, end=day)
    with pytest.raises(TimerReplayError, match=message):
        run.run()
    saved = {key: dict(value) for key, value in run.ledger.items()}
    assert saved["a@2025-01-02T10:00:00+08:00"]["status"] == "failed"
    assert "schedule" not in saved["a@2025-01-02T10:00:00+08:00"]
    assert first.submits == [(at(day, 9, 45), [("c@2025-01-02T09:45:00+08:00", {})])]

    second = Recorder(decide)
    with pytest.raises(TimerReplayError, match=message):
        replay(subs, second, start=day, end=day, ledger=saved).run()
    assert second.submits == second.decisions == []


def test_runtime_schedule_honors_resolve_target_interval_and_scope():
    day = date(2025, 1, 2)
    resolve = lambda symbol, invocation: {"IF": "IF2503"}.get(symbol, symbol)
    opener = TimerSubscription("open", "once", at=at(day, 13))
    bars = [BarInput("IF2506", MINUTE, at(day, 13, 1), 1.0, 1.0)]

    def run_with(schedule, targets, **kw):
        def decide(inv):
            if inv.subscription_id == "open":
                return TimerDecision(schedule=schedule)
            return targets.get(inv.subscription_id, {})

        return replay([opener], Recorder(decide), start=day, end=day, resolve=resolve, **kw)

    need = (InputRequirement("IF", MINUTE),)
    late = (TimerSubscription("late", "once", at=at(day, 13, 1), requires=need),)
    with pytest.raises(TimerReplayError, match=r"late@.*required input IF \(IF2503\)"):
        run_with(late, {}, bars=bars).run()

    skip = (TimerSubscription("late", "once", at=at(day, 13, 1), on_missing_input="skip"),)
    records = run_with(skip, {"late": {"IF": 1.0}}, bars=bars, target_interval=MINUTE).run()
    assert by_status(records, "skipped") == [
        (
            "late",
            "2025-01-02T13:01:00+08:00",
            (
                "target IF (IF2503) 0:01:00 ending 2025-01-02T13:01:00+08:00 missing at "
                "2025-01-02T13:01:00+08:00"
            ),
        )
    ]

    pair = (
        TimerSubscription("entry", "once", at=at(day, 13, 1)),
        TimerSubscription("risk", "once", at=at(day, 13, 1), scope=("IF2503",)),
    )
    with pytest.raises(TimerReplayError, match="overlapping managed scope for IF2503"):
        run_with(pair, {"entry": {"IF": 1.0}}).run()


def test_event_callbacks_reconcile_scripted_report_before_later_decisions():
    t = datetime(2025, 1, 2, 13)
    queue = RunClockQueue(watermarked=True)
    for category, sequence, payload in (
        ("timer", 0, "timer"),
        ("tick", 1, "tick-2"),
        ("bar-known-at", 0, "bar"),
        ("tick", 0, "tick-1"),
    ):
        queue.push(t, category, sequence, payload)
    queue.advance_watermark(t)
    ledger = []
    trace = []

    def reconcile(event):
        if event.payload == "tick-1":
            ledger.append("fill")  # An already-visible scripted report.

    queue.drain(
        lambda event: trace.append((event.payload, tuple(ledger))),
        lambda _: trace.append(("step", tuple(ledger))),
        before_event=reconcile,
    )
    assert trace == [(name, ("fill",)) for name in ("tick-1", "tick-2", "bar", "timer", "step")]


@pytest.mark.parametrize("delayed", [False, True])
def test_closed_tick_group_callback_precedes_later_decisions(delayed):
    t = datetime(2025, 1, 2, 13)
    later = t + MINUTE
    queue = RunClockQueue(watermarked=True)
    queue.push(t, "tick", 0, 5)
    queue.push(t, "tick", 1, 2)
    queue.push(t, "bar-known-at", 0, "bar")
    queue.push(t, "timer", 0, "timer")
    queue.push(later, "timer", 0, "later")
    trace = []
    prefix = []
    ledger = []
    reports = []

    def event(item):
        if item.category == "tick":
            prefix.append(item.payload)
            trace.append(("tick", tuple(prefix), tuple(ledger)))
        else:
            trace.append((item.payload, tuple(ledger)))

    def match(clock):
        assert clock == t
        trace.append(("match", prefix[-1]))
        reports.append((later if delayed else t, prefix[-1]))

    def reconcile(item):
        for visible, quantity in list(reports):
            if visible <= item.clock:
                ledger.append(quantity)
                reports.remove((visible, quantity))

    queue.advance_watermark(t)
    queue.drain(
        event,
        lambda _: trace.append(("step", tuple(ledger))),
        before_event=reconcile,
        after_ticks=match,
    )
    assert trace[:3] == [("tick", (5,), ()), ("tick", (5, 2), ()), ("match", 2)]
    expected = () if delayed else (2,)
    assert trace[3:] == [("bar", expected), ("timer", expected), ("step", expected)]
    queue.advance_watermark(later)
    queue.drain(
        event,
        lambda _: trace.append(("step", tuple(ledger))),
        before_event=reconcile,
        after_ticks=match,
    )
    assert trace[-2:] == [("later", (2,)), ("step", (2,))]


def test_nanosecond_queue_requires_exact_api_and_preserves_adjacent_ticks():
    from importlib import import_module
    from importlib.util import find_spec

    if find_spec("joseph_api.clock") is None:
        with pytest.raises(RunClockError, match="nanosecond clock support is unavailable"):
            RunClockQueue(precision="nanosecond")
        return
    exact = import_module("joseph_api.clock").EpochNanosecond
    queue = RunClockQueue(precision="nanosecond")
    with pytest.raises(RunClockError, match="exact epoch clock"):
        queue.push(datetime(2025, 1, 2, 13), "tick", 0, None)
    for ns in (1, 2):
        queue.push(exact(ns), "tick", 0, None)
    steps = []
    queue.drain(lambda _: None, steps.append)
    assert [step.epoch_ns for step in steps] == [1, 2]


def test_tick_group_failure_stops_queue():
    t = datetime(2025, 1, 2, 13)
    queue = RunClockQueue()
    queue.push(t, "tick", 0, None)
    queue.push(t, "timer", 0, None)

    def fail(_):
        with pytest.raises(RunClockError, match="already closed"):
            queue.push(t, "tick", 1, None)
        raise ValueError("match failed")

    with pytest.raises(ValueError, match="match failed"):
        queue.drain(lambda _: None, lambda _: None, after_ticks=fail)
    with pytest.raises(RunClockError, match="stopped: tick group"):
        queue.drain(lambda _: None, lambda _: None)


def test_event_callback_future_perturbation_preserves_prefix():
    t = datetime(2025, 1, 2, 13)

    def run(future):
        queue = RunClockQueue(watermarked=True)
        for category, sequence, value in (
            ("tick", 0, 5),
            ("tick", 1, 2),
            ("bar-known-at", 0, "bar"),
            ("timer", 0, "timer"),
        ):
            queue.push(t, category, sequence, value)
        queue.push(t + MINUTE, "tick", 0, future)
        queue.close_input()
        trace = []
        queue.drain(
            lambda event: trace.append((event.clock, event.category, event.payload)),
            lambda clock: trace.append((clock, "step", None)),
            before_event=lambda event: trace.append((event.clock, "reconcile", event.category)),
            after_ticks=lambda clock: trace.append((clock, "match", None)),
        )
        return [entry for entry in trace if entry[0] <= t]

    assert run(1) == run(999)


@pytest.mark.parametrize("phase", ["before", "event", "group", "step"])
@pytest.mark.parametrize("consume", ["drain", "pop"])
def test_callback_cannot_reenter_consumption(phase, consume):
    t = datetime(2025, 1, 2, 13)
    queue = RunClockQueue()
    queue.push(t, "tick", 0, "tick")
    queue.push(t, "bar-known-at", 0, "bar")
    trace = []

    def try_consume():
        if consume == "drain":
            queue.drain(
                lambda _: trace.append("nested-event"), lambda _: trace.append("nested-step")
            )
        else:
            queue.pop()

    def event(item):
        trace.append(item.payload)
        if phase == "event":
            try_consume()

    def before(item):
        if phase == "before":
            trace.append("before")
            try_consume()

    def after(_):
        if phase == "group":
            trace.append("group")
            try_consume()

    def step(_):
        trace.append("step")
        if phase == "step":
            try_consume()

    with pytest.raises(RunClockError, match=f"cannot {consume} while draining"):
        queue.drain(event, step, before_event=before, after_ticks=after)
    assert "nested-event" not in trace and "nested-step" not in trace
    assert trace.count("step") == (1 if phase == "step" else 0)
    if phase == "group":
        assert trace == ["tick", "group"]
    if phase == "before":
        assert trace == ["before"]
    with pytest.raises(RunClockError, match="run clock stopped"):
        queue.pop()


def test_event_callback_can_push_later_tick_before_group_closes():
    t = datetime(2025, 1, 2, 13)
    queue = RunClockQueue()
    queue.push(t, "tick", 0, 0)
    trace = []

    def on_event(event):
        trace.append(event.payload)
        if event.payload == 0:
            queue.push(t, "tick", 1, 1)

    queue.drain(
        on_event, lambda _: trace.append("step"), after_ticks=lambda _: trace.append("group")
    )
    assert trace == [0, 1, "group", "step"]


@pytest.mark.parametrize("delayed", [False, True])
def test_tick_only_group_reconciles_visible_fill_before_step(delayed):
    t = datetime(2025, 1, 2, 13)
    later = t + MINUTE
    queue = RunClockQueue(watermarked=True)
    queue.push(t, "tick", 0, "tick")
    queue.push(later, "timer", 0, "later")
    ledger = []
    pending = []
    trace = []

    def reconcile(clock):
        for visible, fill in pending[:]:
            if visible <= clock:
                ledger.append(fill)
                pending.remove((visible, fill))

    def match(clock):
        trace.append("match")
        pending.append((later if delayed else clock, "fill"))
        reconcile(clock)

    def on_event(event):
        trace.append((event.payload, tuple(ledger)))

    def step(clock):
        trace.append(("step", clock, tuple(ledger)))

    queue.advance_watermark(t)
    queue.drain(on_event, step, before_event=lambda e: reconcile(e.clock), after_ticks=match)
    assert trace == [("tick", ()), "match", ("step", t, () if delayed else ("fill",))]
    queue.advance_watermark(later)
    queue.drain(on_event, step, before_event=lambda e: reconcile(e.clock), after_ticks=match)
    assert trace[-2:] == [("later", ("fill",)), ("step", later, ("fill",))]
