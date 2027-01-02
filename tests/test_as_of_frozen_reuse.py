from as_of_fixture import CALENDAR, CUTS, fixture_events

from joseph_mini.batch import _ParsedWindow


def view(window, cutoff):
    return window.view_at(cutoff, dated_capabilities={"contract-day"})


def test_frozen_row_is_reused_while_published_set_unchanged():
    window = _ParsedWindow(fixture_events(), CALENDAR[:2])
    first = view(window, CUTS[0]).rows("contract-day")[0]
    second = view(window, CUTS[1]).rows("contract-day")[0]
    assert first is second


def test_published_field_later_yields_new_frozen_row():
    window = _ParsedWindow(fixture_events(), CALENDAR[:2])
    first = view(window, CUTS[0]).rows("contract-day")[0]
    later = view(window, CUTS[-1]).rows("contract-day")[0]
    assert first is not later
    assert "settlement" not in first and later["settlement"] == 2


def test_repeated_cutoff_returns_identical_rows():
    window = _ParsedWindow(fixture_events(), CALENDAR[:2])
    first = view(window, CUTS[1]).rows("contract-day")
    second = view(window, CUTS[1]).rows("contract-day")
    assert first == second
    assert first[0] is not second[0]


def test_late_first_row_keeps_visible_rows_and_timestamps_aligned():
    events = fixture_events()
    events["signal"][0][1]["known_at"] = CUTS[-1].isoformat()
    window = _ParsedWindow(events, CALENDAR[:2])
    earlier = view(window, CUTS[1])
    later = view(window, CUTS[-1])
    assert list(later._rows) == list(later._timestamps) == ["contract-day", "empty", "signal"]
    assert [row["label"] for row in later.rows("signal")] == [
        "current",
        "interleaved",
        "same clock",
    ]
    assert later.rows_after("signal", CUTS[0]) == earlier.rows("signal")
    assert view(window, CUTS[-1]) == later
    assert view(window, CUTS[1]) == earlier


def exercise_day_transitions(monkeypatch, days):
    from types import SimpleNamespace

    from as_of_reference import AsOfView as ReferenceView
    from as_of_reference import grouped_window
    from joseph_dal.coverage import CoverageCell

    from joseph_mini import batch, batch_admission
    from joseph_mini.as_of import _WeightDecisionDeclaration

    events = fixture_events()
    events["future-bar"] = events.pop("contract-day")
    events["signal"].append(
        (
            CUTS[0],
            {
                "day": CALENDAR[2].isoformat(),
                "timestamp": CUTS[0].isoformat(),
                "label": "later session",
            },
        )
    )
    events["signal"].sort(key=lambda event: event[0])
    cells = {cap: {CoverageCell(cap, day, "X") for day in CALENDAR} for cap in events}
    inputs = batch._WeightInputs({cap: None for cap in events}, cells, cells, ())
    monkeypatch.setattr(
        batch_admission,
        "_merged_events",
        lambda cap, admitted, selected: iter(
            (stamp, row)
            for stamp, row in events[cap]
            if any(cell.day.isoformat() == row["day"] for cell in selected)
        ),
    )
    snapshots = []
    strategy = SimpleNamespace(decide=lambda stamp, data: snapshots.append(data) or ())
    declaration = _WeightDecisionDeclaration("signal", 1)
    cache = {}
    for day, cutoff in zip(days, (CUTS[0], CUTS[1], CUTS[-1]), strict=True):
        batch._weight_decisions(strategy, declaration, inputs, day, CALENDAR, cutoff, cache)
        window = batch._window_days(day, CALENDAR, 1)
        expected = ReferenceView(
            grouped_window(events, window, cutoff),
            capabilities=events.keys(),
            dated_capabilities={"future-bar"},
            as_of=cutoff,
            day=day,
            calendar=CALENDAR,
            lookback_sessions=1,
        )
        assert all(snapshots[-1].rows(cap) == expected.rows(cap) for cap in events)
        assert list(cache) == [day]
    return snapshots


def test_interleaved_trading_days_rebuild(monkeypatch):
    views = exercise_day_transitions(monkeypatch, (CALENDAR[1], CALENDAR[2], CALENDAR[1]))
    assert [[row["label"] for row in view.rows("signal")] for view in views] == [
        ["current"],
        ["current", "later session", "same clock"],
        ["current", "interleaved", "same clock"],
    ]
    assert views[0].rows("signal")[0] == views[2].rows("signal")[0]
    assert views[0].rows("signal")[0] is not views[2].rows("signal")[0]


def test_non_next_session_rebuild(monkeypatch):
    views = exercise_day_transitions(monkeypatch, (CALENDAR[1], CALENDAR[0], CALENDAR[2]))
    assert views[0].rows("future-bar")[0] is not views[1].rows("future-bar")[0]


def test_incremental_cutoff_visits_only_changed_rows(monkeypatch):
    from joseph_mini import as_of

    events = fixture_events()
    for index in range(30):
        events["signal"].insert(
            0,
            (
                CUTS[0],
                {
                    "day": CALENDAR[0].isoformat(),
                    "timestamp": CUTS[0].isoformat(),
                    "label": str(index),
                },
            ),
        )
    calls = []
    original = as_of._visible_parsed

    def counted(*args):
        calls.append(args[0])
        return original(*args)

    monkeypatch.setattr(as_of, "_visible_parsed", counted)
    window = _ParsedWindow(events, CALENDAR[:2])
    first = view(window, CUTS[0])
    calls.clear()
    second = view(window, CUTS[1])
    assert len(calls) <= 2
    assert len(first.rows("signal")) == 31
    assert len(second.rows("signal")) == 33
    calls.clear()
    third = view(window, CUTS[-1])
    assert len(calls) <= 1
    assert third.rows("contract-day")[0]["settlement"] == 2


def test_weight_decision_retains_only_requested_view(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    events = fixture_events()
    inputs = SimpleNamespace(strategy_cells={cap: set() for cap in events})
    monkeypatch.setattr(
        batch, "_weight_events", lambda inputs, cap, cells: (e for e in events[cap])
    )
    seen = []
    strategy = SimpleNamespace(decide=lambda stamp, view: seen.append(view) or ())
    declaration = _WeightDecisionDeclaration("signal", 1)
    cache = {}
    views = {}
    first = batch._weight_decisions(
        strategy, declaration, inputs, CALENDAR[1], CALENDAR, CUTS[0], cache, views=views
    )
    later = batch._weight_decisions(
        strategy, declaration, inputs, CALENDAR[1], CALENDAR, CUTS[-1], cache, views=views
    )
    assert views[first.as_of] is seen[0] and views[later.as_of] is seen[1]
    assert "settlement" not in views[first.as_of].rows("contract-day")[0]
    assert views[later.as_of].rows("contract-day")[0]["settlement"] == 2
    batch._weight_decisions(strategy, declaration, inputs, CALENDAR[1], CALENDAR, CUTS[-1], cache)
    assert len(views) == 2


def test_snapshot_is_isolated_from_source_mutation():
    events = fixture_events()
    events["signal"][0][1]["nested"] = {"value": [1]}
    window = _ParsedWindow(events, CALENDAR[:2])
    snapshot = view(window, CUTS[0]).rows("signal")[0]
    events["signal"][0][1]["nested"]["value"].append(2)
    assert snapshot["nested"]["value"] == (1,)
