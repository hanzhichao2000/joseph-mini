from datetime import datetime

import pytest
from as_of_fixture import CALENDAR, CUTS, fixture_events
from as_of_reference import AsOfView as ReferenceView
from as_of_reference import grouped_window
from test_batch_weights import rows as weight_rows

from joseph_mini.as_of import AsOfView


def test_reference_matches_itself():
    events = fixture_events()
    for cutoff in CUTS:
        rows = grouped_window(events, CALENDAR[:2], cutoff)
        kwargs = {
            "capabilities": events.keys(),
            "dated_capabilities": {"contract-day"},
            "as_of": cutoff,
            "day": CALENDAR[1],
            "calendar": CALENDAR,
            "lookback_sessions": 1,
        }
        first = ReferenceView(rows, **kwargs)
        second = ReferenceView(grouped_window(events, CALENDAR[:2], cutoff), **kwargs)
        assert all(first.rows(capability) == second.rows(capability) for capability in events)


def windows():
    yield fixture_events(), CALENDAR, CALENDAR[1], CUTS
    events = {
        capability: sorted(
            [(datetime.fromisoformat(row["timestamp"]), row) for row in rows],
            key=lambda item: item[0],
        )
        for capability, rows in weight_rows().items()
    }
    calendar = tuple(
        sorted({datetime.fromisoformat(row["day"]).date() for _, row in events["contract-day"]})
    )
    cutoffs = tuple(stamp for stamp, _ in events["example-bars"])
    for day in calendar:
        yield events, calendar, day, cutoffs


@pytest.mark.parametrize("events,calendar,day,cutoffs", list(windows()))
def test_window_prefix_equals_filtered_merge(events, calendar, day, cutoffs):
    from joseph_mini.batch import _ParsedWindow

    window = calendar[max(0, calendar.index(day) - 2) : calendar.index(day) + 1]
    index = _ParsedWindow(events, window)
    for cutoff in cutoffs:
        assert index.rows_at(cutoff) == grouped_window(events, window, cutoff)


@pytest.mark.parametrize("events,calendar,day,cutoffs", list(windows()))
def test_view_equals_reference_per_cutoff(events, calendar, day, cutoffs):
    from joseph_mini.batch import _ParsedWindow

    window = calendar[max(0, calendar.index(day) - 2) : calendar.index(day) + 1]
    index = _ParsedWindow(events, window)
    for cutoff in cutoffs:
        kwargs = {
            "capabilities": events.keys(),
            "dated_capabilities": {"contract-day"},
            "as_of": cutoff,
            "day": day,
            "calendar": calendar,
            "lookback_sessions": 2,
        }
        actual = AsOfView._from_parsed(
            index.parsed_at(cutoff), dated_capabilities=kwargs["dated_capabilities"], as_of=cutoff
        )
        expected = ReferenceView(grouped_window(events, window, cutoff), **kwargs)
        assert all(actual.rows(capability) == expected.rows(capability) for capability in events)


def test_parsed_view_does_not_parse_row_clocks_at_cutoff(monkeypatch):
    from joseph_mini import as_of
    from joseph_mini.batch import _ParsedWindow

    events = fixture_events()
    window = _ParsedWindow(events, CALENDAR[:2])
    original = as_of._instant
    parsed_strings = []

    def count(value):
        if isinstance(value, str):
            parsed_strings.append(value)
        return original(value)

    monkeypatch.setattr(as_of, "_instant", count)
    for cutoff in CUTS:
        view = as_of.AsOfView._from_parsed(
            window.parsed_at(cutoff),
            dated_capabilities={"contract-day"},
            as_of=cutoff,
        )
        expected = ReferenceView(
            grouped_window(events, CALENDAR[:2], cutoff),
            capabilities=events.keys(),
            dated_capabilities={"contract-day"},
            as_of=cutoff,
            day=CALENDAR[1],
            calendar=CALENDAR,
            lookback_sessions=1,
        )
        assert all(view.rows(cap) == expected.rows(cap) for cap in events)
    assert parsed_strings == []
