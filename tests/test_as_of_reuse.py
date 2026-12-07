from as_of_fixture import CALENDAR, CUTS, fixture_events
from as_of_reference import AsOfView, grouped_window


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
        first = AsOfView(rows, **kwargs)
        second = AsOfView(grouped_window(events, CALENDAR[:2], cutoff), **kwargs)
        assert all(first.rows(capability) == second.rows(capability) for capability in events)
