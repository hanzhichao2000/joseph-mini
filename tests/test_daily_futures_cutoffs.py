from dataclasses import dataclass
from datetime import date, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from joseph_dal import CoverageCell

import joseph_mini.batch_weight_replay as replay
from joseph_mini import batch


@dataclass
class Context:
    cutoff: datetime | None = None


def test_friday_monday_explicit_and_no_midnight(monkeypatch, tmp_path):
    days = (date(2022, 3, 4), date(2022, 3, 7))
    zone = ZoneInfo("Asia/Shanghai")
    expected = {d: datetime.combine(d, datetime.min.time(), zone).replace(hour=17) for d in days}
    cells = {CoverageCell("future-bar", d, "SHFE.rb") for d in days}
    instance = SimpleNamespace(
        declaration=SimpleNamespace(clock="future-bar"),
        security=None,
        strategy=SimpleNamespace(timezone="Asia/Shanghai"),
        strategy_cells={"future-bar": cells},
        daily_clock=False,
        settings=SimpleNamespace(timing="next_close"),
    )

    class State:
        def __init__(self):
            self.config = SimpleNamespace(decision_cutoffs=expected)
            self.observed = []

        def bar_context(self, cells, calendar):
            return Context()

        def admit_cached(self, clock, cells, **kw):
            day = next(iter(cells)).day
            self.observed.append((day, kw["context"].cutoff))
            return "fixture", day

    state = State()
    monkeypatch.setattr(replay, "replay_calendar", lambda *a: (days, days))
    monkeypatch.setattr(
        batch,
        "_merged_events",
        lambda clock, day, cells: (x for x in [(expected[day], {"day": day.isoformat()})]),
    )
    assert replay._prepare_clock_cutoffs([instance], state, work_dir=tmp_path, cache=None) == {
        0: expected
    }
    assert state.observed == [(d, expected[d]) for d in days]


def test_missing_wrong_day_and_late_clock_fail(monkeypatch, tmp_path):
    day = date(2022, 3, 4)
    zone = ZoneInfo("Asia/Shanghai")
    stamp = datetime(2022, 3, 4, 17, tzinfo=zone)
    cells = {CoverageCell("future-bar", day, "SHFE.rb")}
    instance = SimpleNamespace(
        declaration=SimpleNamespace(clock="future-bar"),
        security=None,
        strategy=SimpleNamespace(timezone="Asia/Shanghai"),
        strategy_cells={"future-bar": cells},
        daily_clock=False,
        settings=SimpleNamespace(timing="next_close"),
    )

    class State:
        config = SimpleNamespace(decision_cutoffs=None)

        def bar_context(self, cells, calendar):
            return Context()

        def admit_cached(self, *args, **kw):
            return "fixture", day

    state = State()
    monkeypatch.setattr(replay, "replay_calendar", lambda *a: ((day,), (day,)))
    monkeypatch.setattr(
        batch,
        "_merged_events",
        lambda clock, day, cells: (x for x in [(stamp, {"day": day.isoformat()})]),
    )
    for cutoffs in (None, {day: datetime(2022, 3, 5, 17, tzinfo=zone)}):
        state.config.decision_cutoffs = cutoffs
        with pytest.raises(replay.SelectorPrepareError, match="explicit decision cutoff"):
            replay._prepare_clock_cutoffs([instance], state, work_dir=tmp_path, cache=None)
    state.config.decision_cutoffs = {day: datetime(2022, 3, 4, 15, tzinfo=zone)}
    with pytest.raises(replay.SelectorPrepareError, match="missing daily decision clock"):
        replay._prepare_clock_cutoffs([instance], state, work_dir=tmp_path, cache=None)


def test_explicit_cutoff_is_an_upper_bound_not_a_decision_clock(monkeypatch, tmp_path):
    day = date(2022, 3, 4)
    zone = ZoneInfo("Asia/Shanghai")
    bound = datetime(2022, 3, 4, 17, tzinfo=zone)
    observed = datetime(2022, 3, 4, 15, tzinfo=zone)
    cell = CoverageCell("future-bar", day, "SHFE.rb")
    instance = SimpleNamespace(
        declaration=SimpleNamespace(clock="future-bar"),
        security=None,
        strategy=SimpleNamespace(timezone="Asia/Shanghai"),
        strategy_cells={"future-bar": {cell}},
        daily_clock=False,
        settings=SimpleNamespace(timing="next_close"),
    )

    class State:
        config = SimpleNamespace(decision_cutoffs={day: bound})

        def bar_context(self, cells, calendar):
            return Context()

        def admit_cached(self, clock, cells, **kwargs):
            assert kwargs["context"].cutoff == bound
            return "fixture", day

    monkeypatch.setattr(replay, "replay_calendar", lambda *args: ((day,), (day,)))
    monkeypatch.setattr(
        batch,
        "_merged_events",
        lambda clock, current, cells: (item for item in [(observed, {"day": day.isoformat()})]),
    )
    assert replay._prepare_clock_cutoffs([instance], State(), work_dir=tmp_path, cache=None) == {
        0: {day: observed}
    }
