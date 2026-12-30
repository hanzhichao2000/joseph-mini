"""Calendar binding consumes a DAL result, never a strategy's session claim."""

from datetime import UTC, date, datetime, timedelta

import pytest
from joseph_api import RevisionRecord, RevisionWindow
from joseph_dal import AdmissionResult, CoverageCell
from test_tick_batch_entry import tick_profile
from test_tick_published_entry import DATA, record

from joseph_mini.batch import CALENDAR, BatchError, _bind_tick_calendar
from joseph_mini.batch_config import BatchConfig, DalConfig, TradingSessionsConfig

START = date(2025, 1, 2)
END = date(2025, 1, 4)
DAY1 = datetime(2025, 1, 2, 10, tzinfo=UTC)
DAY3 = datetime(2025, 1, 4, 11, tzinfo=UTC)
KNOWN = DAY1 - timedelta(days=1)
DAYS = tuple(START + timedelta(days=i) for i in range(3))


class CalendarWindow:
    mode = "revision"
    gaps = frozenset()

    def __init__(self, expected, rows):
        self.expected_record = expected
        self.demand = frozenset(CoverageCell(CALENDAR, day, None) for day in DAYS)
        self.scope = self.demand
        self.rows = rows
        self.stamp = KNOWN

    def iter_events(self, cells, *, cutoff=None):
        assert frozenset(cells) == self.demand and cutoff is None
        yield from ((self.stamp, row) for row in self.rows)


def setup(tmp_path, windows=None):
    source = record(DATA)
    digest = RevisionRecord.compute_content_digest(CALENDAR, "v1", "test", source.files)
    expected = RevisionRecord(
        capability_id=CALENDAR,
        schema_version="v1",
        source="test",
        revision_id=digest,
        content_digest=digest,
        files=source.files,
        window=RevisionWindow(start=START, end=END),
    )
    (tmp_path / "calendar-pin.json").write_text(expected.to_json())
    rows = [
        {
            "trade_date": day.isoformat(),
            "is_trading": day != DAYS[1],
            "known_at": KNOWN,
            "availability": {
                "trade_date": KNOWN,
                "is_trading": KNOWN,
                "session_start": KNOWN,
                "session_end": KNOWN,
            },
            "session_start": datetime.combine(day, datetime.min.time(), tzinfo=UTC)
            + timedelta(hours=10),
            "session_end": datetime.combine(day, datetime.min.time(), tzinfo=UTC)
            + timedelta(hours=11),
        }
        for day in DAYS
    ]
    window = CalendarWindow(expected, rows)
    result = AdmissionResult(capabilities={}, windows={CALENDAR: window})
    template = TradingSessionsConfig.model_validate(
        {"timezone": "UTC", "windows": windows or [{"start": "10:00", "end": "11:00"}]}
    )
    config = BatchConfig.model_construct(
        start=START,
        end=END,
        tick_replay=tick_profile(),
        trading_sessions=template,
        dal=DalConfig.model_construct(
            sources={CALENDAR: ["calendar"]},
            revisions={CALENDAR: ["calendar-revision"]},
            expected_records={CALENDAR: "calendar-pin.json"},
        ),
    )
    return result, expected, config, window


def bind(result, expected, config, tmp_path, planned=(DAYS[0], DAYS[2])):
    return _bind_tick_calendar(
        result,
        expected_record=expected,
        config=config,
        planned_days=planned,
        window_start=DAY1,
        window_end=DAY3,
        base_dir=tmp_path,
    )


def test_calendar_binds_only_admitted_trading_days_and_sessions(tmp_path):
    result, expected, config, _ = setup(tmp_path)
    plan = bind(result, expected, config, tmp_path)
    assert plan.days == (DAYS[0], DAYS[2])
    assert plan.trading_day_at(symbol="CFFEX.IF2502", at=DAY1) == DAYS[0]
    assert plan.trading_day_at(symbol="CFFEX.IH2502", at=DAY3) == DAYS[2]
    with pytest.raises(ValueError, match="one admitted session"):
        plan.trading_day_at(symbol="CFFEX.IF2502", at=DAY1 + timedelta(days=1))
    with pytest.raises(ValueError, match="outside"):
        plan.trading_day_at(symbol="CFFEX.IC2502", at=DAY1)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "duplicate",
        "flag",
        "known",
        "field",
        "scope",
        "record",
        "planned",
        "configured-pin",
        "conflicting-day",
        "late-stamp",
    ],
)
def test_calendar_rejects_missing_ambiguous_late_or_unpinned_data(damage, tmp_path):
    result, expected, config, window = setup(tmp_path)
    planned = (DAYS[0], DAYS[2])
    if damage == "missing":
        window.rows.pop()
    elif damage == "duplicate":
        window.rows.append(window.rows[0])
    elif damage == "flag":
        window.rows[0]["is_trading"] = 1
    elif damage == "known":
        window.rows[0]["known_at"] = DAY1 + timedelta(microseconds=1)
    elif damage == "field":
        window.rows[0]["availability"]["is_trading"] = DAY1 + timedelta(microseconds=1)
    elif damage == "scope":
        window.scope = frozenset()
    elif damage == "record":
        window.expected_record = expected.model_copy(update={"revision_id": "0" * 64})
    elif damage == "configured-pin":
        (tmp_path / "calendar-pin.json").write_text("{}")
    elif damage == "conflicting-day":
        window.rows[0]["day"] = DAYS[1].isoformat()
    elif damage == "late-stamp":
        window.stamp = DAY1 + timedelta(microseconds=1)
    else:
        planned = (DAYS[0],)
    with pytest.raises(BatchError, match="tick calendar admission failed"):
        bind(result, expected, config, tmp_path, planned)


def test_overlapping_sessions_are_refused(tmp_path):
    result, expected, config, _ = setup(
        tmp_path, [{"start": "10:00", "end": "11:00"}, {"start": "10:30", "end": "11:30"}]
    )
    with pytest.raises(BatchError, match="tick calendar admission failed"):
        bind(result, expected, config, tmp_path)


def test_window_must_cover_the_first_and_last_trading_days(tmp_path):
    result, expected, config, _ = setup(tmp_path)
    with pytest.raises(BatchError, match="tick calendar admission failed"):
        _bind_tick_calendar(
            result,
            expected_record=expected,
            config=config,
            planned_days=(DAYS[0], DAYS[2]),
            window_start=DAY3 - timedelta(minutes=30),
            window_end=DAY3,
            base_dir=tmp_path,
        )


def test_calendar_seconds_are_not_rounded_to_template(tmp_path):
    result, expected, config, window = setup(tmp_path)
    window.rows[0]["session_end"] = DAY1 + timedelta(seconds=3)
    plan = bind(result, expected, config, tmp_path)
    assert plan.trading_day_at(symbol="CFFEX.IF2502", at=DAY1 + timedelta(seconds=3)) == DAYS[0]
    with pytest.raises(ValueError, match="one admitted session"):
        plan.trading_day_at(symbol="CFFEX.IF2502", at=DAY1 + timedelta(seconds=3, microseconds=1))


def test_calendar_late_session_bound_rejected(tmp_path):
    result, expected, config, window = setup(tmp_path)
    window.rows[0]["availability"]["session_end"] = DAY1 + timedelta(microseconds=1)
    with pytest.raises(BatchError, match="tick calendar admission failed"):
        bind(result, expected, config, tmp_path)


def test_calendar_rejects_submicrosecond_before_parsing(tmp_path):
    result, expected, config, window = setup(tmp_path)
    window.rows[0]["session_end"] = "2025-01-02T10:00:00.000000001+00:00"
    with pytest.raises(BatchError, match="tick calendar admission failed"):
        bind(result, expected, config, tmp_path)
