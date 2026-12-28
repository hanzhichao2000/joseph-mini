from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from joseph_mini.oms.timers import SessionWindow, TimerReplayError, TradingSessions
from joseph_mini.trading.session_clock import physical_sessions


def test_weekend_night_belongs_to_monday_and_crosses_midnight():
    sessions = TradingSessions(
        "Europe/London",
        (
            SessionWindow(time(22), time(1), previous_evening=True),
            SessionWindow(time(9), time(12)),
            SessionWindow(time(13), time(16)),
        ),
    )
    friday, monday = date(2025, 1, 3), date(2025, 1, 6)
    calendar = {
        friday: (True, None),
        date(2025, 1, 4): (False, None),
        date(2025, 1, 5): (False, None),
        monday: (True, None),
    }
    windows = physical_sessions(sessions, calendar, monday, monday)
    zone = ZoneInfo("Europe/London")
    assert [(w.trading_day, w.start, w.end, w.previous_evening) for w in windows] == [
        (monday, datetime(2025, 1, 3, 22, tzinfo=zone), datetime(2025, 1, 4, 1, tzinfo=zone), True),
        (
            monday,
            datetime(2025, 1, 6, 9, tzinfo=zone),
            datetime(2025, 1, 6, 12, tzinfo=zone),
            False,
        ),
        (
            monday,
            datetime(2025, 1, 6, 13, tzinfo=zone),
            datetime(2025, 1, 6, 16, tzinfo=zone),
            False,
        ),
    ]


def test_missing_calendar_day_is_rejected():
    sessions = TradingSessions(
        "UTC", (SessionWindow(time(20), time(23), True), SessionWindow(time(9), time(12)))
    )
    monday = date(2025, 1, 6)
    with pytest.raises(TimerReplayError, match="no row for 2025-01-05"):
        physical_sessions(sessions, {monday: (True, None)}, monday, monday)
    with pytest.raises(TimerReplayError, match="no row for 2025-01-06"):
        physical_sessions(sessions, {}, monday, monday)


def test_holiday_gap_suppresses_night_and_closed_days_have_no_windows():
    sessions = TradingSessions(
        "UTC", (SessionWindow(time(20), time(23), True), SessionWindow(time(9), time(12)))
    )
    calendar = {
        date(2025, 1, 2): (True, None),
        date(2025, 1, 3): (False, None),
        date(2025, 1, 4): (False, None),
        date(2025, 1, 5): (False, None),
        date(2025, 1, 6): (True, None),
    }
    windows = physical_sessions(sessions, calendar, date(2025, 1, 3), date(2025, 1, 6))
    assert len(windows) == 1
    assert windows[0].trading_day == date(2025, 1, 6)
    assert not windows[0].previous_evening


def test_reversed_bounds_rejected():
    sessions = TradingSessions("UTC", (SessionWindow(time(9), time(12)),))
    with pytest.raises(ValueError, match="end must not precede start"):
        physical_sessions(sessions, {}, date(2025, 1, 2), date(2025, 1, 1))


def test_daily_bar_uses_calendar_session_bounds():
    from joseph_mini.daily_futures import contract_day_bar

    day = date(2025, 1, 3)
    template = TradingSessions("Asia/Shanghai", (SessionWindow(time(9, 30), time(14, 45)),))
    windows = physical_sessions(template, {day: (True, None)}, day, day)
    bar = contract_day_bar(
        {
            "day": day.isoformat(),
            "symbol": "SHFE.ag2502",
            "open": 10,
            "high": 13,
            "low": 9,
            "close": 12,
            "volume": 100,
            "open_interest": 250,
            "known_at": "2025-01-03T06:45:00+00:00",
        },
        windows,
    )
    assert (bar.start, bar.end) == (windows[0].start, windows[0].end)


@pytest.mark.parametrize("enabled", [True, False])
def test_replay_respects_nonstandard_session_close(enabled):
    from test_trading_day_engine import DAY, SYMBOL, Costs, TradingDayEngine, bar

    sessions = TradingSessions("Asia/Shanghai", (SessionWindow(time(9), time(14, 30)),))
    engine = TradingDayEngine(
        initial_capital=10000,
        multiplier=10,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0),
        session_admission=enabled,
        session_windows=lambda day: physical_sessions(sessions, {DAY: (True, None)}, day, day),
    )

    def point(hour, minute):
        return bar(100, hour).model_copy(
            update={"timestamp": datetime.combine(DAY, time(hour, minute))}
        )

    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=[
            (SYMBOL, 1, {SYMBOL}, {SYMBOL: point(11, 26)}),
            (SYMBOL, 0, {SYMBOL}, {SYMBOL: point(14, 25)}),
        ],
        settlement_price=100,
        settlement_timestamp=datetime.combine(DAY, time(14, 30)),
        margin_rates={SYMBOL: 0.1},
    )
    assert [fill.offset for fill in result.fills] == (["OPEN"] if enabled else ["OPEN", "CLOSE"])


def test_execution_visibility_follows_configured_close(tmp_path):
    from test_daily_futures_source_roles import SYMBOL, D, dal, registrations

    from joseph_mini.batch_admission import AdmissionState
    from joseph_mini.batch_config import BatchConfig
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.daily_futures import dynamic_execution_points

    cfg = BatchConfig.model_construct(dal=dal())
    providers = registrations([], execution_hour=15)
    state = AdmissionState(
        config=cfg,
        providers=providers,
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        manifests={},
    )

    def points(close):
        template = TradingSessions("Asia/Shanghai", (SessionWindow(time(9), close),))
        return dynamic_execution_points(
            D,
            {SYMBOL},
            cfg,
            providers,
            state,
            tmp_path / "work",
            tmp_path / "cache",
            {},
            tmp_path,
            [],
            daily_close=True,
            contract_day=True,
            windows=physical_sessions(template, {D: (True, None)}, D, D),
        )

    with pytest.raises(BatchError, match="unavailable at close"):
        points(time(14, 30))
    assert points(time(15, 30))[0][0].astimezone(ZoneInfo("Asia/Shanghai")).time() == time(15, 30)
