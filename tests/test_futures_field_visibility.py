from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from test_batch_futures_v2 import BAR, sample_row, stamped
from test_daily_futures_clock import _opening_inputs

from joseph_mini.as_of import AsOfView, decision_view, validate_decision_rows
from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_weight_decisions import _ParsedWindow
from joseph_mini.daily_futures import contract_day_bar, execution_points, fixed_decision_row

DAY = date(2025, 1, 3)
ZONE = ZoneInfo("Asia/Shanghai")
CLOSE = datetime(2025, 1, 3, 15, tzinfo=ZONE)
LATE = datetime(2025, 1, 3, 19, tzinfo=ZONE)


def physical_row():
    symbol = "CFFEX.IF2502"
    row, _ = sample_row(BAR, DAY, symbol)
    return stamped(row, DAY, symbol, symbol, CLOSE)


def test_late_field_clock_is_hidden_in_both_decision_paths_and_fails_close():
    row = physical_row()
    row["field_known_at"]["close"] = LATE
    row["field_known_at"]["settle"] = LATE
    cutoff = CLOSE + timedelta(hours=2)
    with pytest.raises(BatchError, match="unavailable at close"):
        contract_day_bar(row, execution_close=True)
    plain = AsOfView(
        {"future-bar": [row]},
        capabilities={"future-bar"},
        dated_capabilities=set(),
        as_of=cutoff,
        day=DAY,
        calendar=(DAY,),
        lookback_sessions=0,
    )
    window = _ParsedWindow({"future-bar": [(CLOSE, fixed_decision_row(row, CLOSE))]}, (DAY,))
    parsed = window.view_at(cutoff, dated_capabilities=set())
    for view in (plain, parsed):
        record = decision_view(view, validate_decision_rows).rows("future-bar")[0]
        assert "close" not in record and "settle" not in record
        assert record["symbol"] == "CFFEX.IF2502"
    later = decision_view(window.view_at(LATE, dated_capabilities=set()), validate_decision_rows)
    assert later.rows("future-bar")[0]["close"] == 3000
    assert later.rows("future-bar")[0]["settle"] == 3000


def test_disjoint_field_clocks_do_not_expose_a_late_settlement():
    row = physical_row()
    row["availability"] = {"close": CLOSE}
    row["field_known_at"]["settle"] = LATE
    window = _ParsedWindow({"future-bar": [(CLOSE, fixed_decision_row(row, CLOSE))]}, (DAY,))
    first = window.view_at(CLOSE, dated_capabilities=set()).rows("future-bar")[0]
    assert first["close"] == 3000 and "settle" not in first
    later = window.view_at(LATE, dated_capabilities=set()).rows("future-bar")[0]
    assert later["settle"] == 3000
    view = decision_view(window.view_at(LATE, dated_capabilities=set()), validate_decision_rows)
    assert view.rows("future-bar")[0]["settle"] == 3000


def test_conflicting_field_clock_sources_fail_closed():
    row = physical_row()
    row["availability"] = {"close": CLOSE}
    row["field_known_at"]["close"] = LATE
    with pytest.raises(BatchError, match="conflicting field clocks"):
        contract_day_bar(row, execution_close=True)
    with pytest.raises(ValueError, match="conflicting field clocks"):
        _ParsedWindow({"future-bar": [(CLOSE, fixed_decision_row(row, CLOSE))]}, (DAY,))


def test_open_capacity_must_be_published_at_the_open():
    day, daily, obs = _opening_inputs(capacity=50)
    at = datetime.fromisoformat(obs["timestamp"])
    obs["availability"] = {name: at for name in ("price", "capacity", "session_open", "tradable")}
    obs["availability"]["capacity"] = at + timedelta(minutes=1)
    with pytest.raises(ValueError, match="unavailable at open"):
        execution_points(day, "CFFEX.IF2502", [daily], [(at, obs)])
    obs["availability"]["capacity"] = at
    assert execution_points(day, "CFFEX.IF2502", [daily], [(at, obs)])[0]["volume"] == 50


def test_execution_preserves_independent_settlement_field_clock():
    day, daily, obs = _opening_inputs(capacity=50)
    at = datetime.fromisoformat(obs["timestamp"])
    daily["settle"] = 3001
    daily["field_known_at"] = {"settle": LATE}
    close = execution_points(day, "CFFEX.IF2502", [daily], [(at, obs)])[1]
    assert close["settle"] == 3001
    assert close["field_known_at"]["settle"] == LATE


def test_close_execution_point_rejects_late_physical_close():
    day, daily, obs = _opening_inputs()
    at = datetime.fromisoformat(obs["timestamp"])
    daily["field_known_at"] = {"close": LATE}
    with pytest.raises(ValueError, match="daily close unavailable"):
        execution_points(day, "CFFEX.IF2502", [daily], [(at, obs)])


@pytest.mark.parametrize("invalid", [None, "date", "late", "naive", "offset", "session", "field"])
def test_settled_open_accepts_typed_utc_observations_only_at_open(invalid):
    day, daily, obs = _opening_inputs()
    at = datetime.fromisoformat(obs["timestamp"])
    obs.update(day=day, known_at=at, session_open=at)
    if invalid == "date":
        obs["day"] = day + timedelta(days=1)
    elif invalid == "late":
        obs["known_at"] = at + timedelta(seconds=1)
    elif invalid == "naive":
        obs["known_at"] = at.replace(tzinfo=None)
    elif invalid == "offset":
        obs["known_at"] = at.astimezone(ZONE)
    elif invalid == "session":
        obs["session_open"] = at - timedelta(minutes=1)
    elif invalid == "field":
        obs["field_known_at"] = {"price": at + timedelta(seconds=1)}
    if invalid:
        with pytest.raises(ValueError, match="invalid independent opening|unavailable at open"):
            execution_points(day, obs["symbol"], [daily], [(at, obs)], settled_open=True)
        return
    with pytest.raises(ValueError, match="missing independent opening observation fields"):
        execution_points(day, obs["symbol"], [daily], [(at, obs)])
    opening, _ = execution_points(day, obs["symbol"], [daily], [(at, obs)], settled_open=True)
    assert opening["opening_capacity"] == obs["capacity"]
    assert opening["open"] == obs["price"]
    assert opening["timestamp"] == at.isoformat()
