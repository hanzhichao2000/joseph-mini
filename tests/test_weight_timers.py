import importlib
import json

import pytest
import yaml
from test_batch_weights import shanghai
from test_minute_interval_clock import DAYS, build, dataset, run  # noqa: F401

from joseph_mini.batch import BatchError

CLOCKS = ("09:31", "13:01", "13:02", "14:55", "14:56", "15:00")
SESSIONS = {
    "timezone": "Asia/Shanghai",
    "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
}
CONTRACTS = ("CFFEX.IF2502", "CFFEX.IF2503")


def timer_rows(late=None, clocks=CLOCKS):
    """One-minute bars whose open encodes the clock; ``late`` maps (day, symbol, clock) to a
    later known_at clock."""
    return [
        {
            "day": day,
            "subject": "IF",
            "symbol": symbol,
            "timestamp": shanghai(day, clock),
            "known_at": shanghai(day, (late or {}).get((day, symbol, clock), clock)),
            "open": 3000.0 + index,
            "high": 3000.0 + index,
            "low": 3000.0 + index,
            "close": 3000.0 + index,
            "volume": 100.0 + 10 * number,
            "interval": 1,
        }
        for day in DAYS
        for number, symbol in enumerate(CONTRACTS)
        for index, clock in enumerate(clocks)
    ]


def select_by_open_interest_rows(data):
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["open_interest"] = 3000.0


@pytest.fixture
def timer_config(build, monkeypatch):  # noqa: F811
    import batch_fixture
    from minute_interval_stub import IntervalProvider

    monkeypatch.setattr(
        IntervalProvider, "coverage", staticmethod(batch_fixture.FixtureProvider.coverage)
    )
    monkeypatch.setattr(
        IntervalProvider,
        "iter_events",
        staticmethod(batch_fixture.FixtureProvider.iter_events),
    )
    monkeypatch.setattr(IntervalProvider, "acquire", batch_fixture.FixtureProvider.acquire)

    def make(data=None, **params):
        data = dataset(data or timer_rows())
        select_by_open_interest_rows(data)
        path = build(data, ("WeightTimerStub",))
        config = yaml.safe_load(path.read_text())
        config["universe"] = {"plugins": ["futures"], "filters": {}}
        config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
        config["trading_sessions"] = SESSIONS
        config["trading_gateway"] = {"params": {"fill_timing": "next_open"}}
        config["strategies"][0]["params"].update(params)
        path.write_text(yaml.safe_dump(config))
        importlib.import_module("minute_interval_stub").WeightTimerStub.seen.clear()
        return path

    return make


def fills(result):
    return [
        (fill["symbol"], str(fill["filled_at"])[:16].replace("T", " "), fill["fill_price"])
        for fill in result.instances["strategy-1"].tables["fills"].to_pylist()
    ]


def warnings(result):
    return {
        item["code"]: item
        for item in result.instances["strategy-1"].summary["warnings"]
        if item["code"] == "timer_boundaries_not_executed"
    }


def test_weight_timers_enter_and_exit_a_daily_resolved_product_at_the_next_open(
    tmp_path, timer_config
):
    result = run(tmp_path, timer_config())
    assert fills(result) == [
        ("CFFEX.IF2502", "2025-01-02 13:02", 3002.0),
        ("CFFEX.IF2502", "2025-01-02 14:56", 3004.0),
        ("CFFEX.IF2503", "2025-01-03 13:02", 3002.0),
        ("CFFEX.IF2503", "2025-01-03 14:56", 3004.0),
    ]
    seen = importlib.import_module("minute_interval_stub").WeightTimerStub.seen
    # The 13:01 decision reads the completed 13:01 bars as data, never the 13:02 bars.
    assert [(name, at.strftime("%d %H:%M"), bars) for name, at, bars in seen] == [
        ("entry", "02 13:01", {"CFFEX.IF2502": 100.0, "CFFEX.IF2503": 110.0}),
        ("exit", "02 14:55", {"CFFEX.IF2502": 100.0, "CFFEX.IF2503": 110.0}),
        ("entry", "03 13:01", {"CFFEX.IF2502": 100.0, "CFFEX.IF2503": 110.0}),
        ("exit", "03 14:55", {"CFFEX.IF2502": 100.0, "CFFEX.IF2503": 110.0}),
    ]
    decisions = result.instances["strategy-1"].tables["decisions"].to_pylist()
    assert [(d["symbol"], d["weight"]) for d in decisions] == [
        ("IF", 0.3),
        ("IF", 0.0),
        ("IF", 0.3),
        ("IF", 0.0),
    ]
    assert [d["decision_id"] for d in decisions] == [
        "2025-01-02#0",
        "2025-01-02#1",
        "2025-01-03#0",
        "2025-01-03#1",
    ]
    first = json.loads(decisions[0]["payload"])
    assert first["subscription_id"] == "entry"
    assert first["scheduled_time"] == first["fired_time"] == "2025-01-02T13:01:00+08:00"
    assert first["event_time"] == first["visible_time"] == "2025-01-02T13:01:00+08:00"


def test_a_late_target_bar_fails_by_default_and_skips_with_reason(tmp_path, timer_config):
    late = {("2025-01-03", "CFFEX.IF2503", "13:01"): "13:02"}
    with pytest.raises(BatchError, match=r"target IF \(CFFEX.IF2503\) .*13:01.* missing"):
        run(tmp_path, timer_config(timer_rows(late)))
    result = run(tmp_path / "skip", timer_config(timer_rows(late), on_missing="skip"))
    (record,) = warnings(result)["timer_boundaries_not_executed"]["records"]
    assert record["status"] == "skipped"
    assert "CFFEX.IF2503" in record["reason"]
    # Jan 3 enters nowhere: the other contract's bar never substitutes the late one.
    assert ("CFFEX.IF2503", "2025-01-03 13:02", 3002.0) not in fills(result)
    assert all(
        symbol == "CFFEX.IF2502" or day.startswith("2025-01-03") for symbol, day, _ in fills(result)
    )


def test_a_required_product_resolves_to_its_day_contract(tmp_path, timer_config):
    late = {("2025-01-02", "CFFEX.IF2503", "14:55"): "14:56"}
    # IF2503 is not the 2 January contract, so its late bar does not hold the exit.
    result = run(tmp_path, timer_config(timer_rows(late), requires=["IF"]))
    assert len(fills(result)) == 4
    late = {("2025-01-02", "CFFEX.IF2502", "14:55"): "14:56"}
    with pytest.raises(BatchError, match=r"required input IF \(CFFEX.IF2502\)"):
        run(tmp_path / "fail", timer_config(timer_rows(late), requires=["IF"]))


def test_weight_timers_off_the_clock_grid_fail_with_reason(tmp_path, timer_config):
    config = timer_config(timers={"entry": [-119.5, 0.3]})
    with pytest.raises(BatchError, match=r"13:00:30.* not the end of a 1-minute clock bar"):
        run(tmp_path, config)


def test_overlapping_managed_scopes_at_one_instant_fail(tmp_path, timer_config):
    timers = {"entry": [-119, 0.3], "hedge": [-119, 0.0]}
    with pytest.raises(
        BatchError, match=r"overlapping targets for CFFEX.IF2502 .* entry and hedge"
    ):
        run(tmp_path, timer_config(timers=timers))
    timers = {"entry": [-119, 0.3], "risk": [-119, None]}
    with pytest.raises(BatchError, match=r"overlapping managed scope for CFFEX.IF2502"):
        run(tmp_path / "logical", timer_config(timers=timers, scope={"risk": ["IF"]}))
    # A physical scope is disjoint from the 2 January contract but meets the 3 January one.
    with pytest.raises(
        BatchError, match=r"overlapping managed scope for CFFEX.IF2503 at 2025-01-03T13:01"
    ):
        run(tmp_path / "rolled", timer_config(timers=timers, scope={"risk": ["CFFEX.IF2503"]}))


def test_a_weight_timer_schedules_a_later_day_exit_on_the_clock_grid(tmp_path, timer_config):
    timers = {"entry": [-119, 0.3]}
    request = ["exit", "2025-01-03T14:55:00+08:00", 0.0]
    result = run(tmp_path, timer_config(timers=timers, request=request))
    seen = importlib.import_module("minute_interval_stub").WeightTimerStub.seen
    assert [(name, at.strftime("%d %H:%M")) for name, at, _ in seen] == [
        ("entry", "02 13:01"),
        ("entry", "03 13:01"),
        ("exit", "03 14:55"),
    ]
    assert fills(result)[-1] == ("CFFEX.IF2503", "2025-01-03 14:56", 3004.0)
    request = ["exit", "2025-01-03T14:55:30+08:00", 0.0]
    with pytest.raises(BatchError, match=r"exit@.*14:55:30.* not the end of a 1-minute clock"):
        run(tmp_path / "off", timer_config(timers=timers, request=request))


@pytest.mark.parametrize(
    "late,policy", [(False, "fail"), (True, "fail"), (True, "skip"), (False, "target")]
)
def test_weight_timer_spot_pit_and_next_futures_fill(
    tmp_path, timer_config, monkeypatch, late, policy
):
    from datetime import date

    from joseph_dal import CoverageCell

    stub = importlib.import_module("minute_interval_stub").WeightTimerStub
    original = stub.demands
    original_decide = stub.decide_timer
    seen_spot = []

    def decide(self, invocation, view):
        seen_spot.append((invocation.boundary, list(view.rows("spot-bar-minute"))))
        if policy == "target":
            return {"000300.SH": 0.3}
        return original_decide(self, invocation, view)

    monkeypatch.setattr(stub, "decide_timer", decide)

    def demands(self, start, end):
        return original(self, start, end) + [
            CoverageCell("spot-bar-minute", date.fromisoformat(day), "000300.SH", 1) for day in DAYS
        ]

    monkeypatch.setattr(stub, "demands", demands)
    path = timer_config(requires=["000300.SH"], on_missing="fail" if policy == "target" else policy)
    config = yaml.safe_load(path.read_text())
    config["dal"]["sources"]["spot-bar-minute"] = ["fixture"]
    path.write_text(yaml.safe_dump(config))
    data_path = tmp_path / "rows.json"
    data = json.loads(data_path.read_text())
    data["spot-bar-minute"] = [
        {
            "day": day,
            "subject": "000300.SH",
            "symbol": "000300.SH",
            "instrument": "000300.SH",
            "timestamp": shanghai(day, clock),
            "known_at": shanghai(day, "13:02" if late and clock == "13:01" else clock),
            "interval": 1,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
            "asset_type": "INDEX",
            "tradable": False,
        }
        for day in DAYS
        for clock in ("13:01", "13:02", "14:55")
    ]
    data_path.write_text(json.dumps(data))
    if policy == "target":
        with pytest.raises(BatchError, match="spot timer input cannot be an order target"):
            run(tmp_path, path)
        return
    if late and policy == "fail":
        with pytest.raises(BatchError, match="required input 000300.SH"):
            run(tmp_path, path)
        return
    result = run(tmp_path, path)
    if late:
        records = warnings(result)["timer_boundaries_not_executed"]["records"]
        assert sum(record["status"] == "skipped" for record in records) == 2
        assert fills(result) == []
    else:
        assert fills(result)[0][:2] == ("CFFEX.IF2502", "2025-01-02 13:02")
        assert any(rows for at, rows in seen_spot if at.hour == 13 and at.minute == 1)
        assert all(symbol.startswith("CFFEX.") for symbol, _, _ in fills(result))
