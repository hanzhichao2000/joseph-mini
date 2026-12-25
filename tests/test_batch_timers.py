import json
import random

import pytest
import yaml
from test_batch_weights import env_builder, rows, shanghai

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import ConfigError, load_config
from joseph_mini.batch_results import read_results

DAY = "2025-01-02"
CONTRACTS = ("CFFEX.IF2503", "CFFEX.IH2503", "CFFEX.IC2503", "CFFEX.IM2503", "CFFEX.IF2506")
CLOCKS = ("10:30", "10:31", "11:30", "13:01", "13:30", "13:31", "14:30", "14:31", "15:00")
SESSIONS = {
    "timezone": "Asia/Shanghai",
    "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
}


def minute_rows(late=None):
    """Five contracts' one-minute bars; ``late`` maps (symbol, clock) to a later known_at."""
    bars = []
    for number, clock in enumerate(CLOCKS):
        for index, symbol in enumerate(CONTRACTS):
            stamp = shanghai(DAY, clock)
            known = (late or {}).get((symbol, clock), stamp)
            bars.append(
                {
                    "day": DAY,
                    "subject": symbol,
                    "symbol": symbol,
                    "timestamp": stamp,
                    "known_at": known,
                    "open": 1000.0 + 100 * index + number,
                    "high": 2000.0,
                    "low": 500.0,
                    "close": 1000.5 + 100 * index + number,
                    "volume": 100.0,
                    "interval": 1,
                }
            )
    random.Random(7).shuffle(bars)
    return bars


def build(tmp_path, monkeypatch, *, late=None, params=None, sessions=SESSIONS):
    data = rows()
    data["future-bar-minute"] = minute_rows(late)
    data["execution-costs"] = [
        {
            "day": day,
            "subject": None,
            "timestamp": shanghai(prior, "15:00"),
            "symbol": symbol,
            "trading_date": day,
            "known_at": shanghai(prior, "15:00"),
            "rate": 0.0001,
            "fixed_per_lot": 0,
            "multiplier": 10.0,
        }
        for day, prior in (("2025-01-02", "2024-12-31"), ("2025-01-03", "2025-01-02"))
        for symbol in CONTRACTS
    ]
    path = env_builder(tmp_path, monkeypatch)(data)
    config = yaml.safe_load(path.read_text())
    config["plugins"] = ["timer_stub"]
    config["strategies"][0]["klass"] = "TimerStub"
    config["strategies"][0]["params"] = params or {}
    config["trading_gateway"] = {"params": {"fill_timing": "next_open"}}
    if sessions is not None:
        config["trading_sessions"] = sessions
    path.write_text(yaml.safe_dump(config))
    return path


def run(tmp_path, path):
    run_batch(
        load_config(path, start=DAY, end=DAY),
        base_dir=tmp_path / "work",
        output=tmp_path / "out",
        date_source="cli",
    )
    return read_results(tmp_path / "out").instances["strategy-1"]


def local(clock):
    return shanghai(DAY, clock)


LATE_OPEN = {(CONTRACTS[0], "14:30"): shanghai(DAY, "14:30:30")}


def test_pure_timer_strategy_replays_minute_bars_through_run_batch(tmp_path, monkeypatch):
    instance = run(tmp_path, build(tmp_path, monkeypatch, late=LATE_OPEN))
    decisions = instance.tables["decisions"].to_pylist()
    by_time = {}
    for row in decisions:
        by_time.setdefault(row["timestamp"], []).append(row)
    assert sorted(by_time) == [local("10:30"), local("11:30"), local("13:30")]
    CLOCK_OF = {local(c): c for c in CLOCKS}
    for clock, rows_at in by_time.items():
        assert sorted(r["symbol"] for r in rows_at) == sorted(CONTRACTS)
        payload = json.loads(rows_at[0]["payload"])
        boundary = f"{DAY}T{CLOCK_OF[clock]}:00+08:00"
        assert payload["boundary"] == payload["scheduled_time"] == boundary
        assert payload["fired_time"] == payload["event_time"] == payload["visible_time"] == boundary

    orders = {r["order_id"]: r for r in instance.tables["orders"].to_pylist()}
    fills = instance.tables["fills"].to_pylist()
    expected_fill = {local("10:30"): "10:31", local("11:30"): "13:01", local("13:30"): "13:31"}
    assert len(fills) == 15
    for fill in fills:
        placed = orders[fill["order_id"]]["submitted_at"]
        assert orders[fill["order_id"]]["placed_at"] > placed
        assert fill["filled_at"] == local(expected_fill[placed])
        index = CONTRACTS.index(fill["symbol"])
        assert fill["fill_price"] == 1000.0 + 100 * index + CLOCKS.index(expected_fill[placed])

    (warning,) = [w for w in instance.summary["warnings"] if w["code"].startswith("timer")]
    reasons = {
        (r["subscription_id"], r["boundary"][11:16], r["reason"]) for r in warning["records"]
    }
    assert ("hourly", "09:30", "session endpoint excluded") in reasons
    assert ("hourly", "12:30", "session break") in reasons
    assert ("hourly", "14:30", "subscription expired") in reasons
    (missed,) = [r for r in warning["records"] if r["subscription_id"] == "late"]
    assert missed["status"] == "not_placed"
    assert "missed open" in missed["reason"]
    # No backfill: the 14:31 open after the late bar is never used for the late decision.
    assert all(fill["filled_at"] != local("14:31") for fill in fills)
    held = {p["symbol"] for p in instance.summary["warnings"][0]["positions"]}
    assert CONTRACTS[0] in held


def test_late_required_contract_fails_by_default(tmp_path, monkeypatch):
    late = {**LATE_OPEN, (CONTRACTS[3], "13:30"): shanghai(DAY, "13:30:20")}
    with pytest.raises(BatchError, match=f"required input {CONTRACTS[3]}.*missing"):
        run(tmp_path, build(tmp_path, monkeypatch, late=late))


def test_late_required_contract_skips_with_reason_when_configured(tmp_path, monkeypatch):
    late = {**LATE_OPEN, (CONTRACTS[3], "13:30"): shanghai(DAY, "13:30:20")}
    path = build(tmp_path, monkeypatch, late=late, params={"on_missing_input": "skip"})
    instance = run(tmp_path, path)
    stamps = {r["timestamp"] for r in instance.tables["decisions"].to_pylist()}
    assert stamps == {local("10:30"), local("11:30")}
    (warning,) = [w for w in instance.summary["warnings"] if w["code"].startswith("timer")]
    (skipped,) = [
        r
        for r in warning["records"]
        if r["subscription_id"] == "hourly" and r["boundary"][11:16] == "13:30"
    ]
    assert skipped["status"] == "skipped"
    assert CONTRACTS[3] in skipped["reason"]
    assert all(f["filled_at"] != local("13:31") for f in instance.tables["fills"].to_pylist())


def test_timer_strategy_requires_trading_sessions(tmp_path, monkeypatch):
    with pytest.raises(BatchError, match="trading_sessions"):
        run(tmp_path, build(tmp_path, monkeypatch, sessions=None))


def test_trading_sessions_config_rejects_unquoted_or_invalid_times(tmp_path, monkeypatch):
    path = build(tmp_path, monkeypatch)
    text = path.read_text().replace("'13:00'", "13:00")
    assert "start: 13:00" in text
    path.write_text(text)
    with pytest.raises(ValueError, match="trading_sessions.windows.1.start"):
        load_config(path, start=DAY, end=DAY)
    config = yaml.safe_load(build(tmp_path, monkeypatch).read_text())
    config["trading_sessions"]["timezone"] = "Nowhere/Invalid"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match="trading_sessions"):
        load_config(path, start=DAY, end=DAY)
