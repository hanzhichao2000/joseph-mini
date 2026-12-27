import json
import random

import pytest
import yaml
from test_batch_weights import FIXTURE_PROVIDER_FOR, env_builder, rows, shanghai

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


def minute_rows(late=None, clocks=CLOCKS, interval=1, day=DAY, civil=None, drop=()):
    """Five contracts' bars; ``late`` maps (symbol, clock) to a later known_at.

    ``civil`` is the calendar date of the clocks when it differs from the trading ``day``;
    ``drop`` lists (symbol, clock) pairs without a row.
    """
    bars = []
    for number, clock in enumerate(clocks):
        for index, symbol in enumerate(CONTRACTS):
            if (symbol, clock) in drop:
                continue
            stamp = shanghai(civil or day, clock)
            known = (late or {}).get((symbol, clock), stamp)
            bars.append(
                {
                    "day": day,
                    "subject": symbol,
                    "symbol": symbol,
                    "timestamp": stamp,
                    "known_at": known,
                    "open": 1000.0 + 100 * index + number,
                    "high": 2000.0,
                    "low": 500.0,
                    "close": 1000.5 + 100 * index + number,
                    "volume": 100.0,
                    "interval": interval,
                }
            )
    random.Random(7).shuffle(bars)
    return bars


def build(
    tmp_path,
    monkeypatch,
    *,
    late=None,
    params=None,
    sessions=SESSIONS,
    clocks=CLOCKS,
    interval=1,
    bars=None,
):
    data = rows()
    data["future-bar-minute"] = bars or minute_rows(late, clocks, interval)
    terms_template = data["execution-terms"][0]
    terms_fields = list(terms_template["field_known_at"])
    data["execution-terms"] = []
    data["future-contract-catalog"] = []
    for day, prior in (("2025-01-02", "2024-12-31"), ("2025-01-03", "2025-01-02")):
        clock = shanghai(prior, "09:00")
        for symbol in CONTRACTS:
            row = {
                **terms_template,
                "day": day,
                "effective_from": day,
                "effective_to": day,
                "symbol": symbol,
                "timestamp": clock,
                "known_at": clock,
                "field_known_at": dict.fromkeys(terms_fields, clock),
            }
            data["execution-terms"].append(row)
        for symbol in CONTRACTS:
            product = symbol.rstrip("0123456789")
            data["future-contract-catalog"].append(
                {
                    "day": day,
                    "subject": product,
                    "product": product,
                    "symbol": symbol,
                    "listing_date": "2024-06-01",
                    "maturity_date": "2025-03-21",
                    "multiplier": 10.0,
                    "tick_size": 0.2,
                    "timestamp": clock,
                    "known_at": clock,
                    "field_known_at": {
                        name: clock
                        for name in (
                            "product",
                            "listing_date",
                            "maturity_date",
                            "multiplier",
                            "tick_size",
                        )
                    },
                }
            )
    path = env_builder(tmp_path, monkeypatch)(data)
    config = yaml.safe_load(path.read_text())
    config["plugins"] = ["timer_stub"]
    config["strategies"][0]["klass"] = "TimerStub"
    config["strategies"][0]["params"] = params or {}
    config["trading_gateway"] = {"params": {"fill_timing": "next_open"}}
    config["dal"]["sources"] = {
        "trading-calendar": ["fixture"],
        "future-bar-minute": ["fixture"],
        "execution-terms": ["fixture-terms"],
        "future-contract-catalog": ["fixture-catalog"],
    }
    if sessions is not None:
        config["trading_sessions"] = sessions
    path.write_text(yaml.safe_dump(config))
    return path


def run(tmp_path, path, output="out", end=DAY):
    run_batch(
        load_config(path, start=DAY, end=end),
        base_dir=tmp_path / f"{output}-work",
        output=tmp_path / output,
        date_source="cli",
    )
    return read_results(tmp_path / output).instances["strategy-1"]


def local(clock):
    return shanghai(DAY, clock)


LATE_OPEN = {(CONTRACTS[0], "14:30"): shanghai(DAY, "14:30:30")}


def test_pure_timer_strategy_replays_minute_bars_through_run_batch(tmp_path, monkeypatch):
    instance = run(tmp_path, build(tmp_path, monkeypatch, late=LATE_OPEN))
    decisions = instance.tables["decisions"].to_pylist()
    by_time = {}
    for row in decisions:
        by_time.setdefault(row["timestamp"], []).append(row)
    assert sorted(by_time) == [local(c) for c in ("10:30", "11:30", "13:30", "14:30")]
    CLOCK_OF = {local(c): c for c in CLOCKS}
    (late_row,) = by_time.pop(local("14:30"))
    late_times = json.loads(late_row["payload"])
    assert late_times["fired_time"] == f"{DAY}T14:30:00+08:00"
    assert late_times["event_time"] is None
    for clock, rows_at in by_time.items():
        assert sorted(r["symbol"] for r in rows_at) == sorted(CONTRACTS)
        payload = json.loads(rows_at[0]["payload"])
        boundary = f"{DAY}T{CLOCK_OF[clock]}:00+08:00"
        assert payload["boundary"] == payload["scheduled_time"] == boundary
        assert payload["fired_time"] == payload["event_time"] == payload["visible_time"] == boundary

    orders = {r["order_id"]: r for r in instance.tables["orders"].to_pylist()}
    fills = instance.tables["fills"].to_pylist()
    expected_fill = {
        local("10:30"): "10:31",
        local("11:30"): "13:01",
        local("13:30"): "13:31",
        # The 14:30 bar is late, but the order still fills at the first open after 14:30.
        local("14:30"): "14:31",
    }
    assert len(fills) == 16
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
    assert not [r for r in warning["records"] if r["subscription_id"] == "late"]
    held = {p["symbol"] for p in instance.summary["warnings"][0]["positions"]}
    assert CONTRACTS[0] not in held


def test_released_order_fills_at_a_bar_arriving_in_its_release_step(tmp_path, monkeypatch):
    # The late 14:30 bar becomes visible exactly when the 14:31 bar closes.
    late = {(CONTRACTS[0], "14:30"): shanghai(DAY, "14:31")}
    instance = run(tmp_path, build(tmp_path, monkeypatch, late=late))
    (order,) = [
        o
        for o in instance.tables["orders"].to_pylist()
        if o["quantity"]
        and o["submitted_at"] == local("14:30")
        and o["symbol"] == CONTRACTS[0]
        and o["side"] == "SELL"
    ]
    assert order["filled_at"] == local("14:31")
    assert order["average_fill_price"] == 1007.0


def fills_of(instance):
    return [
        (f["symbol"], f["filled_at"], f["fill_price"]) for f in instance.tables["fills"].to_pylist()
    ]


def test_mid_bar_timer_fills_at_the_first_open_after_it(tmp_path, monkeypatch):
    clocks = ("13:01", "13:02", "13:03", "15:00")
    path = build(tmp_path, monkeypatch, params={"scenario": "mid_bar"}, clocks=clocks)
    instance = run(tmp_path, path)
    (decision,) = instance.tables["decisions"].to_pylist()
    assert decision["timestamp"] == shanghai(DAY, "13:01:30")
    (order,) = instance.tables["orders"].to_pylist()
    assert order["submitted_at"] == shanghai(DAY, "13:01:30")
    # The (13:01, 13:02] bar opened before the timer; the (13:02, 13:03] bar is the first fill.
    assert fills_of(instance) == [(CONTRACTS[0], local("13:03"), 1002.0)]


def test_minute_timer_over_five_minute_bars_fills_at_next_five_minute_open(tmp_path, monkeypatch):
    clocks = ("10:30", "10:35", "10:40", "15:00")
    path = build(
        tmp_path, monkeypatch, params={"scenario": "five_minute"}, clocks=clocks, interval=5
    )
    instance = run(tmp_path, path)
    (decision,) = instance.tables["decisions"].to_pylist()
    assert decision["timestamp"] == shanghai(DAY, "10:31")
    assert fills_of(instance) == [(CONTRACTS[0], local("10:40"), 1002.0)]


def test_target_without_a_visible_bar_follows_the_missing_input_policy(tmp_path, monkeypatch):
    clocks = ("13:02", "13:03", "15:00")
    with pytest.raises(BatchError, match=f"no visible completed {CONTRACTS[0]} bar"):
        run(tmp_path, build(tmp_path, monkeypatch, params={"scenario": "mid_bar"}, clocks=clocks))
    params = {"scenario": "mid_bar", "on_missing_input": "skip"}
    instance = run(tmp_path, build(tmp_path, monkeypatch, params=params, clocks=clocks), "skip")
    assert instance.tables["decisions"].to_pylist() == []
    (warning,) = [w for w in instance.summary["warnings"] if w["code"].startswith("timer")]
    assert warning["records"][0]["status"] == "skipped"


def test_night_session_template_admits_a_pinned_calendar(tmp_path, monkeypatch):
    sessions = {
        "timezone": "Asia/Shanghai",
        "windows": [
            {"start": "21:00", "end": "23:00", "previous_evening": True},
            {"start": "09:30", "end": "11:30"},
            {"start": "13:00", "end": "15:00"},
        ],
    }
    clocks = ("13:01", "13:02", "13:03", "15:00")
    params = {"scenario": "mid_bar"}
    path = build(tmp_path, monkeypatch, params=params, clocks=clocks, sessions=sessions)
    run(tmp_path, path, "automatic")
    receipts = sorted((tmp_path / "automatic-work" / "cache").rglob("receipt.json"))
    pins = {}
    for receipt in receipts:
        pins.setdefault(json.loads(receipt.read_text())["capability_id"], []).append(
            str(receipt.parent)
        )
    config = yaml.safe_load(path.read_text())
    config["dal"] = {
        "sources": {
            capability: [FIXTURE_PROVIDER_FOR.get(capability, "fixture")] for capability in pins
        },
        "revisions": pins,
    }
    path.write_text(yaml.safe_dump(config))
    instance = run(tmp_path, path, "pinned")
    assert fills_of(instance) == [(CONTRACTS[0], local("13:03"), 1002.0)]


def test_late_required_contract_fails_by_default(tmp_path, monkeypatch):
    late = {**LATE_OPEN, (CONTRACTS[3], "13:30"): shanghai(DAY, "13:30:20")}
    with pytest.raises(BatchError, match=f"required input {CONTRACTS[3]}.*missing"):
        run(tmp_path, build(tmp_path, monkeypatch, late=late))


def test_late_required_contract_skips_with_reason_when_configured(tmp_path, monkeypatch):
    late = {**LATE_OPEN, (CONTRACTS[3], "13:30"): shanghai(DAY, "13:30:20")}
    path = build(tmp_path, monkeypatch, late=late, params={"on_missing_input": "skip"})
    instance = run(tmp_path, path)
    stamps = {r["timestamp"] for r in instance.tables["decisions"].to_pylist()}
    # The 13:30 hourly decision is skipped; the 14:30 once still decides.
    assert stamps == {local("10:30"), local("11:30"), local("14:30")}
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


def capital_rows(closes=None):
    """A one-minute and a five-minute contract; ``closes`` overrides (symbol, clock) closes."""
    series = {
        CONTRACTS[0]: (1, ("10:31", "13:01", "13:02", "13:03", "15:00")),
        CONTRACTS[1]: (5, ("10:35", "13:05", "13:10", "15:00")),
    }
    bars = []
    for symbol, (_, clocks) in series.items():
        for number, clock in enumerate(clocks):
            stamp = shanghai(DAY, clock)
            bars.append(
                {
                    "day": DAY,
                    "subject": symbol,
                    "symbol": symbol,
                    "timestamp": stamp,
                    "known_at": stamp,
                    "open": 1000.0 + number,
                    "high": 6000.0,
                    "low": 5.0,
                    "close": (closes or {}).get((symbol, clock), 1000.5 + number),
                    "volume": 100.0,
                    "interval": 1,
                }
            )
    return bars


def capital_run(tmp_path, monkeypatch, name, closes=None):
    (tmp_path / name).mkdir()
    path = build(
        tmp_path / name, monkeypatch, params={"scenario": "capital"}, bars=capital_rows(closes)
    )
    instance = run(tmp_path / name, path)
    orders = [
        (o["symbol"], o["quantity"], o["submitted_at"])
        for o in instance.tables["orders"].to_pylist()
    ]
    admitted = [
        (a["decision_id"], a["requested_quantity"], a["admitted_quantity"])
        for a in instance.tables["allocations"].to_pylist()
    ]
    return instance, orders, admitted


def test_one_fire_is_admitted_at_the_fire_time_against_prior_state_only(tmp_path, monkeypatch):
    instance, orders, admitted = capital_run(tmp_path, monkeypatch, "base")
    fire = shanghai(DAY, "13:01:30")
    mid = [order for order in orders if order[2] == fire]
    # Mixed one-minute and five-minute targets of one fire are admitted together at the fire.
    assert sorted(symbol for symbol, _, _ in mid) == sorted(CONTRACTS[:2])
    quantities = {symbol: quantity for symbol, quantity, _ in mid}
    assert quantities[CONTRACTS[0]] == 500.0
    assert 0 < quantities[CONTRACTS[1]] < 100000.0
    fills = {(s, at) for s, at, _ in fills_of(instance)}
    assert fills == {(CONTRACTS[0], local("13:01")), (CONTRACTS[0], local("13:03"))}
    # Bars that close after the fire, before each order's release, cannot change admission.
    closes = {(CONTRACTS[0], "13:02"): 10.0, (CONTRACTS[1], "13:05"): 5000.0}
    _, perturbed_orders, perturbed_admitted = capital_run(tmp_path, monkeypatch, "late", closes)
    assert perturbed_orders == orders
    assert perturbed_admitted == admitted


def outcome(instance):
    decisions = sorted(
        (r["timestamp"], r["symbol"], r["target_quantity"], r["payload"])
        for r in instance.tables["decisions"].to_pylist()
    )
    return decisions, sorted(fills_of(instance))


def test_contracts_admitted_in_separate_batches_decide_and_fill_as_one(tmp_path, monkeypatch):
    whole = outcome(run(tmp_path, build(tmp_path, monkeypatch, late=LATE_OPEN), "whole"))
    monkeypatch.setenv("JOSEPH_TIMER_SPLIT", "1")
    path = build(tmp_path, monkeypatch, late=LATE_OPEN)
    split = run(tmp_path, path, "split")
    receipts = list((tmp_path / "split-work" / "cache").rglob("receipt.json"))
    minute = [r for r in receipts if "future-bar-minute" in r.read_text()]
    assert len(minute) == len(CONTRACTS)
    assert outcome(split) == whole


def test_duplicate_bar_rows_fail_with_reason(tmp_path, monkeypatch):
    bars = minute_rows(LATE_OPEN)
    bars.append(dict(bars[0]))
    symbol = bars[0]["symbol"]
    with pytest.raises(BatchError, match=f"duplicate bar for {symbol} .*not deduplicated"):
        run(tmp_path, build(tmp_path, monkeypatch, bars=bars))


def timer_warning(instance):
    (warning,) = [w for w in instance.summary["warnings"] if w["code"].startswith("timer")]
    return warning["records"]


GAP = ("10:30", "10:31", "13:30", "13:31", "14:30", "14:31", "15:00")


def test_feed_gap_fails_its_boundaries_by_default(tmp_path, monkeypatch):
    path = build(tmp_path, monkeypatch, clocks=GAP)
    with pytest.raises(BatchError, match=f"required input {CONTRACTS[0]}.*11:30.*missing"):
        run(tmp_path, path)


def test_feed_gap_skips_its_boundaries_with_reason_and_resumes_after(tmp_path, monkeypatch):
    path = build(tmp_path, monkeypatch, clocks=GAP, params={"on_missing_input": "skip"})
    instance = run(tmp_path, path)
    stamps = {r["timestamp"] for r in instance.tables["decisions"].to_pylist()}
    assert stamps == {local("10:30"), local("13:30"), local("14:30")}
    (skipped,) = [r for r in timer_warning(instance) if "missing" in r["reason"]]
    assert skipped["status"] == "skipped"
    assert skipped["boundary"] == f"{DAY}T11:30:00+08:00"
    orders = {r["order_id"]: r for r in instance.tables["orders"].to_pylist()}
    filled = {
        (orders[f["order_id"]]["submitted_at"], f["filled_at"])
        for f in instance.tables["fills"].to_pylist()
    }
    assert filled == {
        (local("10:30"), local("10:31")),
        (local("13:30"), local("13:31")),
        (local("14:30"), local("14:31")),
    }


def test_timed_flatten_during_a_feed_gap_is_submitted_at_fire_and_fills_at_next_open(
    tmp_path, monkeypatch
):
    clocks = ("10:30", "10:31", "13:05", "15:00")
    path = build(tmp_path, monkeypatch, clocks=clocks, params={"scenario": "flatten"})
    instance = run(tmp_path, path)
    flatten = [r for r in instance.tables["decisions"].to_pylist() if r["target_quantity"] == 0]
    assert [r["timestamp"] for r in flatten] == [shanghai(DAY, "13:01:30")]
    # No bar arrives between 10:31 and 13:05: the flatten is still submitted at the fire
    # time and waits for the first later open instead of failing or being backfilled.
    (close,) = [o for o in instance.tables["orders"].to_pylist() if o["offset"] == "CLOSE"]
    assert close["submitted_at"] == local("13:01:30")
    assert close["placed_at"] == close["filled_at"] == local("13:05")
    assert fills_of(instance) == [
        (CONTRACTS[0], local("10:31"), 1001.0),
        (CONTRACTS[0], local("13:05"), 1002.0),
    ]
    assert instance.tables["positions"].num_rows == 0


def test_timed_flatten_without_a_later_bar_is_not_placed_with_reason(tmp_path, monkeypatch):
    clocks = ("10:30", "10:31")
    path = build(tmp_path, monkeypatch, clocks=clocks, params={"scenario": "flatten"})
    instance = run(tmp_path, path)
    assert fills_of(instance) == [(CONTRACTS[0], local("10:31"), 1001.0)]
    (record,) = [r for r in timer_warning(instance) if r["subscription_id"] == "flatten"]
    assert record["status"] == "not_placed"
    assert "not backfilled" in record["reason"]
    held = instance.tables["positions"].to_pylist()
    assert [(p["symbol"], p["quantity"]) for p in held] == [(CONTRACTS[0], 2.0)]


def test_old_contract_stays_on_its_own_bars_after_a_roll(tmp_path, monkeypatch):
    instance = run(tmp_path, build(tmp_path, monkeypatch, params={"scenario": "roll"}))
    assert fills_of(instance) == [
        (CONTRACTS[0], local("10:31"), 1001.0),
        (CONTRACTS[4], local("13:31"), 1405.0),
        (CONTRACTS[0], local("14:31"), 1007.0),
    ]
    held = [(p["symbol"], p["quantity"]) for p in instance.tables["positions"].to_pylist()]
    assert held == [(CONTRACTS[4], 3.0)]


def test_roll_signal_is_never_substituted_by_the_new_contract(tmp_path, monkeypatch):
    # The old contract has no bars from 13:30 until its settlement bar; the new one trades.
    drop = {(CONTRACTS[0], clock) for clock in ("13:30", "13:31", "14:30", "14:31")}
    bars = minute_rows(drop=drop)
    with pytest.raises(BatchError, match=f"required input {CONTRACTS[0]}.*13:30.*missing"):
        run(tmp_path, build(tmp_path, monkeypatch, params={"scenario": "roll"}, bars=bars))
    params = {"scenario": "roll", "on_missing_input": "skip"}
    instance = run(tmp_path, build(tmp_path, monkeypatch, params=params, bars=bars), "skip")
    records = {r["subscription_id"]: r for r in timer_warning(instance)}
    assert records["roll"]["status"] == "skipped"
    assert CONTRACTS[0] in records["roll"]["reason"]
    # The old position closes at its own next bar, never at the new contract's 14:31 bar.
    assert fills_of(instance) == [
        (CONTRACTS[0], local("10:31"), 1001.0),
        (CONTRACTS[0], local("15:00"), 1008.0),
    ]
    assert instance.tables["positions"].to_pylist() == []


NEXT = "2025-01-03"
NIGHT = {
    "timezone": "Asia/Shanghai",
    "windows": [
        {"start": "21:00", "end": "23:00", "previous_evening": True},
        {"start": "09:30", "end": "11:30"},
        {"start": "13:00", "end": "15:00"},
    ],
}


def test_evening_session_belongs_to_the_next_trading_day(tmp_path, monkeypatch):
    bars = [
        *minute_rows(clocks=("10:30", "15:00")),
        *minute_rows(clocks=("22:00", "22:01", "23:00"), day=NEXT, civil=DAY),
        *minute_rows(clocks=("10:30", "10:31", "15:00"), day=NEXT),
    ]
    path = build(tmp_path, monkeypatch, params={"scenario": "night"}, sessions=NIGHT, bars=bars)
    instance = run(tmp_path, path, end=NEXT)
    decisions = [
        (r["trading_date"].isoformat(), r["timestamp"], r["target_quantity"])
        for r in instance.tables["decisions"].to_pylist()
    ]
    assert decisions == [
        (NEXT, local("22:00"), 1.0),
        (NEXT, shanghai(NEXT, "10:30"), 0.0),
    ]
    fills = [
        (f["trading_date"].isoformat(), f["filled_at"])
        for f in instance.tables["fills"].to_pylist()
    ]
    assert fills == [(NEXT, local("22:01")), (NEXT, shanghai(NEXT, "10:31"))]
    # The evening before the first day follows a market closure, so it is not held.
    (closure,) = [r for r in timer_warning(instance) if "evening" in (r["reason"] or "")]
    assert closure["boundary"] == "2024-12-31T21:00:00+08:00"


def configured(tmp_path, monkeypatch, timers, *, scenario="flatten", klass=None):
    clocks = ("10:30", "10:31", "13:05", "14:30", "14:31", "15:00")
    path = build(tmp_path, monkeypatch, clocks=clocks, params={"scenario": scenario})
    config = yaml.safe_load(path.read_text())
    config["strategies"][0]["timers"] = timers
    if klass:
        config["strategies"][0]["klass"] = klass
    path.write_text(yaml.safe_dump(config))
    return path


def effective(tmp_path, output="out"):
    (strategy,) = read_results(tmp_path / output).run["strategies"]
    return [(item["id"], item.get("at"), item["source"]) for item in strategy["timers"]]


def test_configured_timers_append_or_replace_by_id(tmp_path, monkeypatch):
    late = {"id": "late", "kind": "once", "at": f"{DAY}T14:30:00+08:00"}
    instance = run(tmp_path, configured(tmp_path, monkeypatch, [late]))
    assert effective(tmp_path) == [
        ("open", f"{DAY}T10:30:00+08:00", "strategy"),
        ("flatten", f"{DAY}T13:01:30+08:00", "strategy"),
        ("late", f"{DAY}T14:30:00+08:00", "config"),
    ]
    decided = {r["timestamp"] for r in instance.tables["decisions"].to_pylist()}
    assert decided == {local("10:30"), local("13:01:30"), local("14:30")}

    replaced = {"id": "flatten", "kind": "once", "at": f"{DAY}T14:30:00+08:00", "replace": True}
    instance = run(tmp_path, configured(tmp_path, monkeypatch, [replaced]), output="replaced")
    assert effective(tmp_path, "replaced") == [
        ("open", f"{DAY}T10:30:00+08:00", "strategy"),
        ("flatten", f"{DAY}T14:30:00+08:00", "config-replace"),
    ]
    assert fills_of(instance) == [
        (CONTRACTS[0], local("10:31"), 1001.0),
        (CONTRACTS[0], local("14:31"), 1004.0),
    ]


def test_strategy_without_configured_timers_records_no_timer_set(tmp_path, monkeypatch):
    run(tmp_path, build(tmp_path, monkeypatch, params={"scenario": "flatten"}))
    (strategy,) = read_results(tmp_path / "out").run["strategies"]
    assert "timers" not in strategy


@pytest.mark.parametrize(
    ("timers", "message"),
    [
        ([{"id": "open", "kind": "once", "at": f"{DAY}T14:30:00+08:00"}], "set replace: true"),
        (
            [{"id": "other", "kind": "once", "at": f"{DAY}T14:30:00+08:00", "replace": True}],
            "other replaces no strategy timer",
        ),
    ],
)
def test_configured_timer_id_conflicts_fail(tmp_path, monkeypatch, timers, message):
    with pytest.raises(BatchError, match=message):
        run(tmp_path, configured(tmp_path, monkeypatch, timers))


@pytest.mark.parametrize(
    ("timers", "message"),
    [
        (
            [{"id": "x", "kind": "once", "at": f"{DAY}T14:30:00+08:00"}] * 2,
            "duplicate configured timer id x",
        ),
        ([{"id": "x", "kind": "once", "at": f"{DAY}T14:30:00"}], "timezone-aware"),
        ([{"id": "x", "kind": "periodic", "every": "30 minutes"}], "ISO 8601 duration"),
        ([{"id": "x", "kind": "periodic", "every": "PT30M", "replace": "yes"}], "replace"),
    ],
)
def test_invalid_configured_timers_fail_at_load(tmp_path, monkeypatch, timers, message):
    with pytest.raises((ConfigError, ValueError), match=message):
        load_config(configured(tmp_path, monkeypatch, timers), start=DAY, end=DAY)


def test_configured_timers_complete_an_empty_strategy_set(tmp_path, monkeypatch):
    timers = [
        {"id": "open", "kind": "once", "at": f"{DAY}T10:30:00+08:00"},
        {"id": "every", "kind": "periodic", "every": "PT2H", "expires_at": f"{DAY}T11:00:00+08:00"},
    ]
    instance = run(tmp_path, configured(tmp_path, monkeypatch, timers, scenario="empty"))
    assert [source for *_, source in effective(tmp_path)] == ["config", "config"]
    decided = sorted({r["timestamp"] for r in instance.tables["decisions"].to_pylist()})
    assert decided == [local("10:30")]
    with pytest.raises(BatchError, match="at least one strategy or configured timer"):
        run(tmp_path, configured(tmp_path, monkeypatch, [], scenario="empty"), output="empty")


def test_configured_timers_need_decide_timer_before_admission(tmp_path, monkeypatch):
    late = {"id": "late", "kind": "once", "at": f"{DAY}T14:30:00+08:00"}
    path = configured(tmp_path, monkeypatch, [late], klass="UndecidedStub")
    with pytest.raises(BatchError, match="require decide_timer"):
        run(tmp_path, path)
    assert not (tmp_path / "out-work").exists() or not any((tmp_path / "out-work").iterdir())


def test_decision_schedules_a_later_timer_through_run_batch(tmp_path, monkeypatch):
    clocks = ("10:30", "10:31", "13:05", "15:00")
    path = build(tmp_path, monkeypatch, clocks=clocks, params={"scenario": "runtime"})
    instance = run(tmp_path, path)
    assert fills_of(instance) == [
        (CONTRACTS[0], local("10:31"), 1001.0),
        (CONTRACTS[0], local("13:05"), 1002.0),
    ]
    payloads = [json.loads(r["payload"]) for r in instance.tables["decisions"].to_pylist()]
    assert [p["subscription_id"] for p in payloads] == ["open", "flatten"]


def test_spot_timer_rows_preserve_period_end_and_visibility():
    from joseph_mini.batch_timers import _bar_inputs

    row = {
        "symbol": "000300.SH",
        "interval": 1,
        "bar_timestamp": local("13:01"),
        "timestamp": local("13:02"),
        "known_at": local("13:02"),
        "open": 1.0,
        "close": 2.0,
    }
    (bar,) = _bar_inputs([row], {1})
    assert bar.timestamp.isoformat() == local("13:01")
    assert bar.visible_at.isoformat() == local("13:02")


@pytest.mark.parametrize(
    "late,policy,expected",
    [
        (False, "fail", "fired"),
        (True, "skip", "skipped"),
        (True, "fail", "failed"),
        (False, "fail", "spot_target"),
    ],
)
def test_batch_spot_timer_pit_and_futures_fill(tmp_path, monkeypatch, late, policy, expected):
    from datetime import datetime, timedelta

    from joseph_dal import CoverageCell

    from joseph_mini.oms import InputRequirement, TimerSubscription

    monkeypatch.syspath_prepend(
        str(
            __import__("pathlib").Path(__file__).resolve().parents[1] / "examples" / "batch-fixture"
        )
    )
    import timer_stub

    original_init = timer_stub.TimerStub.__init__
    original_demands = timer_stub.TimerStub.demands

    def init(self, **kwargs):
        original_init(self, **kwargs)
        self.timer_subscriptions = (
            TimerSubscription(
                "spot",
                "once",
                at=datetime.fromisoformat(local("13:01")),
                requires=(InputRequirement("000300.SH", timedelta(minutes=1)),),
                on_missing_input=policy,
            ),
        )

    def demands(self, start, end):
        return original_demands(self, start, end) + [
            CoverageCell("spot-bar-minute", timer_stub.DAY, "000300.SH", 1)
        ]

    monkeypatch.setattr(timer_stub.TimerStub, "__init__", init)
    monkeypatch.setattr(timer_stub.TimerStub, "demands", demands)
    monkeypatch.setattr(
        timer_stub.TimerStub,
        "decide_timer",
        lambda self, invocation, view: {
            ("000300.SH" if expected == "spot_target" else CONTRACTS[0]): 1.0
        },
    )
    path = build(tmp_path, monkeypatch, clocks=("13:00", "13:01", "13:02"))
    config = yaml.safe_load(path.read_text())
    config["dal"]["sources"]["spot-bar-minute"] = ["fixture"]
    path.write_text(yaml.safe_dump(config))
    data_path = tmp_path / "rows.json"
    data = json.loads(data_path.read_text())
    data["spot-bar-minute"] = [
        {
            "day": DAY,
            "symbol": "000300.SH",
            "subject": "000300.SH",
            "instrument": "000300.SH",
            "timestamp": local("13:01"),
            "known_at": local("13:02" if late else "13:01"),
            "interval": 1,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
            "asset_type": "INDEX",
            "tradable": False,
        }
    ]
    data_path.write_text(json.dumps(data))
    if expected == "spot_target":
        with pytest.raises(BatchError, match="spot timer input cannot be an order target"):
            run(tmp_path, path)
        return
    if expected == "failed":
        with pytest.raises(BatchError, match="required input"):
            run(tmp_path, path)
        return
    instance = run(tmp_path, path)
    fills = instance.tables["fills"].to_pylist()
    if expected == "skipped":
        assert not fills
        assert timer_warning(instance)[0]["status"] == "skipped"
    else:
        assert len(fills) == 1
        assert fills[0]["symbol"] == CONTRACTS[0]
        assert fills[0]["filled_at"] == local("13:02")
