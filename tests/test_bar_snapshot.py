from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from joseph_mini.daily_securities import plan_security_day
from joseph_mini.futures_inputs import FuturesInputs


def replay_and_row():
    replay = FuturesInputs(("IF",), "UTC", "fixture")
    row = {
        "day": "2025-01-02",
        "timestamp": "2025-01-02T09:00:00+00:00",
        "symbol": "IF",
        "open": 1.0,
        "high": 1.0,
        "low": 1.0,
        "close": 1.0,
        "volume": 1.0,
    }
    return replay, row


def test_bar_snapshot_nested_values_are_isolated_both_ways():
    replay, row = replay_and_row()
    row["extra"] = {"items": ([{"x": 1}], {2, 3})}
    replay.load_bars([row])
    snapshot = replay._bar_snapshots[date(2025, 1, 2)][0][1]
    row["extra"]["items"][0][0]["x"] = 7
    assert snapshot["extra"]["items"][0][0]["x"] == 1
    snapshot["extra"]["items"][1].add(4)
    assert row["extra"]["items"][1] == {2, 3}
    replay.load_bars([row])
    assert replay._bar_snapshots[date(2025, 1, 2)][0][1]["extra"]["items"][0][0]["x"] == 7


def test_scalar_bar_snapshot_does_not_deepcopy(monkeypatch):
    from joseph_mini import futures_inputs

    replay, row = replay_and_row()
    row.update(
        {
            "none": None,
            "bool": True,
            "bytes": b"x",
            "date": date(2025, 1, 2),
            "datetime": datetime(2025, 1, 2, tzinfo=UTC),
        }
    )
    calls = []
    original = futures_inputs.deepcopy

    def counted(value, *args):
        calls.append(value)
        return original(value, *args)

    monkeypatch.setattr(futures_inputs, "deepcopy", counted)
    replay.load_bars([row])
    assert calls == []
    assert replay._bar_snapshots[date(2025, 1, 2)][0][1] == row


def security_row(symbol, *, close=10.0, tradable=True, **overrides):
    return {
        "day": "2025-01-02",
        "timestamp": "2025-01-02T16:00:00+00:00",
        "known_at": "2025-01-02T16:00:00+00:00",
        "symbol": symbol,
        "asset_type": "ETF",
        "close": close,
        "volume": 100.0,
        "tradable": tradable,
        "dividend": 0.0,
        "split": 1.0,
        "payment": None,
        "round_up": False,
        **overrides,
    }


def test_security_day_plan_carries_engine_inputs_and_isolates_rows():
    row = security_row("NYSE_ARCA.SPY", dividend=0.5, payment="2025-01-06", split=2.0)
    plan = plan_security_day(
        date(2025, 1, 2), [row], [("NYSE_ARCA.SPY", 0.75)], (), zone=ZoneInfo("UTC"), lot_size=10
    )
    row["dividend"] = 9.0
    assert plan.lot_size == 10
    assert plan.security_actions["NYSE_ARCA.SPY"]["dividend"] == 0.5
    assert plan.security_actions["NYSE_ARCA.SPY"]["split"] == 2.0
    assert plan.settlement_price == {"NYSE_ARCA.SPY": 10.0}
    assert plan.margin_rates == {"NYSE_ARCA.SPY": 0.0}
    assert plan.multiplier == {"NYSE_ARCA.SPY": 1.0}
    assert plan.settlement_timestamp == datetime(2025, 1, 2, 16)
    assert [(symbol, weight) for symbol, weight, _, _ in plan.opportunities] == [
        ("NYSE_ARCA.SPY", 0.75)
    ]
    assert plan.bars[0]["NYSE_ARCA.SPY"].share_split
    assert plan.suspended == ()


def test_security_day_suspension_skips_basket_but_retains_mark_and_actions():
    rows = [
        security_row("NYSE_ARCA.SPY", tradable=False, dividend=0.5, payment="2025-01-06"),
        security_row("NYSE_ARCA.QQQ", close=20),
    ]
    plan = plan_security_day(
        date(2025, 1, 2),
        rows,
        [("NYSE_ARCA.SPY", 0.5), ("NYSE_ARCA.QQQ", 0.5)],
        (),
        zone=ZoneInfo("UTC"),
        lot_size=1,
    )
    assert plan.suspended == ("NYSE_ARCA.SPY",)
    assert not plan.opportunities
    assert plan.bars[0]["NYSE_ARCA.SPY"].volume == 0
    assert plan.settlement_price["NYSE_ARCA.SPY"] == 10
    assert plan.security_actions["NYSE_ARCA.SPY"]["payment"] == "2025-01-06"


def test_security_day_rejects_missing_target_or_held_price_and_invalid_lot():
    from types import SimpleNamespace

    import pytest

    row = security_row("NYSE_ARCA.SPY")
    with pytest.raises(ValueError, match="NYSE_ARCA.QQQ"):
        plan_security_day(
            date(2025, 1, 2), [row], [("NYSE_ARCA.QQQ", 1)], (), zone=ZoneInfo("UTC"), lot_size=1
        )
    with pytest.raises(ValueError, match="NYSE_ARCA.QQQ"):
        plan_security_day(
            date(2025, 1, 2),
            [row],
            None,
            (SimpleNamespace(symbol="NYSE_ARCA.QQQ", quantity=1),),
            zone=ZoneInfo("UTC"),
            lot_size=1,
        )
    with pytest.raises(ValueError, match="lot"):
        plan_security_day(date(2025, 1, 2), [row], None, (), zone=ZoneInfo("UTC"), lot_size=0)


def test_security_day_inputs_size_whole_lots_from_supplied_funding():
    from joseph_mini.trading.sizing import SizingTarget, WholeLots

    plan = plan_security_day(
        date(2025, 1, 2),
        [security_row("NYSE_ARCA.SPY", close=12)],
        [("NYSE_ARCA.SPY", 1.0)],
        (),
        zone=ZoneInfo("UTC"),
        lot_size=10,
    )
    quantities = WholeLots().size(
        [SizingTarget(symbol, weight) for symbol, weight, _, _ in plan.opportunities],
        budget=1000,
        prices=plan.settlement_price,
        multipliers=plan.multiplier,
        lot_sizes=dict.fromkeys(plan.settlement_price, plan.lot_size),
        fee=lambda symbol, quantity: 0.0,
    )
    assert quantities == (80.0,)


def test_security_day_idle_and_auxiliary_have_no_trading_opportunities():
    rows = [security_row("NYSE_ARCA.SPY"), security_row("NYSE_ARCA.QQQ", split=2)]
    rows[1].pop("round_up")
    plan = plan_security_day(
        date(2025, 1, 2),
        rows,
        None,
        (),
        zone=ZoneInfo("UTC"),
        lot_size=1,
        auxiliary={"NYSE_ARCA.QQQ"},
    )
    assert plan.opportunities == []
    assert set(plan.settlement_price) == {"NYSE_ARCA.SPY"}
    assert not plan.security_actions


def test_security_day_rejects_invalid_observations_and_unavailable_marks():
    import pytest

    for overrides in (
        {"close": 0},
        {"close": None, "tradable": False},
        {"known_at": "2025-01-02T17:00:00+00:00"},
        {"day": "2025-01-03"},
        {"split": 2, "round_up": None},
        {"dividend": 1, "payment": None},
    ):
        with pytest.raises(ValueError):
            plan_security_day(
                date(2025, 1, 2),
                [security_row("NYSE_ARCA.SPY", **overrides)],
                [("NYSE_ARCA.SPY", 1)],
                (),
                zone=ZoneInfo("UTC"),
                lot_size=1,
            )


def test_security_day_suspended_holding_skips_exit_and_invalid_targets_fail():
    from types import SimpleNamespace

    import pytest

    row = security_row("NYSE_ARCA.SPY", tradable=False)
    held = (SimpleNamespace(symbol="NYSE_ARCA.SPY", quantity=10),)
    plan = plan_security_day(date(2025, 1, 2), [row], [], held, zone=ZoneInfo("UTC"), lot_size=1)
    assert plan.suspended == ("NYSE_ARCA.SPY",)
    assert not plan.opportunities
    for weights in (
        [("NYSE_ARCA.SPY", 0.6), ("NYSE_ARCA.SPY", 0.4)],
        [("NYSE_ARCA.SPY", -0.1)],
        [("NYSE_ARCA.SPY", 1.1)],
    ):
        with pytest.raises(ValueError, match="funded target"):
            plan_security_day(
                date(2025, 1, 2), [row], weights, (), zone=ZoneInfo("UTC"), lot_size=1
            )


def test_security_day_preserves_skipped_decision_targets_for_result_collection():
    from types import SimpleNamespace

    rows = [security_row("NYSE_ARCA.SPY", tradable=False), security_row("NYSE_ARCA.QQQ")]
    held = (SimpleNamespace(symbol="NYSE_ARCA.SPY", quantity=10),)
    plan = plan_security_day(
        date(2025, 1, 2), rows, [("NYSE_ARCA.QQQ", 0.5)], held, zone=ZoneInfo("UTC"), lot_size=1
    )
    assert plan.suspended == ("NYSE_ARCA.SPY",)
    assert not plan.opportunities
    assert plan.recorded_targets == (("NYSE_ARCA.QQQ", 0.5), ("NYSE_ARCA.SPY", 0.0))


def test_incremental_replacement_and_window_expire_unmaterialized_rows():
    replay, row = replay_and_row()
    replay._incremental_bars = True
    first, second = date(2025, 1, 2), date(2025, 1, 3)
    stamp = datetime(2025, 1, 2, 21, tzinfo=UTC)
    first_row = dict(row, symbol="CFFEX.IF", timestamp=stamp.isoformat())
    second_row = dict(first_row, day=second.isoformat(), symbol="CFFEX.IF2")
    local_stamp = replay._local(stamp)
    first_key = (first, local_stamp, "CFFEX.IF")
    replay.load_bars([first_row], {(first, stamp, "CFFEX.IF"): stamp})
    replay.load_bars([second_row], {(second, stamp, "CFFEX.IF2"): stamp})
    replacement = dict(second_row, symbol="CFFEX.IF3", close=2.0, high=2.0)
    third_key = (second, local_stamp, "CFFEX.IF3")
    indexed = replay.load_bars([replacement], {(second, stamp, "CFFEX.IF3"): stamp})
    assert set(replay._bar_rows) == {first_key, third_key}
    assert set(replay._bar_arrivals) == {first_key, third_key}
    assert not replay.bars
    replay.retain_bar_window(second, 0, (first, second), indexed)
    assert set(replay._bar_rows) == {third_key}
    assert set(replay._bar_arrivals) == {third_key}
    assert set(replay.bars) == {third_key}
    assert replay.bars[third_key].close == 2.0


def test_nonincremental_load_removes_absent_rows_and_arrivals():
    replay, row = replay_and_row()
    day = date(2025, 1, 2)
    stamp = datetime(2025, 1, 2, 9, tzinfo=UTC)
    key = (day, stamp, "IF")
    replay.load_bars([row], {key: stamp})
    replay.load_bars([])
    assert not replay._bar_rows
    assert not replay._bar_arrivals
    assert not replay._bar_inputs
