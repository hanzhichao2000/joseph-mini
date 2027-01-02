"""Drop rows from a synthetic provider only after successful coverage admission."""

import pytest
import test_daily_securities as daily
from test_daily_securities import BASKET, DAYS, EQUAL

run_basket = daily.basket


def drop_events(monkeypatch, missing):
    import batch_fixture

    original = batch_fixture.FixtureProvider.iter_events

    def events(revision, capability):
        for cell, stamp, row in original(revision, capability):
            if capability == "spot-bar" and (str(cell.day), cell.symbol) in missing:
                continue
            yield cell, stamp, row

    monkeypatch.setattr(batch_fixture.FixtureProvider, "iter_events", staticmethod(events))


@pytest.mark.parametrize("count", [0, 1, 10, 11])
def test_daily_run_budget(run_basket, monkeypatch, capsys, count):
    symbols = tuple(f"NYSE_ARCA.X{i}" for i in range(12))
    monkeypatch.setattr(daily, "BASKET", BASKET + symbols)
    drop_events(monkeypatch, {(DAYS[0], symbol) for symbol in symbols[:count]})
    rc, result, captured = run_basket(EQUAL, {}, fill_timing="same_close")
    err = capsys.readouterr().err
    assert err.count("WARNING: Runtime data gap ") == min(count, 10), err
    if count:
        assert f"Runtime data gap summary: {count} unique" in err
        assert "provider=fixture" in err and "capability=spot-bar" in err
        assert DAYS[0] in err and symbols[0] in err
    else:
        assert "Runtime data gap" not in err
    if count == 11:
        assert rc != 0 and not captured and result is None
        assert "limit of 10 exceeded" in err and symbols[10] in err
    else:
        assert rc == 0 and len(captured) == len(DAYS), err
        fills = result.instances["strategy-1"].tables["fills"].to_pylist()
        assert str(fills[0]["trading_date"]) == DAYS[int(bool(count))]


def test_missing_pending_settlement_mark_stops_before_execution(run_basket, monkeypatch, capsys):
    drop_events(monkeypatch, {(DAYS[1], BASKET[1])})
    rc, result, captured = run_basket(EQUAL, {})
    err = capsys.readouterr().err
    assert rc != 0 and result is None and len(captured) == 1, err
    assert "pending order" in err and "settlement" in err and BASKET[1] in err
    assert "Runtime data gap summary: 1 unique" in err


def test_missing_held_mark_stops_before_settlement(run_basket, monkeypatch, capsys):
    drop_events(monkeypatch, {(DAYS[1], BASKET[1])})
    rc, result, captured = run_basket(EQUAL, {}, fill_timing="same_close")
    err = capsys.readouterr().err
    assert rc != 0 and result is None and len(captured) == 1, err
    assert "held position" in err and BASKET[1] in err
    assert "Runtime data gap summary: 1 unique" in err


def test_missing_whole_session_cannot_supply_a_clock(run_basket, monkeypatch, capsys):
    drop_events(monkeypatch, {(DAYS[0], symbol) for symbol in BASKET})
    rc, result, _ = run_basket(EQUAL, {})
    err = capsys.readouterr().err
    assert rc != 0 and result is None
    assert "session clock" in err and "Runtime data gap summary: 2 unique" in err


@pytest.mark.parametrize("missing_day", [1, 2])
def test_missing_open_keeps_real_close_and_never_fills_at_close(run_basket, capsys, missing_day):
    symbol = BASKET[1]
    raw = {
        (day, s): {"open": 9.5, "high": 10, "low": 9}
        for day in DAYS
        for s in BASKET
        if (day, s) != (DAYS[missing_day], symbol)
    }
    rc, result, captured = run_basket(
        EQUAL, {}, raw_events=raw, fill_timing="next_open", review_days=[DAYS[0]]
    )
    err = capsys.readouterr().err
    assert rc == 0, err
    assert "Runtime data gap summary: 1 unique" in err and "09:30" in err
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    purchase = next(row for row in fills if row["symbol"] == symbol)
    assert purchase["fill_price"] == 9.5
    assert str(purchase["trading_date"]) == DAYS[2 if missing_day == 1 else 1]
    assert captured[missing_day][1].market_value == (49970 if missing_day == 1 else 99940)


def test_same_gap_counts_once_across_instances_and_resets_per_run(run_basket, monkeypatch, capsys):
    drop_events(monkeypatch, {(DAYS[0], BASKET[1])})
    for _ in range(2):
        rc, result, _ = run_basket(EQUAL, {}, second_instance=True)
        err = capsys.readouterr().err
        assert rc == 0, err
        assert err.count("WARNING: Runtime data gap ") == 1
        assert err.count("Runtime data gap summary: 1 unique") == 1
        assert len(result.instances) == 2
        for instance in result.instances.values():
            gaps = [w for w in instance.summary["warnings"] if w["code"] == "runtime_data_gap"]
            assert len(gaps) == 1 and gaps[0]["symbol"] == BASKET[1]


def test_halt_is_not_a_runtime_gap(run_basket, capsys):
    rc, _, _ = run_basket(EQUAL, {}, events={(DAYS[1], BASKET[1]): {"tradable": False}})
    assert rc == 0 and "Runtime data gap" not in capsys.readouterr().err


@pytest.mark.parametrize("count", [10, 11])
def test_opening_boundary_before_engine_mutation(run_basket, monkeypatch, capsys, count):
    symbols = tuple(f"NYSE_ARCA.X{i}" for i in range(count))
    monkeypatch.setattr(daily, "BASKET", BASKET + symbols)
    raw = {
        (day, s): {"open": 9.5, "high": 10, "low": 9}
        for day in DAYS
        for s in daily.BASKET
        if day != DAYS[1] or s not in symbols
    }
    rc, result, captured = run_basket(
        EQUAL, {}, raw_events=raw, fill_timing="next_open", review_days=[DAYS[0]]
    )
    err = capsys.readouterr().err
    assert err.count("WARNING: Runtime data gap ") == 10
    assert f"Runtime data gap summary: {count} unique" in err and "First gap:" in err
    if count == 11:
        assert rc != 0 and result is None and len(captured) == 1, err
        assert "limit of 10 exceeded" in err
    else:
        assert rc == 0 and len(captured) == len(DAYS), err


def test_invalid_partial_ohlc_does_not_spend_the_budget(run_basket, capsys):
    rc, result, _ = run_basket(
        EQUAL, {}, raw_events={(DAYS[0], BASKET[0]): {"open": 10}}, fill_timing="next_open"
    )
    assert rc != 0 and result is None
    assert "Runtime data gap" not in capsys.readouterr().err


def test_missing_action_bar_fails_closed(run_basket, monkeypatch, capsys):
    key = (DAYS[0], BASKET[1])
    drop_events(monkeypatch, {key})
    rc, _, captured = run_basket(EQUAL, {}, events={key: {"dividend": 1, "payment": DAYS[1]}})
    assert rc != 0 and not captured
    assert "corporate action" in capsys.readouterr().err
