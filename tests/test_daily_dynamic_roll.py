"""Dynamic roll selection history and physical execution points on V2 fixtures."""

from datetime import date, datetime
from types import SimpleNamespace

import pytest
from joseph_dal import CoverageCell
from joseph_dal.preflight import GapError
from test_batch_weights import shanghai

from joseph_mini.batch import BatchError
from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.weight_types import WeightDecision

CALENDAR = (
    date(2024, 12, 30),
    date(2024, 12, 31),
    date(2025, 1, 2),
    date(2025, 1, 3),
    date(2025, 1, 6),
    date(2025, 1, 7),
)
CLOCK = "daily-signal"


def _bar_day(value):
    return date.fromisoformat(str(value))


def _bar_row(day, symbol, *, close=None, known_clock="14:55"):
    d = date.fromisoformat(day) if isinstance(day, str) else day
    price = close if close is not None else (2990.0 if symbol.endswith("2503") else 3000.0)
    return {
        "day": d.isoformat(),
        "symbol": symbol,
        "subject": symbol,
        "timestamp": shanghai(d.isoformat(), known_clock),
        "known_at": shanghai(d.isoformat(), known_clock),
        "close": price,
        "open": price,
        "high": price,
        "low": price,
        "volume": 100.0,
        "start": shanghai(d.isoformat(), "09:30"),
    }


def _open_row(day, symbol, *, capacity=1):
    d = date.fromisoformat(day) if isinstance(day, str) else day
    return {
        "day": d.isoformat(),
        "subject": symbol,
        "symbol": symbol,
        "timestamp": shanghai(d.isoformat(), "09:30"),
        "session_open": shanghai(d.isoformat(), "09:30"),
        "known_at": shanghai(d.isoformat(), "09:30"),
        "tradable": True,
        "capacity": capacity,
        "price": 3000.0,
    }


def _snap(day, contract, reason=None):
    return SimpleNamespace(
        selector="CFFEX.IF%1",
        contract=contract,
        cutoff=datetime.fromisoformat(shanghai(day.isoformat(), "15:00")),
        reason=reason,
    )


def _run_history(monkeypatch, tmp_path, *, day, lookback, snapshots, missing=()):
    from joseph_mini import batch_admission
    from joseph_mini.daily_futures import selection_history

    bars = [
        _bar_row(d, symbol)
        for d in (_bar_day(d) for d in ("2024-12-31", "2025-01-02", "2025-01-03", "2025-01-06"))
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
    ]

    class State:
        @staticmethod
        def admit_cached(capability, cells, **kwargs):
            for cell in cells:
                if (cell.day.isoformat(), cell.symbol) in missing:
                    try:
                        raise GapError(cells)
                    except GapError as gap:
                        raise BatchError("missing daily bar") from gap
            return "fixture", tuple(sorted(cells, key=lambda c: str(c.symbol)))

    def merged(capability, admitted, cells):
        wanted = set(cells)
        matched = [
            r for r in bars if CoverageCell(capability, _bar_day(r["day"]), r["symbol"]) in wanted
        ]
        matched.sort(key=lambda r: r["timestamp"])
        for row in matched:
            yield datetime.fromisoformat(row["timestamp"]), dict(row)

    monkeypatch.setattr(batch_admission, "_merged_events", merged)
    monkeypatch.setattr(batch_admission, "_read_provenance", lambda *args, **kwargs: {})
    config = SimpleNamespace(dal=SimpleNamespace(revisions={}))
    return selection_history(
        day,
        CALENDAR[: CALENDAR.index(day) + 1],
        lookback,
        SimpleNamespace(strategy_cells={CLOCK: set()}),
        None,
        snapshots,
        {},
        config,
        {},
        State(),
        tmp_path,
        None,
        {},
        tmp_path,
        [],
        clock=CLOCK,
    )


def test_selection_history_uses_each_days_selection_and_same_contract_prices(monkeypatch, tmp_path):
    d1, d2, d3 = date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6)
    snapshots = {
        d1: (_snap(d1, "CFFEX.IF2502"),),
        d2: (_snap(d2, "CFFEX.IF2502"),),
        d3: (_snap(d3, "CFFEX.IF2503"),),
    }
    records = _run_history(monkeypatch, tmp_path, day=d3, lookback=3, snapshots=snapshots)
    assert [item["day"] for item in records] == [d1, d2, d3]
    assert all(item["contract"] == "CFFEX.IF2502" for item in records[:2])
    segment = records[-1]
    assert segment["contract"] == "CFFEX.IF2503"
    assert segment["previous_day"] == d2
    assert segment["previous_close"] == segment["close"] == 2990.0
    assert segment["previous_close_known_at"] <= segment["cutoff"]
    assert segment["close_known_at"] <= segment["cutoff"]
    decision_at = datetime.fromisoformat(shanghai(d3.isoformat(), "15:05"))
    assert all(item["cutoff"] <= decision_at for item in records)


def test_selection_history_reports_missing_previous_contract_close(monkeypatch, tmp_path):
    d2, d3 = date(2025, 1, 3), date(2025, 1, 6)
    snapshots = {d2: (_snap(d2, "CFFEX.IF2503"),), d3: (_snap(d3, "CFFEX.IF2503"),)}
    records = _run_history(
        monkeypatch,
        tmp_path,
        day=d3,
        lookback=1,
        snapshots=snapshots,
        missing={(d2.isoformat(), "CFFEX.IF2503")},
    )
    segment = records[-1]
    assert segment["contract"] == "CFFEX.IF2503"
    assert segment["reason"] == "missing daily close"
    assert segment["previous_close"] is None


def test_selection_history_preserves_null_and_is_read_only(monkeypatch, tmp_path):
    d1, d3 = date(2025, 1, 2), date(2025, 1, 6)
    snapshots = {
        d1: (_snap(d1, None, reason="no eligible contracts"),),
        date(2025, 1, 3): (_snap(date(2025, 1, 3), "CFFEX.IF2502"),),
        d3: (_snap(d3, "CFFEX.IF2503"),),
    }
    records = _run_history(monkeypatch, tmp_path, day=d3, lookback=3, snapshots=snapshots)
    first = records[0]
    assert first["contract"] is None and first["reason"]
    assert first["previous_close"] is None and first["close"] is None
    with pytest.raises(TypeError):
        first["contract"] = "CFFEX.IF2502"


def test_later_selector_observation_cannot_change_earlier_history(monkeypatch, tmp_path):
    day = date(2025, 1, 7)
    base_snapshots = {
        d: (_snap(d, "CFFEX.IF2502" if d < date(2025, 1, 6) else "CFFEX.IF2503"),)
        for d in (date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), day)
    }
    flipped = dict(base_snapshots)
    flipped[day] = (_snap(day, "CFFEX.IF2502"),)
    first = _run_history(monkeypatch, tmp_path / "a", day=day, lookback=4, snapshots=base_snapshots)
    second = _run_history(monkeypatch, tmp_path / "b", day=day, lookback=4, snapshots=flipped)
    assert [item for item in first if item["day"] <= date(2025, 1, 6)] == [
        item for item in second if item["day"] <= date(2025, 1, 6)
    ]
    assert first[-1]["contract"] != second[-1]["contract"]
    assert first[0]["cutoff"] < datetime.fromisoformat(
        shanghai(date(2025, 1, 2).isoformat(), "15:05")
    )


def test_selection_history_rejects_multiple_daily_clock_contracts():
    from joseph_mini.daily_futures import validate_history_clock

    previous, day = date(2025, 1, 2), date(2025, 1, 3)
    cells = {
        CoverageCell("daily-signal", day, "CFFEX.IF2502"),
        CoverageCell("daily-signal", day, "CFFEX.IF2503"),
    }
    with pytest.raises(BatchError, match="one physical daily clock"):
        validate_history_clock(cells, (previous, day))


def test_selection_history_hides_close_after_decision_cutoff(monkeypatch, tmp_path):
    from joseph_mini import batch_admission
    from joseph_mini.daily_futures import selection_history

    d2, d3 = date(2025, 1, 3), date(2025, 1, 6)
    late_bar = _bar_row(d3, "CFFEX.IF2503", known_clock="16:00")
    bars = [_bar_row(d2, "CFFEX.IF2503"), late_bar]

    class State:
        @staticmethod
        def admit_cached(capability, cells, **kwargs):
            return "fixture", tuple(cells)

    def merged(capability, admitted, cells):
        wanted = set(cells)
        for row in bars:
            if CoverageCell(capability, _bar_day(row["day"]), row["symbol"]) in wanted:
                yield datetime.fromisoformat(row["timestamp"]), dict(row)

    monkeypatch.setattr(batch_admission, "_merged_events", merged)
    monkeypatch.setattr(batch_admission, "_read_provenance", lambda *args, **kwargs: {})
    records = selection_history(
        d3,
        CALENDAR[: CALENDAR.index(d3) + 1],
        1,
        SimpleNamespace(strategy_cells={CLOCK: set()}),
        None,
        {d3: (_snap(d3, "CFFEX.IF2503"),)},
        {},
        SimpleNamespace(dal=SimpleNamespace(revisions={})),
        {},
        State(),
        tmp_path,
        None,
        {},
        tmp_path,
        [],
        clock=CLOCK,
    )
    segment = records[-1]
    assert segment["reason"] == "daily close unavailable at cutoff"
    assert segment["close"] is None and segment["close_known_at"] is None


def _run_open_points(monkeypatch, tmp_path, *, missing_old=False, late=False, capacity=1.0):
    from joseph_mini import batch_admission
    from joseph_mini.daily_futures import OPEN_CAPABILITY, dynamic_execution_points

    day = date(2025, 1, 7)
    daily = _bar_row(day, "CFFEX.IF2502")
    daily3 = _bar_row(day, "CFFEX.IF2503")
    opens = {
        "CFFEX.IF2502": _open_row(day, "CFFEX.IF2502", capacity=capacity),
        "CFFEX.IF2503": _open_row(day, "CFFEX.IF2503", capacity=capacity),
    }
    if late:
        late_known = shanghai(day.isoformat(), "09:31")
        opens["CFFEX.IF2502"]["known_at"] = late_known

    class State:
        @staticmethod
        def admit_cached(capability, cells, **kwargs):
            (cell,) = cells
            if capability == OPEN_CAPABILITY and missing_old and cell.symbol.endswith("2502"):
                raise BatchError("missing futures_open observation")
            return "fixture", (capability, cell.symbol)

    def merged(capability, admitted, cells):
        _cap, symbol = admitted
        source = daily if symbol.endswith("2502") else daily3
        row = source if capability == CLOCK else opens[symbol]
        stamp = datetime.fromisoformat(row["timestamp"])
        yield stamp, dict(row)

    monkeypatch.setattr(batch_admission, "_merged_events", merged)
    monkeypatch.setattr(batch_admission, "_read_provenance", lambda *args, **kwargs: {})
    return dynamic_execution_points(
        day,
        {"CFFEX.IF2502", "CFFEX.IF2503"},
        SimpleNamespace(dal=SimpleNamespace(revisions={})),
        {},
        State(),
        tmp_path,
        None,
        {},
        tmp_path,
        [],
        daily_close=False,
        clock=CLOCK,
    )


def test_dynamic_roll_requires_old_contract_open(monkeypatch, tmp_path):
    with pytest.raises(BatchError, match="futures_open") as caught:
        _run_open_points(monkeypatch, tmp_path, missing_old=True)
    assert "CFFEX.IF2502" in str(caught.value)


def test_dynamic_roll_rejects_late_opening_information(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="opening observation"):
        _run_open_points(monkeypatch, tmp_path, late=True)


def test_open_capacity_bounds_open_point_volume(monkeypatch, tmp_path):
    points = _run_open_points(monkeypatch, tmp_path, capacity=0.5)
    open_points = [row for _, row in points if row.get("open") == 3000.0 and row["volume"] == 0.5]
    assert len(open_points) == 2


@pytest.mark.parametrize(
    ("fixed", "expected"),
    [
        ("CFFEX.IF2502", {"CFFEX.IF2502": 5}),
        ("CFFEX.IF2503", {"CFFEX.IF2502": 3, "CFFEX.IF2503": 2}),
    ],
)
def test_daily_mixed_fixed_and_dynamic_legs_net_by_contract(tmp_path, fixed, expected):
    from cost_stub import Costs
    from gateway_stub import gateway_engine
    from joseph_alpha._composite_strategy import CompositeWeightStrategy
    from test_fixed_composite import (
        CUTOFF,
        DAY,
        PREV,
        _canonical_rows,
        _catalogs,
        _SelectorPlugin,
        _signals,
    )

    from joseph_mini.portfolio import EpisodeSizing

    catalogs = _catalogs(tmp_path)
    replay = FuturesDayPlanner(
        FuturesInputs(("CFFEX.IF",), "Asia/Shanghai", "s1", instance="s1"),
        EpisodeSizing(9000000),
        CompositeWeightStrategy(),
    )
    replay.allocation.share(1)
    bars = replay.inputs.load(_canonical_rows(), [DAY])
    replay.inputs.retain_bar_window(DAY, 0, [DAY], bars)
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%1", _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502"}), {}, {}
    )
    replay.inputs.prepare_snapshot(DAY, PREV, CUTOFF, fixed, None, {"fixed_catalogs": catalogs}, {})
    plan = replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF%1", 0.3), (fixed, 0.2)))],
        (),
    )
    engine = gateway_engine(
        initial_capital=9_000_000,
        multiplier=300,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001, multiplier=300),
    )
    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=plan.opportunities,
        settlement_price=plan.settlement_price,
        settlement_timestamp=plan.settlement_timestamp,
        margin_rates=plan.margin_rates,
    )
    opened = [row for row in result.fills if row.offset == "OPEN"]
    assert {row.symbol: row.fill_quantity for row in opened} == expected


def test_selector_mapping_rejects_double_suffix_product():
    from joseph_mini.daily_futures import validate_selector_mappings

    selector = "CFFEX.IF%1%1"
    product = "CFFEX.IF%1"
    evidence = {
        selector: {"selector": selector, "product": product, "physical_symbol": "CFFEX.IF2502"}
    }
    with pytest.raises(ValueError, match="invalid or missing mapping"):
        validate_selector_mappings({selector: product}, evidence)


def test_fixed_leg_maps_only_to_itself_while_dynamic_leg_keeps_evidence():
    from joseph_mini.daily_futures import validate_selector_mappings

    fixed = "CFFEX.IF2502"
    dynamic = "CFFEX.IF%1"
    assert validate_selector_mappings({fixed: "CFFEX.IF"}, {}) == {fixed: fixed}
    with pytest.raises(ValueError, match=fixed):
        validate_selector_mappings(
            {fixed: "CFFEX.IF"},
            {
                fixed: {
                    "selector": fixed,
                    "product": "CFFEX.IF",
                    "physical_symbol": "CFFEX.IF2503",
                }
            },
        )
    with pytest.raises(ValueError, match=dynamic):
        validate_selector_mappings({dynamic: "CFFEX.IF"}, {})
