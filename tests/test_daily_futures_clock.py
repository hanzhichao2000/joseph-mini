"""Native daily decision clocks use admitted physical-contract cells."""

import ast
import re
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import joseph_dal
import pytest
from joseph_api import Bar
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_weights import CAPABILITIES, env_builder, rows, shanghai
from weight_stub import WeightStub


def test_contract_day_execution_adapter_preserves_session_bar():
    from joseph_mini.daily_futures import contract_day_bar

    row = {
        "symbol": "SHFE.ag2502",
        "day": "2025-01-03",
        "open": 10.0,
        "high": 13.0,
        "low": 9.0,
        "close": 12.0,
        "volume": 100.0,
        "open_interest": 250.0,
        "known_at": "2025-01-03T07:00:00+00:00",
    }
    bar = contract_day_bar(row)
    assert bar.symbol == "SHFE.ag2502"
    assert bar.exchange.value == "SHFE"
    assert (bar.open, bar.high, bar.low, bar.close, bar.volume, bar.open_interest) == (
        10.0,
        13.0,
        9.0,
        12.0,
        100.0,
        250.0,
    )
    assert bar.freq == "1d"
    assert bar.start.isoformat() == "2025-01-03T01:00:00+00:00"
    assert bar.end.isoformat() == "2025-01-03T07:00:00+00:00"


def test_contract_day_execution_adapter_rejects_missing_close():
    from joseph_mini.batch import BatchError
    from joseph_mini.daily_futures import contract_day_bar

    with pytest.raises(BatchError, match=r"SHFE\.ag2502.*2025-01-03"):
        contract_day_bar(
            {
                "symbol": "SHFE.ag2502",
                "day": "2025-01-03",
                "open": 10,
                "high": 13,
                "low": 9,
                "volume": 100,
                "open_interest": 250,
                "known_at": "2025-01-03T07:00:00+00:00",
            }
        )


def test_contract_day_projection_rejects_product_cell():
    from types import SimpleNamespace

    from joseph_mini.batch import BatchError
    from joseph_mini.daily_futures import contract_day_execution_events
    from joseph_mini.weights import CONTRACT_DAY

    cell = CoverageCell(CONTRACT_DAY, date(2025, 1, 3), "SHFE.ag")
    with pytest.raises(BatchError, match=r"SHFE\.ag"):
        list(contract_day_execution_events(SimpleNamespace(revisions=[]), {cell}))


def test_contract_day_projection_scopes_physical_cells(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini.daily_futures import contract_day_execution_events
    from joseph_mini.weights import CONTRACT_DAY

    day = date(2025, 1, 3)
    wanted = CoverageCell(CONTRACT_DAY, day, "SHFE.ag2502")
    other = CoverageCell(CONTRACT_DAY, day, "SHFE.ag2503")
    row = {
        "day": day.isoformat(),
        "symbol": wanted.symbol,
        "open": 10,
        "high": 13,
        "low": 9,
        "close": 12,
        "volume": 100,
        "open_interest": 250,
        "known_at": "2025-01-03T01:00:00+00:00",
    }
    opened = []

    class Stream:
        consumed = False

        def peek(self):
            return None if self.consumed else datetime.fromisoformat(row["known_at"])

        def next(self):
            self.consumed = True
            return row

        def close(self):
            pass

    def open_scoped(revisions, capability):
        opened.append((revisions[0].scope, capability))
        return Stream()

    monkeypatch.setattr("joseph_mini.daily_futures.open_stream", open_scoped)
    scoped = SimpleNamespace(
        scope={wanted, other},
        revision=SimpleNamespace(record=SimpleNamespace(revision_id="1")),
        provider=None,
    )
    ((stamp, result),) = contract_day_execution_events(
        SimpleNamespace(revisions=[scoped]), {wanted}
    )
    assert opened == [(frozenset({wanted}), CONTRACT_DAY)]
    assert stamp.isoformat() == "2025-01-03T07:00:00+00:00"
    assert result == {
        "day": "2025-01-03",
        "subject": wanted.symbol,
        "symbol": wanted.symbol,
        "timestamp": stamp.isoformat(),
        "known_at": row["known_at"],
        "start": "2025-01-03T01:00:00+00:00",
        "open": 10,
        "high": 13,
        "low": 9,
        "close": 12,
        "volume": 100,
        "open_interest": 250,
        "extra": {},
    }


def test_fixed_next_close_requires_declared_native_execution_row(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini.batch import BatchError
    from joseph_mini.daily_futures import fixed_execution_points
    from joseph_mini.weights import CONTRACT_DAY

    day = date(2025, 1, 3)
    symbol = "SHFE.ag2502"
    stamp = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    cell = CoverageCell(CONTRACT_DAY, day, symbol)
    inputs = SimpleNamespace(
        cells={CONTRACT_DAY: set()}, admitted={CONTRACT_DAY: object()}, windows={}
    )
    with pytest.raises(BatchError, match=r"SHFE\.ag2502.*2025-01-03"):
        fixed_execution_points(inputs, day, symbol, daily_close=True)
    inputs.cells[CONTRACT_DAY].add(cell)
    monkeypatch.setattr(
        "joseph_mini.daily_futures.contract_day_execution_events",
        lambda *args: (
            (stamp, {"symbol": symbol, "timestamp": stamp.isoformat(), "close": 22.0, "extra": {}})
            for _ in range(1)
        ),
    )
    ((_, point),) = fixed_execution_points(inputs, day, symbol, daily_close=True)
    assert point["close"] == 22.0


def test_daily_next_close_accepts_many_selectors():
    from types import SimpleNamespace

    from joseph_mini.batch_config import DEFAULT_BAR_GATEWAY
    from joseph_mini.daily_futures import plan_execution_inputs
    from joseph_mini.weights import CONTRACT_DAY

    products = tuple(f"SHFE.p{i}" for i in range(49))
    instruments = tuple(f"{product}%1" for product in products)
    strategy = SimpleNamespace(
        primary_instrument=instruments[0],
        additional_instruments=instruments[1:],
        decide_composite=lambda: None,
        decision_timing="next_close",
    )
    config = SimpleNamespace(
        gateway=DEFAULT_BAR_GATEWAY,
        trading_gateway=SimpleNamespace(params={"participation": 1.0}),
        dal=SimpleNamespace(sources={CONTRACT_DAY: ["fixture"]}),
    )
    demands = {CONTRACT_DAY: set()}
    plan_execution_inputs(config, strategy, products, (date(2025, 1, 2),), True, demands)
    assert demands == {CONTRACT_DAY: set()}


@pytest.mark.parametrize("timing", ["next_close", "next_open"])
def test_daily_fixed_instruments_cover_every_session(timing):
    from types import SimpleNamespace

    from joseph_mini.batch import BatchError
    from joseph_mini.batch_config import DEFAULT_BAR_GATEWAY
    from joseph_mini.daily_futures import OPEN_CAPABILITY, plan_execution_inputs
    from joseph_mini.weights import CONTRACT_DAY

    capability = CONTRACT_DAY
    products = ("CFFEX.IF", "SHFE.ag")
    instruments = ("CFFEX.IF2502", "SHFE.ag2502")
    sessions = (date(2025, 1, 2), date(2025, 1, 3))
    strategy = SimpleNamespace(
        primary_instrument=instruments[0],
        additional_instruments=instruments[1:],
        decide_composite=lambda: None,
        decision_timing=timing,
    )
    config = SimpleNamespace(
        gateway=DEFAULT_BAR_GATEWAY,
        trading_gateway=SimpleNamespace(params={"participation": 1.0}),
        dal=SimpleNamespace(sources={CONTRACT_DAY: ["fixture"], OPEN_CAPABILITY: ["fixture"]}),
    )
    expected = {
        CoverageCell(capability, day, instrument) for day in sessions for instrument in instruments
    }
    demands = {capability: expected.copy()}
    plan_execution_inputs(config, strategy, products, sessions, False, demands)
    assert demands[capability] == expected
    if timing == "next_open":
        assert demands[OPEN_CAPABILITY] == {
            CoverageCell(OPEN_CAPABILITY, cell.day, cell.symbol) for cell in expected
        }
    else:
        missing = expected - {CoverageCell(capability, sessions[1], instruments[1])}
        with pytest.raises(BatchError) as exc:
            plan_execution_inputs(
                config, strategy, products, sessions, False, {capability: missing}
            )
        assert capability in str(exc.value)
        assert instruments[1] in str(exc.value)
        assert sessions[1].isoformat() in str(exc.value)


@pytest.mark.parametrize("timing", ["next_close", "next_open"])
@pytest.mark.parametrize("mixed", [False, True])
def test_daily_fixed_instruments_are_matched_by_symbol(timing, mixed):
    from types import SimpleNamespace

    from joseph_mini.batch import BatchError
    from joseph_mini.batch_config import DEFAULT_BAR_GATEWAY
    from joseph_mini.daily_futures import OPEN_CAPABILITY, plan_execution_inputs
    from joseph_mini.weights import CONTRACT_DAY

    capability = CONTRACT_DAY
    instruments = ("SHFE.ag2502", "SHFE.ag%1" if mixed else "SHFE.ag2503")
    sessions = (date(2025, 1, 2), date(2025, 1, 3))
    fixed = instruments[:1] if mixed else instruments
    strategy = SimpleNamespace(
        primary_instrument=instruments[0],
        additional_instruments=instruments[1:],
        decide_composite=lambda: None,
        decision_timing=timing,
    )
    config = SimpleNamespace(
        gateway=DEFAULT_BAR_GATEWAY,
        trading_gateway=SimpleNamespace(params={"participation": 1.0}),
        dal=SimpleNamespace(sources={capability: ["fixture"], OPEN_CAPABILITY: ["fixture"]}),
    )
    daily = {CoverageCell(capability, day, symbol) for day in sessions for symbol in fixed}
    demands = {capability: daily.copy()}
    plan_execution_inputs(config, strategy, ("SHFE.ag",), sessions, mixed, demands)
    assert demands[capability] == daily
    if timing == "next_open":
        assert demands[OPEN_CAPABILITY] == {
            CoverageCell(OPEN_CAPABILITY, day, symbol) for day in sessions for symbol in fixed
        }
    else:
        with pytest.raises(BatchError) as exc:
            plan_execution_inputs(
                config, strategy, ("SHFE.ag",), sessions, mixed, {capability: set()}
            )
        assert capability in str(exc.value)
        assert instruments[0] in str(exc.value)
        assert sessions[0].isoformat() in str(exc.value)


@pytest.mark.parametrize("timing", ["next_close", "next_open"])
def test_daily_fixed_instrument_requires_declared_product(timing):
    from types import SimpleNamespace

    from joseph_mini.batch import BatchError
    from joseph_mini.batch_config import DEFAULT_BAR_GATEWAY
    from joseph_mini.daily_futures import OPEN_CAPABILITY, plan_execution_inputs
    from joseph_mini.weights import CONTRACT_DAY

    strategy = SimpleNamespace(
        primary_instrument="SHFE.ag2502", additional_instruments=(), decision_timing=timing
    )
    config = SimpleNamespace(
        gateway=DEFAULT_BAR_GATEWAY,
        trading_gateway=SimpleNamespace(params={"participation": 1.0}),
        dal=SimpleNamespace(sources={CONTRACT_DAY: ["fixture"], OPEN_CAPABILITY: ["fixture"]}),
    )
    with pytest.raises(BatchError, match=r"SHFE\.ag2502.*SHFE\.ag"):
        plan_execution_inputs(config, strategy, ("CFFEX.IF",), (date(2025, 1, 2),), False, {})


class DailyStrategy(WeightStub):
    clock = "daily_ticks"
    decision_timing = "next_open"

    def demands(self, start, end):
        cells = [CoverageCell(self.clock, day, self.primary_instrument) for day in self.sessions]
        if self.decision_timing == "next_close":
            cells.extend(
                CoverageCell("future-bar", day, self.primary_instrument) for day in self.sessions
            )
        return cells

    def decide(self, as_of, view):
        records = view.rows(self.clock)
        assert records and records[-1]["known_at"] == as_of.isoformat()
        assert records[-1]["subject"] == self.primary_instrument
        day = date.fromisoformat(records[-1]["day"])
        weight = self.weights_by_day.get(day.isoformat(), self.weight)
        self.decisions.append(
            {
                "decision_id": f"{day.isoformat()}#0",
                "trading_date": day,
                "timestamp": as_of.astimezone(
                    __import__("zoneinfo").ZoneInfo(self.timezone)
                ).replace(tzinfo=None),
                "symbol": "IF",
                "weight": weight,
                "inputs": {},
            }
        )
        return [("IF", weight)]


def run_daily_batch(
    tmp_path,
    monkeypatch,
    *,
    alter=False,
    missing=False,
    bad=None,
    weight=0.3,
    exit=True,
    late=False,
    gateway="NaiveBarGateway",
    participation=1.0,
    capacity=1,
    timing="next_open",
    bar_changes=None,
    missing_close=False,
    settle_changes=None,
    decision_weights=None,
    clock_capability="daily_ticks",
    native_row=False,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import weight_stub

    original = batch_fixture.FixtureProvider.iter_events

    def events(revision, capability):
        for cell, stamp, row in original(revision, capability):
            if capability == clock_capability and not native_row:
                row = Bar(
                    symbol=cell.symbol,
                    exchange="CFFEX",
                    start=datetime.fromisoformat(row["start"]),
                    end=stamp,
                    open=3000,
                    high=row.get("high", 3010),
                    low=2990,
                    close=row.get("close", 3000),
                    volume=row.get("volume", 100),
                    extra={"known_at": stamp.isoformat(), **row.get("extra", {})},
                )
            if late and capability == "futures_open":
                stamp += timedelta(minutes=1)
            yield cell, stamp, row

    monkeypatch.setattr(batch_fixture.FixtureProvider, "iter_events", staticmethod(events))
    from joseph_dal import RETIRED_CAPABILITY_IDS

    additions = [
        CapabilityDeclaration(
            capability_id="futures_open",
            schema_version="1",
            source="fixture",
            history_mode="by_date",
        )
    ]
    if clock_capability not in RETIRED_CAPABILITY_IDS:
        additions.append(
            CapabilityDeclaration(
                capability_id=clock_capability,
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            )
        )
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (*batch_fixture.FixtureProvider.capabilities, *additions),
    )
    monkeypatch.setattr(DailyStrategy, "decision_timing", timing)
    monkeypatch.setattr(DailyStrategy, "clock", clock_capability)
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", DailyStrategy)
    data = rows()
    for row in data["future-bar"]:
        if settle_changes and row["day"] in settle_changes:
            row["settle"] = settle_changes[row["day"]]
    data[clock_capability] = [
        {
            "day": day,
            "subject": "CFFEX.IF2502",
            "timestamp": shanghai(day, "15:00"),
            "start": shanghai(day, "09:30"),
        }
        for day in ("2025-01-02", "2025-01-03", "2025-01-06")
    ]
    if native_row:
        for row in data[clock_capability]:
            row.update(
                symbol=row["subject"],
                product="CFFEX.IF",
                known_at=row["timestamp"],
                open=3000.0,
                high=3010.0,
                low=2990.0,
                close=3000.0,
                volume=100.0,
                open_interest=100.0,
                settle=3000.0,
                maturity_date="2025-02-21",
            )
    if alter:
        data[clock_capability][1].update(high=3200, close=3100, volume=99999)
    if bar_changes:
        data[clock_capability][1].update(bar_changes)
    data.pop("future-bar-minute")
    data["futures_open"] = [
        {
            "day": day,
            "subject": "CFFEX.IF2502",
            "symbol": "CFFEX.IF2502",
            "timestamp": shanghai(day, "09:30"),
            "session_open": shanghai(day, "09:30"),
            "known_at": shanghai(day, "09:30"),
            "tradable": True,
            "capacity": capacity,
            "price": 3000,
        }
        for day in ("2025-01-02", "2025-01-03", "2025-01-06")
    ]
    if bad:
        data["futures_open"][1].pop(bad)
    if missing:
        data["futures_open"] = [r for r in data["futures_open"] if r["day"] != "2025-01-03"]
    from copy import deepcopy

    previous = next(
        r for r in data["future-bar"] if r["day"] == "2025-01-03" and r["symbol"] == "CFFEX.IF2502"
    )
    extra = deepcopy(previous)
    extra.update(
        day="2025-01-06",
        timestamp=shanghai("2025-01-06", "15:00"),
        known_at=shanghai("2025-01-06", "09:00"),
    )
    extra["availability"] = {key: shanghai("2025-01-06", "09:00") for key in extra["availability"]}
    data["future-bar"].append(extra)
    if timing == "next_close":
        for bar in data[clock_capability]:
            source = next(
                row
                for row in data["future-bar"]
                if row["day"] == bar["day"] and row["symbol"] == bar["subject"]
            )
            physical = deepcopy(source)
            physical.pop("availability")
            physical["extra"] = bar.get("extra", {})
            physical.update(
                subject=bar["subject"],
                open=3000,
                high=bar.get("high", 3010),
                low=2990,
                close=bar.get("close", 3000),
                volume=bar.get("volume", 100),
            )
            if not (missing_close and bar["day"] == "2025-01-03"):
                data["future-bar"].append(physical)
    data["trading-calendar"].extend(
        [
            {
                "day": day,
                "subject": None,
                "timestamp": shanghai(day, "00:00"),
                "is_trading": day == "2025-01-06",
            }
            for day in ("2025-01-04", "2025-01-05", "2025-01-06")
        ]
    )
    sources = {
        cap: ["fixture"]
        for cap in (*CAPABILITIES, clock_capability, "futures_open")
        if cap != "future-bar-minute" and cap not in RETIRED_CAPABILITY_IDS
    }
    if timing == "next_close":
        data.pop("futures_open")
        sources.pop("futures_open")
    config = build(
        data,
        sources=sources,
        weight=weight,
        weights_by_day=decision_weights
        or {"2025-01-03": 0.0 if exit else weight, "2025-01-06": 0.0},
    )
    import yaml

    cfg = yaml.safe_load(config.read_text())
    cfg["accounts"][0]["fractional_diagnostic"] = False
    cfg["trading_gateway"] = {
        "klass": gateway,
        "params": {
            "participation": participation,
            "post_close_time": "15:00",
            "fill_timing": timing,
            **({"bar_class": "daily"} if timing == "next_close" else {}),
        },
    }
    config.write_text(yaml.safe_dump(cfg))
    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config
    from joseph_mini.batch_results import read_results

    run_batch(
        load_config(config, start="2025-01-02", end="2025-01-06"),
        base_dir=tmp_path / "work",
        output=tmp_path / "out",
        date_source="cli",
    )
    result = read_results(tmp_path / "out")
    decisions = result.instances["strategy-1"].tables["decisions"].to_pylist()
    assert [row["timestamp"] for row in decisions] == [
        "2025-01-02T15:00:00",
        "2025-01-03T15:00:00",
        "2025-01-06T15:00:00",
    ]
    return result.instances["strategy-1"].tables


def test_batch_consumes_admitted_native_daily_clock(tmp_path, monkeypatch):
    tables = run_daily_batch(tmp_path, monkeypatch)
    fills = tables["fills"].to_pylist()
    assert [
        (r["timestamp"], r["side"], r["fill_quantity"], r["fill_price"], r["fee"]) for r in fills
    ] == [
        ("2025-01-03T09:30:00", "BUY", 1.0, 3000.0, 90.0),
        ("2025-01-06T09:30:00", "SELL", 1.0, 3000.0, 90.0),
    ]
    ledger = tables["ledger"].to_pylist()
    assert [(r["entry_type"], r["amount"], r["balance_after"]) for r in ledger] == [
        ("INIT", 3000000.0, 3000000.0),
        ("COMMISSION", -90.0, 2999910.0),
        ("COMMISSION", -90.0, 2999820.0),
    ]


def test_daily_close_changes_do_not_change_open_fill(tmp_path, monkeypatch):
    with monkeypatch.context() as first:
        left = run_daily_batch(tmp_path / "left", first)["fills"].to_pylist()
    with monkeypatch.context() as second:
        right = run_daily_batch(tmp_path / "right", second, alter=True)["fills"].to_pylist()
    assert left[0] == right[0]


def test_backdated_opening_observation_is_rejected(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match="replay failed"):
        run_daily_batch(tmp_path, monkeypatch, late=True)


def test_missing_opening_observation_is_rejected(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match="futures_open"):
        run_daily_batch(tmp_path, monkeypatch, missing=True)


@pytest.mark.parametrize("field", ["known_at", "session_open", "tradable", "capacity", "price"])
def test_opening_observation_requires_its_fields(tmp_path, monkeypatch, field):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match="replay failed"):
        run_daily_batch(tmp_path, monkeypatch, bad=field)


def test_daily_open_rejects_unverified_gateway(tmp_path, monkeypatch):
    import joseph_trading_gw

    from joseph_mini.batch import BatchError
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    class UnverifiedGateway:
        gateway_id = "unverified"

        def __init__(self, feed, *, participation):
            self.feed = feed
            self.participation = participation

        @staticmethod
        def validate_params(params):
            return dict(params)

        def submit(self, command):
            pass

        def cancel(self, order_id):
            pass

        def poll(self):
            return iter(())

    gateways = joseph_trading_gw.discover_gateways()
    monkeypatch.setattr(
        joseph_trading_gw,
        "discover_gateways",
        lambda: {**gateways, "unverified": UnverifiedGateway},
    )
    assert isinstance(UnverifiedGateway(None, participation=0.5), joseph_trading_gw.GatewayPlugin)
    validate = joseph_trading_gw.validate_gateway_params
    monkeypatch.setattr(
        joseph_trading_gw,
        "validate_gateway_params",
        lambda name, params: (
            UnverifiedGateway.validate_params(params)
            if name == "unverified"
            else validate(name, params)
        ),
    )
    monkeypatch.setattr(
        MiniReferenceOrderOwner, "admitted_gateways", ("NaiveBarGateway", "unverified")
    )
    with pytest.raises(BatchError, match="daily next_open requires NaiveBarGateway"):
        run_daily_batch(tmp_path, monkeypatch, gateway="unverified", participation=0.5)


def test_daily_open_participation_caps_fills(tmp_path, monkeypatch):
    tables = run_daily_batch(tmp_path, monkeypatch, weight=0.6, capacity=2, participation=0.5)
    order = tables["orders"].to_pylist()[0]
    fills = tables["fills"].to_pylist()
    assert (order["quantity"], order["filled_quantity"], order["reason"]) == (2, 1, "participation")
    assert fills[0]["fill_quantity"] == 1


def test_open_capacity_never_fills_remainder_at_close(tmp_path, monkeypatch):
    from joseph_mini.trading.gateway_feed import GatewayFeed

    pushed = []
    original = GatewayFeed.push

    def observe(feed, bar):
        pushed.append(bar.timestamp)
        return original(feed, bar)

    monkeypatch.setattr(GatewayFeed, "push", observe)
    tables = run_daily_batch(tmp_path, monkeypatch, weight=0.6)
    fills = tables["fills"].to_pylist()
    order = tables["orders"].to_pylist()[0]
    assert (order["quantity"], order["filled_quantity"], order["status"], order["reason"]) == (
        2,
        1,
        "CANCELLED",
        "participation",
    )
    assert fills[0]["fill_quantity"] == 1.0
    assert all(row["timestamp"].endswith("09:30:00") for row in fills)
    assert pushed and all(stamp.hour == 9 and stamp.minute == 30 for stamp in pushed)


def test_final_position_without_closing_liquidity_is_retained_with_warning(tmp_path, monkeypatch):
    tables = run_daily_batch(tmp_path, monkeypatch, exit=False)
    assert tables["positions"].num_rows > 0

    from joseph_mini.batch_results import read_results

    summary = read_results(tmp_path / "out").instances["strategy-1"].summary
    assert summary["warnings"][0]["code"] == "window_end_open_positions"


def test_next_close_final_position_requires_visible_final_bar(tmp_path, monkeypatch):
    from dataclasses import replace

    from joseph_mini.batch import BatchError
    from joseph_mini.batch_replay import ReplayScheduler

    original = ReplayScheduler.run_day

    def reject_final_bar(self, day):
        if day.finalize:
            day = replace(day, liquidation_bar_visible=lambda symbol, timestamp: False)
        return original(self, day)

    monkeypatch.setattr(ReplayScheduler, "run_day", reject_final_bar)
    with pytest.raises(BatchError) as error:
        run_daily_batch(
            tmp_path,
            monkeypatch,
            timing="next_close",
            exit=False,
            decision_weights={"2025-01-03": 0.31, "2025-01-06": 0.31},
        )
    assert "invisible final bar" in str(error.value.__cause__)
    assert not (tmp_path / "out" / "manifest.json").exists()


@pytest.mark.parametrize(
    "symbol, exchange, start",
    [
        ("CFFEX.IF2502", "CFFEX", "2025-01-06T01:30:00+00:00"),
        ("SHFE.ag2502", "SHFE", "2025-01-03T13:00:00+00:00"),
    ],
)
def test_daily_bar_is_not_visible_before_its_end(symbol, exchange, start):
    from datetime import UTC, timedelta

    from joseph_mini.as_of import _visible_row
    from joseph_mini.daily_futures import _daily_bar_row

    day = date(2025, 1, 6)
    end = datetime(2025, 1, 6, 7, tzinfo=UTC)
    cell = CoverageCell("daily_ticks", day, symbol)
    bar = Bar(
        symbol=symbol,
        exchange=exchange,
        start=datetime.fromisoformat(start),
        end=end,
        open=100,
        high=110,
        low=90,
        close=105,
        volume=500,
    )
    row = _daily_bar_row(bar, end, cell)
    assert _visible_row(row, end - timedelta(microseconds=1), False) is None
    assert _visible_row(row, end, False)["volume"] == 500


@pytest.mark.parametrize(
    "bad", ["symbol", "venue", "frequency", "clock", "wrong_day", "wrong_start", "local_midnight"]
)
def test_daily_bar_rejects_invalid_admitted_payload(bad):
    from datetime import UTC

    from joseph_mini.daily_futures import _daily_bar_row

    cell = CoverageCell("daily_ticks", date(2025, 1, 2), "CFFEX.IF2502")
    start = datetime(2025, 1, 2, 1, tzinfo=UTC)
    end = datetime(2025, 1, 2, 7, tzinfo=UTC)
    if bad == "wrong_day":
        start += timedelta(days=18)
        end += timedelta(days=18)
    if bad == "wrong_start":
        start -= timedelta(days=1)
    if bad == "local_midnight":
        end = datetime(2025, 1, 2, 16, tzinfo=UTC)
    bar = Bar(
        symbol=cell.symbol,
        exchange="CFFEX",
        start=start,
        end=end,
        open=100,
        high=110,
        low=90,
        close=105,
        volume=500,
    )
    if bad == "symbol":
        bar = bar.model_copy(update={"symbol": "CFFEX.IF2503"})
    if bad == "venue":
        bar = Bar(**{**bar.model_dump(), "exchange": "DCE"})
    if bad == "frequency":
        bar = bar.model_copy(update={"freq": "5m"})
    with pytest.raises(ValueError):
        _daily_bar_row(bar, start if bad == "clock" else end, cell)


def test_daily_stream_rejects_duplicate_bar():
    from datetime import UTC

    from joseph_mini.daily_futures import _stamped_events

    cell = CoverageCell("daily_ticks", date(2025, 1, 2), "CFFEX.IF2502")
    start = datetime(2025, 1, 2, 1, tzinfo=UTC)
    end = datetime(2025, 1, 2, 7, tzinfo=UTC)
    bar = Bar(
        symbol=cell.symbol,
        exchange="CFFEX",
        start=start,
        end=end,
        open=100,
        high=110,
        low=90,
        close=105,
        volume=500,
    )

    class Stream:
        count = 0

        def peek(self):
            return end if self.count < 2 else None

        def next(self):
            self.count += 1
            return bar

    with pytest.raises(ValueError, match="duplicate"):
        list(_stamped_events(Stream(), frozenset({cell}), cell.capability_id))


def test_daily_next_close_missing_execution_row_names_cell_and_publishes_no_result(
    tmp_path, monkeypatch
):
    from joseph_mini.batch import BatchError
    from joseph_mini.weights import CONTRACT_DAY

    with pytest.raises(BatchError) as exc:
        run_daily_batch(tmp_path, monkeypatch, timing="next_close", missing_close=True)
    assert CONTRACT_DAY in str(exc.value)
    assert "CFFEX.IF2502" in str(exc.value)
    assert "2025-01-03" in str(exc.value)
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_daily_next_close_fills_and_settles_independently(tmp_path, monkeypatch):
    tables = run_daily_batch(tmp_path, monkeypatch, timing="next_close", alter=True)
    assert [
        (
            r["submitted_at"],
            r["timestamp"],
            r["side"],
            r["fill_quantity"],
            r["fill_price"],
            r["fee"],
        )
        for r in tables["fills"].to_pylist()
    ] == [
        ("2025-01-02T15:00:00", "2025-01-03T15:00:00", "BUY", 1, 3100, 93),
        ("2025-01-03T15:00:00", "2025-01-06T15:00:00", "SELL", 1, 3000, 90),
    ]
    ledger = tables["ledger"].to_pylist()
    assert [(r["entry_type"], r["amount"]) for r in ledger] == [
        ("INIT", 3000000),
        ("COMMISSION", -93),
        ("SETTLEMENT", -30000),
        ("COMMISSION", -90),
    ]
    assert ledger[-1]["balance_after"] == 2969817
    margins = tables["daily"]["account_margin"].to_pylist()
    assert margins[0] == margins[-1] == 0 < margins[1]


@pytest.mark.parametrize(
    "changes",
    [
        {"volume": 0},
        {"extra": {"tradable": False}},
        {"extra": {"suspended": True}},
        {"extra": {"limit_up": 3000}},
    ],
)
def test_daily_next_close_cancels_without_carry_or_lookahead(tmp_path, monkeypatch, changes):
    with monkeypatch.context() as control:
        baseline = run_daily_batch(tmp_path / "base", control, timing="next_close", alter=True)
    tables = run_daily_batch(
        tmp_path / "case", monkeypatch, timing="next_close", bar_changes=changes
    )
    assert tables["fills"].num_rows == 0
    (order,) = tables["orders"].to_pylist()
    for key in ("order_id", "side", "offset", "quantity", "submitted_at", "symbol"):
        assert order[key] == baseline["orders"].to_pylist()[0][key]
    assert order["status"] == "CANCELLED"
    assert order["trading_date"] == date(2025, 1, 3)


def test_daily_next_close_partial_then_exit_actual_holdings(tmp_path, monkeypatch):
    tables = run_daily_batch(
        tmp_path,
        monkeypatch,
        timing="next_close",
        weight=0.6,
        bar_changes={"volume": 3},
        participation=0.5,
    )
    entry, exit_order = tables["orders"].to_pylist()
    assert (entry["quantity"], entry["filled_quantity"], entry["status"], entry["reason"]) == (
        2,
        1,
        "CANCELLED",
        "participation",
    )
    assert (exit_order["quantity"], exit_order["filled_quantity"]) == (1, 1)


def test_daily_next_close_end_preserves_position_and_cancels_pending_exit(tmp_path, monkeypatch):
    tables = run_daily_batch(tmp_path, monkeypatch, timing="next_close", exit=False, weight=0.31)
    entry, exit_order = tables["orders"].to_pylist()
    assert entry["status"] == "FILLED"
    assert (exit_order["kind"], exit_order["status"]) == ("decision", "CANCELLED")
    assert tables["fills"].num_rows == 1
    position = tables["positions"].to_pylist()[-1]
    assert (position["trading_date"], position["quantity"]) == (date(2025, 1, 6), 1)


def test_dynamic_close_admits_each_physical_contract_without_open(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from joseph_mini import batch
    from joseph_mini.daily_futures import dynamic_execution_points

    day = date(2025, 1, 6)
    symbols = {"SHFE.ag2502", "SHFE.ag2503"}
    admitted = []
    stamp = datetime.fromisoformat("2025-01-06T07:00:00+00:00")

    class State:
        @staticmethod
        def admit_cached(capability, cells, **kwargs):
            (cell,) = cells
            admitted.append((capability, cell.symbol))
            return "fixture", cell

    def events(cell, cells):
        yield (
            stamp,
            {
                "symbol": cell.symbol,
                "timestamp": stamp.isoformat(),
                "volume": 0 if cell.symbol.endswith("2502") else 42,
                "extra": {"visibility_assumption": "2025-01-06T09:00:00+00:00"},
            },
        )

    monkeypatch.setattr("joseph_mini.daily_futures.contract_day_execution_events", events)
    monkeypatch.setattr(batch, "_read_provenance", lambda *args: {})
    config = SimpleNamespace(dal=SimpleNamespace(revisions={}))
    points = dynamic_execution_points(
        day, symbols, config, {}, State(), tmp_path, None, {}, tmp_path, [], daily_close=True
    )
    assert admitted == [("future-bar", symbol) for symbol in sorted(symbols)]
    assert [(row["symbol"], row["volume"]) for _, row in points] == [
        ("SHFE.ag2502", 0),
        ("SHFE.ag2503", 42),
    ]
    assert all(at == stamp and row["_point_observation"] for at, row in points)
    assert all(row["known_at"] == "2025-01-06T09:00:00+00:00" for _, row in points)


def test_close_observation_rejects_missing_or_wrong_contract():
    from joseph_mini.daily_futures import close_execution_point

    with pytest.raises(ValueError, match="one daily close"):
        close_execution_point([], "SHFE.ag2502")
    with pytest.raises(ValueError, match="one daily close"):
        close_execution_point([{"symbol": "SHFE.ag2503"}], "SHFE.ag2502")


def test_strategy_input_binding_hooks_are_absent():
    """Strategy input binding hooks are absent from admission and replay."""
    import ast
    from pathlib import Path

    import joseph_mini

    forbidden = {
        "bind_research_inputs",
        "bind_daily_inputs",
        "research_window",
        "prepare_research_snapshots",
        "decode_market_day",
        "read_symbol_maps",
    }
    for path in Path(joseph_mini.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names = {
            node.name
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            else node.id
            if isinstance(node, ast.Name)
            else node.attr
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Name, ast.Attribute))
        }
        names.update(
            name
            for node in ast.walk(tree)
            if isinstance(node, ast.alias)
            for name in (node.name, node.asname)
            if name is not None
        )
        assert not names & forbidden, path
        literals = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        assert not literals & forbidden, path


def test_post_settlement_callback_uses_current_equity_and_portfolio_sizer():
    from types import SimpleNamespace

    from joseph_mini.daily_futures import post_close_resize_callback
    from joseph_mini.portfolio import EpisodeSizing

    day = date(2025, 1, 6)
    symbol = "SHFE.ag2502"
    policy = EpisodeSizing(1000)
    policy.share(1)
    replay = SimpleNamespace(
        allocation=policy,
        opportunity_sizing={(day, 0): ("SHFE.ag", 0.5, 100.0, 1.0)},
        context={(day, 0): {}},
    )
    plan = SimpleNamespace(opportunities=[(symbol, 0, set(), {})])
    resize = post_close_resize_callback(replay, plan, day)
    assert resize(0, symbol, 0, False, False, 800) == 4
    assert policy.share(1) == 800
    assert replay.context[(day, 0)] == {"share": 800, "notional": 400}
    assert resize(0, symbol, 0, False, False, 1200) == 6
    assert replay.context[(day, 0)] == {"share": 1200, "notional": 600}


def test_post_close_sizing_rejects_missing_or_invalid_inputs():
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.daily_futures import post_close_target_quantity

    valid = ("SHFE.ag", 0.1, 100.0, 10.0)
    assert post_close_target_quantity(valid, "SHFE.ag2502", "SHFE.ag2502", 1900) == 0
    assert post_close_target_quantity(valid, "SHFE.ag2502", "SHFE.ag2502", 10000) == 1
    for bad, symbol, equity in (
        (None, "SHFE.ag2502", 10000),
        (valid, "SHFE.ag2503", 10000),
        (("SHFE.ag", 0.1, 0, 10), "SHFE.ag2502", 10000),
        (("SHFE.ag", float("nan"), 100, 10), "SHFE.ag2502", 10000),
        (valid, "SHFE.ag2502", float("nan")),
    ):
        with pytest.raises(BatchError, match="post-close decision"):
            post_close_target_quantity(bad, symbol, "SHFE.ag2502", equity)


def test_native_decision_prices_visible_same_day_close_without_retiming():
    from datetime import UTC
    from types import SimpleNamespace

    from joseph_mini.portfolio import EpisodeSizing
    from joseph_mini.trading.models import Bar as TradingBar
    from joseph_mini.weights import WeightReplay, WeightStrategyError

    day = date(2025, 1, 6)
    symbol = "SHFE.ag2502"
    close = datetime(2025, 1, 6, 15)
    cutoff = datetime(2025, 1, 6, 18)
    replay = WeightReplay(
        ("SHFE.ag",),
        "Asia/Shanghai",
        EpisodeSizing(1000),
        1000,
        "fixture",
        SimpleNamespace(clock="future-bar", decision_timing="next_close"),
    )
    bar = TradingBar(
        timestamp=close,
        open_time=close,
        trading_date=day,
        symbol=symbol,
        open=100,
        high=100,
        low=100,
        close=100,
        volume=10,
    )
    key = (day, close, symbol)
    replay.bars[key] = bar
    replay.bars_by_day[day] = {symbol: [bar]}
    replay._bar_rows[key] = {
        "day": day.isoformat(),
        "symbol": symbol,
        "timestamp": "2025-01-06T07:00:00+00:00",
        "known_at": "2025-01-06T09:00:00+00:00",
        "close": 100,
    }
    replay._bar_arrivals[key] = datetime(2025, 1, 6, 9, tzinfo=UTC)
    assert replay._bar(day, cutoff, symbol, datetime(2025, 1, 6, 10, tzinfo=UTC)) is bar
    assert replay._opportunity(day, cutoff, {symbol})[symbol].timestamp == close
    with pytest.raises(WeightStrategyError, match="missing contract bar"):
        replay._bar(day, cutoff, symbol, datetime(2025, 1, 6, 8, tzinfo=UTC))


@pytest.mark.parametrize(
    ("selector", "claim"),
    [
        ("SHFE.ag%1", None),
        (
            "SHFE.ag%1",
            {"selector": "SHFE.au%1", "product": "SHFE.ag", "physical_symbol": "SHFE.ag2502"},
        ),
        (
            "SHFE.ag%1",
            {"selector": "SHFE.ag%1", "product": "SHFE.au", "physical_symbol": "SHFE.au2502"},
        ),
        (
            "SHFE.ag%1",
            {"selector": "SHFE.ag%1", "product": "SHFE.ag", "physical_symbol": "SHFE.au2502"},
        ),
    ],
)
def test_native_selector_mapping_rejects_invalid_claim_by_selector(selector, claim):
    from joseph_mini.daily_futures import validate_selector_mappings

    evidence = {} if claim is None else {selector: claim}
    with pytest.raises(ValueError, match=r"SHFE\.ag%1"):
        validate_selector_mappings({selector: "SHFE.ag"}, evidence)


def test_native_selector_mapping_accepts_canonical_contract():
    from joseph_mini.daily_futures import validate_selector_mappings

    selector = "SHFE.ag%1"
    assert validate_selector_mappings(
        {selector: "SHFE.ag"},
        {selector: {"selector": selector, "product": "SHFE.ag", "physical_symbol": "SHFE.ag2502"}},
    ) == {selector: "SHFE.ag2502"}


def test_selector_snapshot_mapping_covers_target_and_held_without_mutation():
    from types import SimpleNamespace

    from joseph_mini.daily_futures import prepare_selector_mappings
    from joseph_mini.weights import DailySnapshot

    day, previous = date(2025, 1, 3), date(2025, 1, 2)
    cutoff = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    old = DailySnapshot(previous, date(2024, 12, 31), "SHFE.au%1", cutoff, "SHFE.au2502")
    replay = SimpleNamespace(
        _selector_snapshots={(previous, old.selector): old}, _daily_snapshots={}
    )
    selectors = {"SHFE.ag%1": "SHFE.ag", "SHFE.au%1": "SHFE.au"}
    evidence = {
        "SHFE.ag%1": {
            "selector": "SHFE.ag%1",
            "product": "SHFE.ag",
            "physical_symbol": "SHFE.ag2502",
        },
    }
    with pytest.raises(ValueError, match=r"SHFE\.au%1"):
        prepare_selector_mappings(replay, day, previous, cutoff, selectors, evidence)
    assert replay._selector_snapshots == {(previous, old.selector): old}
    assert replay._daily_snapshots == {}
    evidence["SHFE.au%1"] = {
        "selector": "SHFE.au%1",
        "product": "SHFE.au",
        "physical_symbol": "SHFE.au2502",
    }
    result = prepare_selector_mappings(replay, day, previous, cutoff, selectors, evidence)
    assert [item.contract for item in result] == ["SHFE.ag2502", "SHFE.au2502"]
    assert replay._selector_snapshots[(previous, old.selector)] is old


def test_native_decision_mapping_rejects_missing_held_selector_before_recording():
    from types import SimpleNamespace

    from joseph_mini.daily_futures import selection_day_decisions
    from joseph_mini.weights import DailySnapshot, WeightDecision

    previous, day = date(2025, 1, 2), date(2025, 1, 3)
    cutoff = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    old = DailySnapshot(previous, date(2024, 12, 31), "SHFE.au%1", cutoff, "SHFE.au2502")
    replay = SimpleNamespace(
        _selector_snapshots={(previous, old.selector): old}, _daily_snapshots={}
    )
    strategy = SimpleNamespace(
        products=("SHFE.ag", "SHFE.au"),
        universe=("SHFE.ag%1", "SHFE.au%1"),
        selector_evidence={
            "SHFE.ag%1": {
                "selector": "SHFE.ag%1",
                "product": "SHFE.ag",
                "physical_symbol": "SHFE.ag2502",
            }
        },
    )
    decision = WeightDecision(cutoff, (), ({"selector": "SHFE.ag%1"}, {"selector": "SHFE.au%1"}))
    snapshots = {}
    with pytest.raises(ValueError, match=r"SHFE\.au%1"):
        selection_day_decisions(
            day,
            (previous, day),
            cutoff,
            strategy,
            replay,
            ([decision], {}),
            {"SHFE.au2502"},
            snapshots,
        )
    assert snapshots == {} and replay._daily_snapshots == {}
    assert replay._selector_snapshots == {(previous, old.selector): old}

    # A carried old contract with no new target does not require a new mapping.
    only_ag = WeightDecision(cutoff, (), ({"selector": "SHFE.ag%1"},))
    selected = selection_day_decisions(
        day, (previous, day), cutoff, strategy, replay, ([only_ag], {}), {"SHFE.au2502"}, snapshots
    )
    assert selected.selector == "SHFE.ag%1" and selected.contract == "SHFE.ag2502"
    assert snapshots[day] == (selected,)
    assert replay._selector_snapshots[(previous, old.selector)] is old


def test_research_data_plane_entry_points_are_retired():
    from joseph_mini import daily_futures
    from joseph_mini.weights import WeightReplay

    for name in (
        "research_window",
        "verify_research_evidence",
        "research_day_decisions",
        "research_clock_decisions",
        "plan_research_inputs",
        "validate_research_clock",
    ):
        assert not hasattr(daily_futures, name), name
    assert not hasattr(WeightReplay, "prepare_research_snapshots")


def test_native_selector_window_admission_uses_only_declared_demands(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from joseph_mini.batch_admission import AdmissionState, prepare_window_admissions

    day = date(2025, 1, 3)
    cells = {CoverageCell("future-bar", day, "SHFE.ag")}
    child = SimpleNamespace(selection_evidence=lambda as_of, view: {})
    strategy = SimpleNamespace(
        sessions=(day,),
        warmup_dates=(date(2025, 1, 2),),
        children={"child": child},
        primary_instrument="SHFE.ag%1",
        additional_instruments=(),
        products=("SHFE.ag",),
    )
    instance = SimpleNamespace(strategy=strategy, uses_selector=True, demands={"future-bar": cells})
    provider = SimpleNamespace(transports=("file",))
    config = SimpleNamespace(
        filters=None,
        dal=SimpleNamespace(
            sources={"future-bar": ["fixture"]},
            revisions={},
            replay_manifests={},
            expected_records={},
            providers={},
            corporate_actions=None,
        ),
    )
    state = AdmissionState(
        config=config,
        providers={"fixture": provider},
        base_dir=tmp_path,
        cache_dir=tmp_path,
        manifests={},
        authority=SimpleNamespace(revision=object(), expected_record=None),
    )
    captured = []

    def capture(request):
        captured.append(request)
        return SimpleNamespace(windows={})

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    prepare_window_admissions(state, [instance], {}, work_dir=tmp_path)
    assert len(captured) == 1
    assert {key: set(value) for key, value in captured[0].demands.items()} == {"future-bar": cells}
    assert captured[0].context.project_catalog_to_future_bar is False
    assert state.window_mode


def test_native_mapping_does_not_recompute_contract_ranking(monkeypatch):
    from types import SimpleNamespace

    from joseph_dal import ranked_futures

    from joseph_mini.daily_futures import prepare_selector_mappings

    def reject(*args, **kwargs):
        raise AssertionError("ranking must remain with the strategy")

    monkeypatch.setattr(ranked_futures, "point_in_time_window", reject)
    day, previous = date(2025, 1, 3), date(2025, 1, 2)
    cutoff = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    replay = SimpleNamespace(_selector_snapshots={}, _daily_snapshots={})
    selector = "SHFE.ag%1"
    result = prepare_selector_mappings(
        replay,
        day,
        previous,
        cutoff,
        {selector: "SHFE.ag"},
        {selector: {"selector": selector, "product": "SHFE.ag", "physical_symbol": "SHFE.ag2502"}},
    )
    assert result[0].contract == "SHFE.ag2502"


def test_bare_weight_selector_mapping_uses_same_decision_evidence():
    from types import SimpleNamespace

    from joseph_mini.daily_futures import selection_day_decisions
    from joseph_mini.weights import WeightDecision

    day, previous = date(2025, 1, 3), date(2025, 1, 2)
    cutoff = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    strategy = SimpleNamespace(
        products=("SHFE.ag",), primary_instrument="SHFE.ag%1", additional_instruments=()
    )
    replay = SimpleNamespace(_selector_snapshots={}, _daily_snapshots={})
    evidence = {
        "SHFE.ag%1": {
            "selector": "SHFE.ag%1",
            "product": "SHFE.ag",
            "physical_symbol": "SHFE.ag2502",
        }
    }
    decision = WeightDecision(cutoff, (("SHFE.ag", 0.3),))
    snapshot = selection_day_decisions(
        day, (previous, day), cutoff, strategy, replay, ([decision], {}), set(), {}, evidence
    )
    assert snapshot.contract == "SHFE.ag2502"


@pytest.mark.parametrize("entry", ["snapshot", "snapshot2", "bare", "missing"])
def test_native_strategy_entries_replay_without_research_sources(tmp_path, monkeypatch, entry):
    from copy import deepcopy

    import yaml
    from joseph_alpha import WeightStrategy
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot
    from test_batch_weights import trading_days

    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config
    from joseph_mini.batch_results import read_results

    class Native(WeightStrategy):
        products = ("CFFEX.IF",)
        primary_instrument = "CFFEX.IF%1"
        timezone = "Asia/Shanghai"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"
        warmup_sessions = 1

        def demands(self, start, end):
            days = (*self.warmup_dates, *self.sessions)
            return [
                CoverageCell(capability, day, self.products[0])
                for day in days
                for capability in ("future-bar", "future-contract-catalog")
            ]

        def decide(self, as_of, view):
            if entry != "bare":
                raise AssertionError("snapshot strategy")
            self._view = view
            self._stamp = as_of
            if as_of.date().isoformat() != "2025-01-02":
                return []
            self.decisions.append(
                {
                    "decision_id": "2025-01-02#0",
                    "trading_date": date(2025, 1, 2),
                    "timestamp": datetime(2025, 1, 2, 17),
                    "symbol": self.products[0],
                    "weight": 1.0,
                    "inputs": {},
                }
            )
            return [(self.products[0], 1.0)]

        def publish(self, as_of, view, *, strategy_id):
            assert view.rows("future-bar") and view.rows("future-contract-catalog")
            self._view = view
            self._stamp = as_of
            if as_of.date().isoformat() != "2025-01-02":
                return None
            return StrategySnapshot(
                strategy_id,
                as_of,
                (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),),
            )

        def selection_evidence(self, as_of, view):
            assert view is self._view and as_of == self._stamp
            return {
                self.primary_instrument: {
                    "selector": self.primary_instrument,
                    "product": self.products[0],
                    "physical_symbol": "CFFEX.IF2502",
                }
            }

    if entry == "missing":
        monkeypatch.setattr(Native, "selection_evidence", None)
    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", Native)
    declaration = CapabilityDeclaration(
        capability_id="future-contract-catalog",
        schema_version="1",
        source="fixture",
        history_mode="by_date",
    )
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (*batch_fixture.FixtureProvider.capabilities, declaration),
    )
    data = rows()
    data.pop("future-bar-minute")
    product_rows = []
    physical_rows = []
    for row in data["future-bar"]:
        row.update(
            subject="CFFEX.IF",
            product="CFFEX.IF",
            timestamp=shanghai(row["day"], "17:00"),
            known_at=shanghai(row["day"], "17:00"),
        )
        row.pop("availability", None)
        product_rows.append(row)
        if row["day"] in ("2025-01-02", "2025-01-03") and row["symbol"] == "CFFEX.IF2502":
            physical = deepcopy(row)
            physical.update(
                subject=row["symbol"],
                open=3000.0,
                high=3010.0,
                low=2990.0,
                close=3000.0,
                volume=100.0,
            )
            physical_rows.append(physical)
    data["future-bar"] = product_rows + physical_rows
    data["future-contract-catalog"] = [
        {
            "day": day,
            "subject": "CFFEX.IF",
            "product": "CFFEX.IF",
            "symbol": symbol,
            "listing_date": "2024-06-01",
            "maturity_date": "2025-02-21",
            "timestamp": shanghai(day, "17:00"),
            "known_at": shanghai(day, "17:00"),
        }
        for day in trading_days()
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
    ]
    data["execution-costs"] = [
        row for row in data["execution-costs"] if row["symbol"] != "CFFEX.IH2502"
    ]
    sources = {
        cap: ["fixture"]
        for cap in ("trading-calendar", "future-bar", "future-contract-catalog", "execution-costs")
    }
    config_path = build(data, sources=sources, products=("CFFEX.IF",))
    config = yaml.safe_load(config_path.read_text())
    config["portfolios"] = [
        {
            "id": "equal",
            "klass": "ActiveEqualNotional"
            if entry == "bare"
            else "joseph_alpha.components.EqualWeight",
        }
    ]
    config["strategies"][0]["params"] = {}
    if entry == "snapshot2":
        second = deepcopy(config["strategies"][0])
        second["id"] = "strategy-2"
        config["strategies"].append(second)
    config["accounts"][0]["fractional_diagnostic"] = False
    config["trading_gateway"] = {
        "klass": "NaiveBarGateway",
        "params": {
            "participation": 1.0,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
            "bar_class": "daily",
        },
    }
    config_path.write_text(yaml.safe_dump(config))
    if entry == "missing":
        from joseph_mini.batch import BatchError

        with pytest.raises(BatchError, match=r"missing.*CFFEX\.IF%1"):
            run_batch(
                load_config(config_path, start="2025-01-02", end="2025-01-03"),
                base_dir=tmp_path / "work",
                output=tmp_path / "out",
                date_source="cli",
            )
        assert not (tmp_path / "out").exists()
        return
    run_batch(
        load_config(config_path, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path / "work",
        output=tmp_path / "out",
        date_source="cli",
    )
    result = read_results(tmp_path / "out")
    key = "equal" if entry in {"snapshot", "snapshot2"} else "strategy-1"
    assert result.instances[key].tables["fills"].num_rows > 0
    if entry == "bare":
        import json

        decision = result.instances[key].tables["decisions"].to_pylist()[0]
        evidence = json.loads(decision["payload"])["selection_evidence"]
        assert evidence["CFFEX.IF%1"]["physical_symbol"] == "CFFEX.IF2502"
        assert decision["weight"] == 1.0
    if entry == "snapshot2":
        import json

        decision = result.instances[key].tables["decisions"].to_pylist()[0]
        contributions = json.loads(decision["payload"])["contributions"]
        assert [(item["source"], item["rank"]) for item in contributions] == [
            ("strategy-1", 1),
            ("strategy-2", 1),
        ]


@pytest.mark.parametrize("declared", ["CFFEX.IH", "SHFE.ag"])
def test_native_snapshot_product_rejects_mismatch_or_undeclared(declared):
    from dataclasses import replace

    from test_composite_multiselector import DAY, STAMP, prepared

    from joseph_mini.weights import WeightStrategyError, _Context

    selector = "CFFEX.IF*1"
    replay = prepared({selector: "CFFEX.IF2502"})
    snapshot = replace(
        replay._selector_snapshots[(DAY, selector)], receipt=None, declared_product=declared
    )
    with pytest.raises(WeightStrategyError, match="product"):
        _Context(replay, DAY, STAMP)._snapshot_product(snapshot, STAMP)


def test_legacy_selector_without_receipt_still_fails_closed():
    from dataclasses import replace

    from test_composite_multiselector import DAY, STAMP, prepared

    from joseph_mini.weights import WeightStrategyError, _Context

    selector = "CFFEX.IF*1"
    replay = prepared({selector: "CFFEX.IF2502"})
    snapshot = replace(replay._selector_snapshots[(DAY, selector)], receipt=None)
    with pytest.raises(WeightStrategyError, match="lacks authority receipt"):
        _Context(replay, DAY, STAMP)._snapshot_product(snapshot, STAMP)


def test_selected_contract_missing_execution_row_names_instrument_and_session(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from joseph_mini.batch import BatchError
    from joseph_mini.daily_futures import dynamic_execution_points

    day = date(2025, 1, 3)
    symbol = "SHFE.ag2502"

    class State:
        @staticmethod
        def admit_cached(*args, **kwargs):
            raise BatchError("missing admitted coverage")

    with pytest.raises(BatchError, match=r"SHFE\.ag2502.*2025-01-03"):
        dynamic_execution_points(
            day,
            {symbol},
            SimpleNamespace(dal=SimpleNamespace(revisions={})),
            {},
            State(),
            tmp_path,
            None,
            {},
            tmp_path,
            [],
            daily_close=True,
            contract_day=True,
        )


def test_49_selector_native_contract_rows_preflight_and_read(tmp_path, monkeypatch):
    """Existing-behavior characterization for 49 distinct selector products."""
    import string
    from pathlib import Path
    from types import SimpleNamespace

    from joseph_dal import Window, publish_revision
    from joseph_dal.preflight import SourceSpec, preflight

    from joseph_mini.batch_config import DEFAULT_BAR_GATEWAY
    from joseph_mini.daily_futures import contract_day_execution_events, plan_execution_inputs

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/batch-fixture"))
    from batch_fixture import FixtureProvider, _Rows

    codes = [a + b for a in string.ascii_lowercase[:2] for b in string.ascii_lowercase][:49]
    products = tuple(f"SHFE.{code}" for code in codes)
    selectors = tuple(f"{product}%1" for product in products)
    contracts = tuple(f"{product}2503" for product in products)
    sessions = (date(2025, 1, 2), date(2025, 1, 3))
    cells = {
        CoverageCell("future-bar", day, contract) for day in sessions for contract in contracts
    }
    strategy = SimpleNamespace(
        primary_instrument=selectors[0],
        additional_instruments=selectors[1:],
        decision_timing="next_close",
        decide_composite=lambda: None,
    )
    config = SimpleNamespace(
        gateway=DEFAULT_BAR_GATEWAY,
        trading_gateway=SimpleNamespace(params={"participation": 1.0}),
        dal=SimpleNamespace(sources={"future-bar": ["fixture"]}),
    )
    demands = {"future-bar": set(cells)}
    plan_execution_inputs(config, strategy, products, sessions, True, demands)
    assert demands == {"future-bar": cells}
    rows = [
        {
            "day": str(cell.day),
            "subject": cell.symbol,
            "symbol": cell.symbol,
            "timestamp": shanghai(str(cell.day), "15:00"),
            "known_at": shanghai(str(cell.day), "17:00"),
            "open": 10.0,
            "high": 100.0,
            "low": 9.0,
            "close": 10.5 + contracts.index(cell.symbol),
            "volume": 100.0,
            "open_interest": 1.0,
        }
        for cell in sorted(cells, key=str)
    ]
    revision = tmp_path / "native-revision"
    publish_revision(
        _Rows(rows),
        "future-bar",
        Window(start=sessions[0], end=sessions[-1]),
        revision,
        receipt_name="receipt.json",
    )
    admitted = preflight(
        cells, SourceSpec(FixtureProvider, revisions=(revision,)), persist_manifest=False
    )
    events = list(contract_day_execution_events(admitted, cells))
    assert len(events) == 98
    assert {(date.fromisoformat(row["day"]), row["symbol"]) for _, row in events} == {
        (day, symbol) for day in sessions for symbol in contracts
    }

    from cost_stub import Costs
    from gateway_stub import gateway_engine
    from test_margin_release_points import engine_bar

    engine = gateway_engine(
        initial_capital=100000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
        },
    )
    first = {symbol: engine_bar(2, "15:00", symbol, 10.5) for symbol in contracts}
    result = engine.replay_batch_day(
        trading_date=sessions[0],
        opportunities=[(symbol, 1, {symbol}, {symbol: first[symbol]}) for symbol in contracts],
        contract_bars=[first],
        settlement_price=dict.fromkeys(contracts, 10.5),
        margin_rates=dict.fromkeys(contracts, 0.1),
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=False,
        next_close=True,
        decision_bars_to_feed=False,
    )
    assert not result.fills
    second = {
        row["symbol"]: engine_bar(3, "15:00", row["symbol"], row["close"])
        for _, row in events
        if row["day"] == str(sessions[1])
    }
    result = engine.replay_batch_day(
        trading_date=sessions[1],
        opportunities=[],
        contract_bars=[second],
        settlement_price={symbol: bar.close for symbol, bar in second.items()},
        margin_rates=dict.fromkeys(contracts, 0.1),
        settlement_timestamp=datetime(2025, 1, 3, 15),
        next_open=False,
        next_close=True,
        decision_bars_to_feed=False,
    )
    assert {fill.symbol: fill.fill_price for fill in result.fills} == {
        symbol: 10.5 + index for index, symbol in enumerate(contracts)
    }


def test_next_close_two_contracts_fill_from_each_next_session_row():
    """Existing-behavior characterization of independent next-session fills."""
    from cost_stub import Costs
    from gateway_stub import gateway_engine
    from test_margin_release_points import A, B, engine_bar

    engine = gateway_engine(
        initial_capital=10000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        integer_lots=True,
        gateway_inputs={
            "bar_class": "daily",
            "participation": 1,
            "post_close_time": "15:00",
            "fill_timing": "next_close",
        },
    )
    first = {A: engine_bar(2, "15:00", A, 100), B: engine_bar(2, "15:00", B, 200)}
    initial = engine.replay_batch_day(
        trading_date=date(2025, 1, 2),
        opportunities=[(A, 1, {A}, {A: first[A]}), (B, 1, {B}, {B: first[B]})],
        contract_bars=[first],
        settlement_price={A: 100, B: 200},
        margin_rates={A: 0.1, B: 0.1},
        settlement_timestamp=datetime(2025, 1, 2, 15),
        next_open=False,
        next_close=True,
        decision_bars_to_feed=False,
    )
    assert initial.fills == ()
    next_rows = {A: engine_bar(3, "15:00", A, 110), B: engine_bar(3, "15:00", B, 220)}
    filled = engine.replay_batch_day(
        trading_date=date(2025, 1, 3),
        opportunities=[],
        contract_bars=[next_rows],
        settlement_price={A: 110, B: 220},
        margin_rates={A: 0.1, B: 0.1},
        settlement_timestamp=datetime(2025, 1, 3, 15),
        next_open=False,
        next_close=True,
        decision_bars_to_feed=False,
    )
    assert {fill.symbol: fill.fill_price for fill in filled.fills} == {A: 110, B: 220}


@pytest.mark.parametrize(
    ("timing", "uses_float_floor"), [("next_open", False), ("next_close", True)]
)
def test_daily_timing_routes_float_floor_only_for_next_close(
    tmp_path, monkeypatch, timing, uses_float_floor
):
    from joseph_mini import daily_futures

    calls = []
    original = daily_futures.post_close_engine_options

    def spy(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(daily_futures, "post_close_engine_options", spy)
    run_daily_batch(tmp_path, monkeypatch, timing=timing)
    assert bool(calls) is uses_float_floor


def test_native_selector_pinned_admission_covers_catalog_physical_cells(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from joseph_mini.batch_admission import AdmissionState, prepare_pinned_admissions

    day = date(2025, 1, 3)
    product_cell = CoverageCell("future-bar", day, "SHFE.ag")
    catalog_cell = CoverageCell("future-contract-catalog", day, "SHFE.ag")
    strategy = SimpleNamespace(
        sessions=(day,),
        warmup_dates=(),
        children={"s": SimpleNamespace(selection_evidence=lambda *args: {})},
    )
    instance = SimpleNamespace(
        strategy=strategy,
        uses_selector=True,
        demands={"future-bar": {product_cell}, "future-contract-catalog": {catalog_cell}},
    )
    config = SimpleNamespace(
        start=day,
        end=day,
        filters=None,
        dal=SimpleNamespace(
            sources={"future-bar": ["fixture"], "future-contract-catalog": ["fixture"]},
            revisions={"future-bar": ["day"], "future-contract-catalog": ["catalog"]},
            replay_manifests={},
            expected_records={},
            providers={},
            corporate_actions=None,
        ),
    )
    state = AdmissionState(
        config=config,
        providers={"fixture": SimpleNamespace(transports=("file",))},
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    captured = []

    def capture(request):
        captured.append(request)
        return SimpleNamespace(windows={})

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    prepare_pinned_admissions(state, [instance], {}, work_dir=tmp_path)
    assert len(captured) == 1
    request = captured[0]
    assert {key: set(value) for key, value in request.demands.items()} == {
        "future-bar": {product_cell},
        "future-contract-catalog": {catalog_cell},
    }
    assert request.context.project_catalog_to_future_bar is True
    assert request.context.project_catalog_to_observation is False
    assert request.context.session_days == frozenset({day})


def test_mixed_selector_pinned_projection_uses_per_target_session_days(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from joseph_mini.batch_admission import AdmissionState, prepare_pinned_admissions

    native_day = date(2025, 1, 2)
    plugin_only_day = date(2025, 1, 3)
    native_instance = SimpleNamespace(
        strategy=SimpleNamespace(
            sessions=(native_day,),
            warmup_dates=(),
            children={"s": SimpleNamespace(selection_evidence=lambda *args: {})},
        ),
        uses_selector=True,
        demands={
            "future-bar": {CoverageCell("future-bar", native_day, "SHFE.ag")},
            "future-contract-catalog": {
                CoverageCell("future-contract-catalog", native_day, "SHFE.ag")
            },
        },
    )
    plugin_instance = SimpleNamespace(
        strategy=SimpleNamespace(
            primary_instrument="SHFE.ag%1",
            sessions=(native_day, plugin_only_day),
            warmup_dates=(),
            children={},
        ),
        uses_selector=True,
        demands={
            "future-contract-catalog": {
                CoverageCell("future-contract-catalog", native_day, "SHFE.ag"),
                CoverageCell("future-contract-catalog", plugin_only_day, "SHFE.ag"),
            }
        },
    )
    config = SimpleNamespace(
        start=native_day,
        end=plugin_only_day,
        filters=None,
        dal=SimpleNamespace(
            sources={
                "future-bar": ["fixture"],
                "future-contract-catalog": ["fixture"],
                "contract-observation": ["fixture"],
            },
            revisions={
                "future-bar": ["day"],
                "future-contract-catalog": ["catalog"],
                "contract-observation": ["observations"],
            },
            replay_manifests={},
            expected_records={},
            providers={},
            corporate_actions=None,
        ),
    )
    state = AdmissionState(
        config=config,
        providers={"fixture": SimpleNamespace(transports=("file",))},
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    captured = []

    def capture(request):
        captured.append(request)
        return SimpleNamespace(windows={})

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    prepare_pinned_admissions(state, [native_instance, plugin_instance], {}, work_dir=tmp_path)
    assert len(captured) == 1
    context = captured[0].context
    assert context.project_catalog_to_observation is True
    assert context.project_catalog_to_future_bar is True
    assert context.session_days is None
    assert context.derived_session_days == {"future-bar": frozenset({native_day})}


def test_native_selector_window_admission_covers_catalog_physical_cells(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from joseph_mini.batch_admission import AdmissionState, prepare_window_admissions

    day = date(2025, 1, 3)
    product_cell = CoverageCell("future-bar", day, "SHFE.ag")
    catalog_cell = CoverageCell("future-contract-catalog", day, "SHFE.ag")
    strategy = SimpleNamespace(
        sessions=(day,),
        warmup_dates=(),
        children={"s": SimpleNamespace(selection_evidence=lambda *args: {})},
    )
    instance = SimpleNamespace(
        strategy=strategy,
        uses_selector=True,
        demands={"future-bar": {product_cell}, "future-contract-catalog": {catalog_cell}},
    )
    config = SimpleNamespace(
        filters=None,
        dal=SimpleNamespace(
            sources={"future-bar": ["fixture"], "future-contract-catalog": ["fixture"]},
            revisions={},
            replay_manifests={},
            expected_records={},
            providers={},
            corporate_actions=None,
        ),
    )
    state = AdmissionState(
        config=config,
        providers={"fixture": SimpleNamespace(transports=("file",))},
        base_dir=tmp_path,
        cache_dir=tmp_path,
        manifests={},
        authority=SimpleNamespace(revision=object(), expected_record=None),
    )
    captured = []

    def capture(request):
        captured.append(request)
        return SimpleNamespace(windows={})

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    prepare_window_admissions(state, [instance], {}, work_dir=tmp_path)
    assert len(captured) == 1
    request = captured[0]
    assert {key: set(value) for key, value in request.demands.items()} == {
        "future-bar": {product_cell},
        "future-contract-catalog": {catalog_cell},
    }
    assert request.context.project_catalog_to_future_bar is True
    assert request.context.session_days == frozenset({day})
    assert state.window_mode


def test_next_close_futures_decision_uses_settled_equity_after_loss(tmp_path, monkeypatch):
    tables = run_daily_batch(
        tmp_path,
        monkeypatch,
        timing="next_close",
        weight=0.3,
        settle_changes={"2025-01-03": 2900.0},
        decision_weights={"2025-01-03": 0.6, "2025-01-06": 0.0},
    )
    daily = {str(row["trading_date"]): row for row in tables["daily"].to_pylist()}
    allocations = tables["allocations"].to_pylist()
    decision = next(row for row in allocations if str(row["trading_date"]) == "2025-01-03")
    assert daily["2025-01-03"]["settlement_pnl"] < 0
    assert decision["share"] == daily["2025-01-03"]["equity"]


def _dal_capability_vocabulary():
    descriptors = joseph_dal.capability_descriptors()
    canonical = {descriptor.capability_id for descriptor in descriptors}
    retired = {
        legacy
        for descriptor in descriptors
        for legacy in descriptor.legacy_capability_ids
        if legacy not in canonical
    }
    retired.update(getattr(joseph_dal, "RETIRED_CAPABILITY_IDS", ()))
    retired -= canonical
    return canonical, retired


def _capability_constant_values():
    from joseph_mini import capabilities as mini_capabilities

    canonical, retired = _dal_capability_vocabulary()
    known = canonical | retired
    values = {}
    for module in (joseph_dal, mini_capabilities):
        for name in dir(module):
            value = getattr(module, name)
            if isinstance(value, str) and value in known:
                values[name] = value
    return values


def _direct_capability_modules():
    from joseph_mini import capabilities as mini_capabilities

    return {"joseph_dal": joseph_dal, "joseph_mini.capabilities": mini_capabilities}


def _scan_imports(tree, values, known, exports):
    direct = _direct_capability_modules()
    local = {}
    module_refs = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                target = alias.name
                if target in direct or target in exports:
                    if alias.asname:
                        module_refs[alias.asname] = target
                    elif "." not in target:
                        module_refs[target] = target
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            module = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                name = alias.asname or alias.name
                if module in direct:
                    value = getattr(direct[module], alias.name, None)
                    if isinstance(value, str) and value in known:
                        local[name] = value
                    continue
                if module in exports:
                    if alias.name in exports[module]:
                        local[name] = exports[module][alias.name]
                    continue
                target = f"{module}.{alias.name}" if module else alias.name
                if target in direct or target in exports:
                    module_refs[name] = target
    return local, module_refs


def _resolve_capability_expr(node, local, module_refs, exports, values, known):
    direct = _direct_capability_modules()
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value if node.value in known else None
    if isinstance(node, ast.Name):
        return local.get(node.id)
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in module_refs:
            target = module_refs[node.value.id]
            if target in direct:
                value = getattr(direct[target], node.attr, None)
                if isinstance(value, str) and value in known:
                    return value
                return None
            if target in exports:
                return exports[target].get(node.attr)
        if node.attr in values:
            return values[node.attr]
    return None


@lru_cache(maxsize=1)
def _production_module_exports():
    root = Path(__file__).resolve().parents[1] / "src" / "joseph_mini"
    trees = {}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        parts = relative.parts
        if parts[-1] == "__init__.py":
            module_parts = ("joseph_mini", *parts[:-1])
        else:
            module_parts = ("joseph_mini", *parts[:-1], parts[-1][:-3])
        trees[".".join(module_parts)] = ast.parse(path.read_text(encoding="utf-8"))
    values = _capability_constant_values()
    canonical, retired = _dal_capability_vocabulary()
    known = canonical | retired
    exports = {module: {} for module in trees}
    changed = True
    while changed:
        changed = False
        for module, tree in trees.items():
            local, module_refs = _scan_imports(tree, values, known, exports)
            out = exports[module]
            for name, value in local.items():
                if out.get(name) != value:
                    out[name] = value
                    changed = True
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    value = _resolve_capability_expr(
                        node.value, local, module_refs, exports, values, known
                    )
                    if value is None:
                        continue
                    for target in node.targets:
                        if isinstance(target, ast.Name) and out.get(target.id) != value:
                            out[target.id] = value
                            local[target.id] = value
                            changed = True
                elif (
                    isinstance(node, ast.AnnAssign)
                    and node.value is not None
                    and isinstance(node.target, ast.Name)
                ):
                    value = _resolve_capability_expr(
                        node.value, local, module_refs, exports, values, known
                    )
                    if value is not None and out.get(node.target.id) != value:
                        out[node.target.id] = value
                        local[node.target.id] = value
                        changed = True
    return exports


def _local_capability_constants(tree):
    values = _capability_constant_values()
    canonical, retired = _dal_capability_vocabulary()
    known = canonical | retired
    exports = _production_module_exports()
    local, module_refs = _scan_imports(tree, values, known, exports)
    changed = True
    while changed:
        changed = False
        for node in tree.body:
            if isinstance(node, ast.Assign):
                value = _resolve_capability_expr(
                    node.value, local, module_refs, exports, values, known
                )
                if value is not None:
                    for target in node.targets:
                        if isinstance(target, ast.Name) and local.get(target.id) != value:
                            local[target.id] = value
                            changed = True
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                value = _resolve_capability_expr(
                    node.value, local, module_refs, exports, values, known
                )
                if (
                    value is not None
                    and isinstance(node.target, ast.Name)
                    and local.get(node.target.id) != value
                ):
                    local[node.target.id] = value
                    changed = True
    return local


def _collection_capability_refs(node, local, module_refs, exports, values, known):
    if isinstance(node, (ast.List, ast.Set, ast.Tuple)):
        refs = []
        for item in node.elts:
            refs.extend(
                _collection_capability_refs(item, local, module_refs, exports, values, known)
            )
        return refs
    if isinstance(node, ast.Dict):
        refs = []
        for key in node.keys:
            if key is not None:
                refs.extend(
                    _collection_capability_refs(key, local, module_refs, exports, values, known)
                )
        for value in node.values:
            refs.extend(
                _collection_capability_refs(value, local, module_refs, exports, values, known)
            )
        return refs
    if isinstance(node, ast.Starred):
        return _collection_capability_refs(node.value, local, module_refs, exports, values, known)
    value = _resolve_capability_expr(node, local, module_refs, exports, values, known)
    return [value] if value is not None else []


def _vocabulary_violations(source, module):
    canonical, retired = _dal_capability_vocabulary()
    tree = ast.parse(source)
    values = _capability_constant_values()
    known = canonical | retired
    exports = _production_module_exports()
    local, module_refs = _scan_imports(tree, values, known, exports)
    # Include aliases chained through local module-level assignments in this source.
    for name, value in _local_capability_constants(tree).items():
        local.setdefault(name, value)
    found = []
    retired_patterns = {
        alias: re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(alias)}(?![A-Za-z0-9_-])")
        for alias in retired
    }
    # joseph_dal.futures_universe reads "daily_bars" as an admitted_inputs key without exporting
    # a constant; exempt only that subscript key in batch_weight_replay.py (aliases still flagged).
    slices = {n.slice for n in ast.walk(tree) if isinstance(n, ast.Subscript)}
    allowed_keys = (
        {id(k) for k in slices if isinstance(k, ast.Constant) and k.value == "daily_bars"}
        if module == "batch_weight_replay.py"
        else set()
    )

    def check_text(value, line):
        if value in retired:
            found.append(f"{module}:{line}: retired capability ID {value!r}")
        elif value in canonical:
            found.append(f"{module}:{line}: raw capability literal {value!r}; use a DAL export")
        for alias, pattern in retired_patterns.items():
            if alias != value and pattern.search(value):
                found.append(f"{module}:{line}: retired capability ID {alias!r} in string constant")

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in allowed_keys:
                check_text(node.value, node.lineno)
        elif isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    check_text(part.value, node.lineno)
        if isinstance(node, (ast.Set, ast.List, ast.Tuple, ast.Dict)):
            refs = _collection_capability_refs(node, local, module_refs, exports, values, known)
            if len(refs) >= 2:
                found.append(
                    f"{module}:{node.lineno}: parallel capability collection {sorted(set(refs))!r}"
                )
    return found


def _routing_violations(source, module, constants=frozenset()):
    fields = {"clock", "capability", "capability_id", "source", "source_id"}
    effects = {
        "route",
        "timing",
        "sizing",
        "sizer",
        "size",
        "fill",
        "funded",
        "cash",
        "replay",
        "order",
        "target",
        "engine",
        "execution",
        "execute",
        "submit",
        "dispatch",
        "trade",
        "policy",
        "mode",
    }
    tree = ast.parse(source)
    canonical, retired = _dal_capability_vocabulary()
    known = canonical | retired
    values = _capability_constant_values()
    exports = _production_module_exports()
    local = _local_capability_constants(tree)
    _, module_refs = _scan_imports(tree, values, known, exports)
    capability_names = set(local) | set(constants) | set(values)

    def field(node, aliases=frozenset()):
        if isinstance(node, ast.Name):
            return node.id in fields or node.id in aliases
        if isinstance(node, ast.Attribute):
            return node.attr in fields
        if isinstance(node, ast.Subscript):
            return isinstance(node.slice, ast.Constant) and node.slice.value in fields
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in fields
        )

    def literal(node):
        if isinstance(node, ast.Constant):
            return isinstance(node.value, str)
        if isinstance(node, ast.Name):
            return node.id in capability_names
        if isinstance(node, ast.Attribute):
            return (
                _resolve_capability_expr(node, local, module_refs, exports, values, known)
                is not None
                or node.attr in capability_names
            )
        return isinstance(node, (ast.Tuple, ast.List, ast.Set)) and any(
            literal(item) for item in node.elts
        )

    def routes(statements, void=False):
        for statement in statements:
            for node in ast.walk(statement):
                if (
                    not void
                    and isinstance(node, ast.Return)
                    and (
                        node.value is None
                        or isinstance(node.value, ast.Constant)
                        and (node.value.value is None or isinstance(node.value.value, (str, bool)))
                    )
                ):
                    return True
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func).lower()
                    if name.endswith("_events") and not any(
                        effect in name for effect in effects - {"execution"}
                    ):
                        continue
                    if any(effect in name for effect in effects):
                        return True
                elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    name = " ".join(ast.unparse(target).lower() for target in targets)
                    if any(effect in name for effect in effects):
                        return True
        return False

    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.If, ast.IfExp)):
            continue
        branches = (
            [node.body, node.orelse] if isinstance(node, ast.IfExp) else [*node.body, *node.orelse]
        )
        enclosing = node
        while enclosing in parents and not isinstance(
            enclosing, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            enclosing = parents[enclosing]
        void = isinstance(enclosing, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            isinstance(enclosing.returns, ast.Constant) and enclosing.returns.value is None
        )
        aliases = set()
        for statement in ast.walk(enclosing):
            if isinstance(statement, ast.Assign) and field(statement.value, aliases):
                aliases.update(
                    target.id for target in statement.targets if isinstance(target, ast.Name)
                )
        affected = {
            target.id
            for branch in branches
            for statement in ast.walk(branch)
            if isinstance(statement, ast.Assign)
            for target in statement.targets
            if isinstance(target, ast.Name)
        }
        callback_candidates = {
            target.id
            for branch in branches
            for statement in ast.walk(branch)
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, (ast.Name, ast.Attribute, ast.Lambda))
            for target in statement.targets
            if isinstance(target, ast.Name)
        }
        call_result_candidates = {
            target.id
            for branch in branches
            for statement in ast.walk(branch)
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Call)
            and not ast.unparse(statement.value.func).endswith("_events")
            for target in statement.targets
            if isinstance(target, ast.Name) and target.id not in fields
        }
        feeds_route = any(
            isinstance(statement.func, ast.Name)
            and statement.func.id in affected
            or any(
                isinstance(argument, ast.Name) and argument.id in callback_candidates
                for argument in (
                    *statement.args,
                    *(keyword.value for keyword in statement.keywords),
                )
            )
            or statement.lineno > node.end_lineno
            and any(
                isinstance(argument, ast.Name) and argument.id in call_result_candidates
                for argument in (
                    *statement.args,
                    *(keyword.value for keyword in statement.keywords),
                )
            )
            or routes([statement], void)
            and any(
                isinstance(item, ast.Name) and item.id in affected for item in ast.walk(statement)
            )
            for statement in ast.walk(enclosing)
            if isinstance(statement, ast.Call)
        )
        scalar_choice = isinstance(node, ast.IfExp) and any(
            isinstance(branch, ast.Constant) for branch in branches
        )
        if not routes(branches, void) and not feeds_route and not scalar_choice:
            continue
        for compare in (n for n in ast.walk(node.test) if isinstance(n, ast.Compare)):
            operands = [compare.left, *compare.comparators]
            if any(field(value, aliases) for value in operands) and any(
                literal(value) for value in operands
            ):
                found.append(
                    f"{module}:{compare.lineno}: capability/source literal selects routing behavior"
                )
    return found


def test_routing_rejects_capability_and_source_literal_comparisons():
    canonical, retired = _dal_capability_vocabulary()
    assert {"contract-catalog", "contract-day", "daily_bars", "trading_calendar"} <= retired
    assert {"spot-bar", "future-bar", "future-contract-catalog"} <= canonical
    if hasattr(joseph_dal, "RETIRED_CAPABILITY_IDS"):
        assert joseph_dal.RETIRED_CAPABILITY_IDS <= retired
        assert {
            "futures_bars",
            "research-decision-clock",
            "research-futures-day",
        } <= retired

    assert _routing_violations('if capability == "planted":\n    route()\n', "planted.py") == [
        "planted.py:1: capability/source literal selects routing behavior"
    ]
    routing_positives = [
        'if clock == "planted":\n    route()\n',
        'if clock == "planted":\n    route_events()\n',
        'if capability == "planted":\n    sizing = 1\n',
        'if clock == "planted":\n    size = 1\n',
        'def choose(clock):\n    if clock == "planted":\n        return True\n',
        'mode = "close" if clock == "planted" else "open"\n',
        'if source == "planted":\n    return_value = replay()\n',
        'if getattr(strategy, "clock") == "planted":\n    return None\n',
        'tick = strategy.clock\nif tick == "planted":\n    chosen = True\nreplay(chosen)\n',
        'if clock == "planted":\n    chosen = fast\nelse:\n    chosen = slow\nchosen()\n',
        'if clock == "planted":\n    chosen = fast\nelse:\n    chosen = slow\nhelper(chosen)\n',
        (
            'if clock == "contract-day":\n    callback = make_next_close_sizer()\n'
            "else:\n    callback = make_next_open_sizer()\nhelper(callback)\n"
        ),
        (
            'if clock == "contract-day":\n    callback = factory_a()\n'
            "else:\n    callback = factory_b()\nhelper(callback)\n"
        ),
        (
            'callback = default\nif clock == "contract-day":\n'
            "    callback = factory_a()\nhelper(callback=callback)\n"
        ),
        "from joseph_dal import FUTURE_BAR\nif capability == FUTURE_BAR:\n    route()\n",
        (
            "from joseph_mini.weights import CONTRACT_DAY\n"
            "if capability == CONTRACT_DAY:\n    route()\n"
        ),
        (
            "from joseph_mini.weights import CONTRACT_BARS\n"
            "ALIAS = CONTRACT_BARS\n"
            "if capability == ALIAS:\n    route()\n"
        ),
        (
            "from joseph_mini import capabilities as caps\n"
            "if capability == caps.FUTURE_BAR:\n    route()\n"
        ),
    ]
    for source in routing_positives:
        assert _routing_violations(source, "planted.py"), source
    assert _routing_violations("if capability == NATIVE:\n    route()\n", "planted.py", {"NATIVE"})
    for source in (
        'if capability == "catalog":\n    raise ValueError()\n',
        'if capability == "catalog":\n    validate(capability, rows)\n',
        'if capability == "catalog":\n    admit_rows()\n',
        (
            "from joseph_dal import FUTURE_BAR\n"
            "if capability == FUTURE_BAR:\n"
            "    validate(capability, rows)\n"
        ),
        (
            "from joseph_mini.weights import CONTRACT_DAY\n"
            "if capability == CONTRACT_DAY:\n"
            "    validate(capability, rows)\n"
        ),
        "from joseph_mini.capabilities import SPOT_BAR\nsources = {SPOT_BAR: ['fixture']}\n",
    ):
        assert not _routing_violations(source, "planted.py"), source

    # Vocabulary self-tests: raw, retired and nested/parallel capability collections fail
    # with module and line, while DAL-exported domain references pass.
    cases = [
        (
            'if capability == "future-bar":\n    route()\n',
            "raw capability literal",
        ),
        (
            'message = "retired contract-catalog alias"\n',
            "retired capability ID",
        ),
        (
            'ALIAS = "daily_bars"\n',
            "retired capability ID",
        ),
        (
            'mode: Literal["daily_bars"]\n',
            "retired capability ID",
        ),
        (
            "from joseph_dal import SPOT_BAR, FUTURE_BAR\nIDS = (SPOT_BAR, FUTURE_BAR)\n",
            "parallel capability collection",
        ),
        (
            'IDS = frozenset({"spot-bar", "future-bar"})\n',
            "parallel capability collection",
        ),
        (
            (
                "from joseph_mini.weights import CONTRACT_DAY, CONTRACT_BARS\n"
                "IDS = [CONTRACT_DAY, (CONTRACT_BARS,)]\n"
            ),
            "parallel capability collection",
        ),
        (
            (
                "from joseph_dal import SPOT_BAR, FUTURE_BAR\n"
                "IDS = {'a': [SPOT_BAR], 'b': (FUTURE_BAR,)}\n"
            ),
            "parallel capability collection",
        ),
        (
            (
                "from joseph_dal import SPOT_BAR, FUTURE_BAR\n"
                "DAY = FUTURE_BAR\nIDS = [[DAY], [SPOT_BAR]]\n"
            ),
            "parallel capability collection",
        ),
        (
            (
                "from joseph_mini import capabilities as caps\n"
                "IDS = (caps.SPOT_BAR, caps.FUTURE_BAR)\n"
            ),
            "parallel capability collection",
        ),
    ]
    if hasattr(joseph_dal, "RETIRED_CAPABILITY_IDS"):
        for retired_id in sorted(joseph_dal.RETIRED_CAPABILITY_IDS):
            cases.append((f"ALIAS = {retired_id!r}\n", "retired capability ID"))
    for source, expected in cases:
        violations = _vocabulary_violations(source, "planted.py")
        assert violations
        assert any("planted.py:" in v and expected in v for v in violations), (source, violations)
    assert not _vocabulary_violations(
        "from joseph_dal import FUTURE_BAR, SPOT_BAR\n"
        "if capability == FUTURE_BAR:\n"
        "    validate(capability, rows)\n"
        "sources = {SPOT_BAR: ['fixture']}\n",
        "planted.py",
    )

    root = Path(__file__).resolve().parents[1] / "src" / "joseph_mini"
    paths = sorted(root.rglob("*.py"))
    found = {
        str(path.relative_to(root)): [
            *_vocabulary_violations(path.read_text(encoding="utf-8"), str(path.relative_to(root))),
            *_routing_violations(path.read_text(encoding="utf-8"), str(path.relative_to(root))),
        ]
        for path in paths
    }
    found = {name: hits for name, hits in found.items() if hits}
    assert not found, found
    for path in paths:
        source = path.read_text(encoding="utf-8")
        module = str(path.relative_to(root))
        planted = source + '\nif clock == "planted":\n    route()\n'
        assert _routing_violations(planted, module), path
        planted_retired = source + '\nALIAS = "contract-catalog"\n'
        assert _vocabulary_violations(planted_retired, module), path


def test_renamed_daily_clock_keeps_next_open_execution(tmp_path, monkeypatch):
    tables = run_daily_batch(tmp_path, monkeypatch, clock_capability="renamed_daily")
    fills = tables["fills"].to_pylist()
    assert [(r["timestamp"], r["fill_price"]) for r in fills] == [
        ("2025-01-03T09:30:00", 3000.0),
        ("2025-01-06T09:30:00", 3000.0),
    ]


def test_renamed_intraday_clock_keeps_next_open_execution(tmp_path, monkeypatch):
    """Existing-behavior characterization for a renamed intraday clock."""
    from test_batch_weights import _decision_rows, run

    class RenamedIntraday(WeightStub):
        clock = "intraday_ticks"
        decision_timing = "next_open"

        def demands(self, start, end):
            return [
                CoverageCell(self.clock, day, product)
                for day in self.sessions
                for product in self.products
            ]

    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import weight_stub

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", RenamedIntraday)
    declaration = CapabilityDeclaration(
        capability_id="intraday_ticks", schema_version="1", source="fixture", history_mode="by_date"
    )
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (*batch_fixture.FixtureProvider.capabilities, declaration),
    )
    data = rows()
    data["intraday_ticks"] = data.pop("example-bars")
    sources = {
        cap: ["fixture"] for cap in (*CAPABILITIES, "intraday_ticks") if cap != "example-bars"
    }
    result = run(tmp_path, build(data, sources=sources))
    assert _decision_rows(result, "2025-01-02#0")[3][0]["timestamp"].endswith("15:00:00")


def test_renamed_native_daily_row_clock_keeps_next_open_execution(tmp_path, monkeypatch):
    tables = run_daily_batch(
        tmp_path, monkeypatch, clock_capability="native_daily", native_row=True
    )
    assert [(row["timestamp"], row["fill_price"]) for row in tables["fills"].to_pylist()] == [
        ("2025-01-03T09:30:00", 3000.0),
        ("2025-01-06T09:30:00", 3000.0),
    ]


@pytest.mark.parametrize(
    "clock", ["futures_bars", "research-decision-clock", "research-futures-day"]
)
def test_retired_clock_fails_before_market_admission(tmp_path, monkeypatch, clock):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match=f"retired.*{clock}"):
        run_daily_batch(tmp_path, monkeypatch, clock_capability=clock)
    assert not (tmp_path / "out").exists()


def test_retired_futures_bars_demand_fails_before_market_admission(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    original = DailyStrategy.demands

    def demands(self, start, end):
        return [
            *original(self, start, end),
            CoverageCell("futures_bars", self.sessions[0], self.primary_instrument),
        ]

    monkeypatch.setattr(DailyStrategy, "demands", demands)
    with pytest.raises(BatchError, match=r"retired.*futures_bars"):
        run_daily_batch(tmp_path, monkeypatch, clock_capability="daily_ticks")
    assert not (tmp_path / "out").exists()


def test_native_mapping_rejects_undeclared_extra_selector_before_recording():
    from types import SimpleNamespace

    from joseph_mini.daily_futures import selection_day_decisions
    from joseph_mini.weights import WeightDecision

    previous, day = date(2025, 1, 2), date(2025, 1, 3)
    cutoff = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    replay = SimpleNamespace(_selector_snapshots={}, _daily_snapshots={})
    strategy = SimpleNamespace(
        products=("SHFE.ag",),
        universe=("SHFE.ag%1",),
        selector_evidence={
            "SHFE.ag%1": {
                "selector": "SHFE.ag%1",
                "product": "SHFE.ag",
                "physical_symbol": "SHFE.ag2502",
            },
            "SHFE.au%1": {
                "selector": "SHFE.au%1",
                "product": "SHFE.au",
                "physical_symbol": "SHFE.au2502",
            },
        },
    )
    decision = WeightDecision(cutoff, (), ({"selector": "SHFE.ag%1"},))
    snapshots = {}
    with pytest.raises(ValueError, match=r"SHFE\.au%1"):
        selection_day_decisions(
            day, (previous, day), cutoff, strategy, replay, ([decision], {}), set(), snapshots
        )
    assert not snapshots and not replay._daily_snapshots


def test_dal_registry_retired_ids_absent_from_production():
    from pathlib import Path

    canonical, retired = _dal_capability_vocabulary()
    assert canonical and {"contract-catalog", "daily_bars", "trading_calendar"} <= retired
    if hasattr(joseph_dal, "RETIRED_CAPABILITY_IDS"):
        assert joseph_dal.RETIRED_CAPABILITY_IDS <= retired
    root = Path(__file__).resolve().parents[1] / "src" / "joseph_mini"
    hits = {}
    for path in sorted(root.rglob("*.py")):
        module = str(path.relative_to(root))
        violations = _vocabulary_violations(path.read_text(encoding="utf-8"), module)
        if violations:
            hits[module] = violations
    assert not hits, hits


@pytest.mark.parametrize("kind", ["fixed", "dynamic"])
def test_execution_capability_changes_only_decoder_not_open_points(monkeypatch, tmp_path, kind):
    from types import SimpleNamespace

    from joseph_mini import batch, daily_futures
    from joseph_mini.weights import CONTRACT_DAY

    day = date(2025, 1, 6)
    symbol = "SHFE.ag2502"
    timestamp = datetime.fromisoformat("2025-01-06T01:30:00+00:00")
    daily = {
        "day": day.isoformat(),
        "symbol": symbol,
        "timestamp": timestamp.isoformat(),
        "close": 100.0,
        "volume": 50.0,
        "extra": {},
    }
    opening = {
        "day": day.isoformat(),
        "symbol": symbol,
        "timestamp": timestamp.isoformat(),
        "open": 101.0,
        "volume": 30.0,
    }
    decoded = []
    seen = []

    def contract_events(admitted, cells):
        decoded.append("contract")
        yield timestamp, dict(daily)

    def weight_events(inputs, capability, cells):
        decoded.append(capability)
        yield timestamp, dict(opening if capability == daily_futures.OPEN_CAPABILITY else daily)

    def admitted_events(capability, admitted, cells):
        decoded.append(admitted)
        yield timestamp, dict(opening if admitted == daily_futures.OPEN_CAPABILITY else daily)

    def points(session, instrument, rows, opens):
        seen.append((session, instrument, rows, opens))
        return [
            {"symbol": instrument, "timestamp": timestamp.isoformat(), "open": opens[0][1]["open"]}
        ]

    monkeypatch.setattr(daily_futures, "contract_day_execution_events", contract_events)
    monkeypatch.setattr(daily_futures, "execution_points", points)
    monkeypatch.setattr(batch, "_weight_events", weight_events)
    monkeypatch.setattr(batch, "_merged_events", admitted_events)

    class State:
        @staticmethod
        def admit_cached(capability, cells, **kwargs):
            return "fixture", capability

    monkeypatch.setattr(batch, "_read_provenance", lambda *args: {})
    outputs = []
    for clock in (CONTRACT_DAY, "renamed_daily"):
        if kind == "fixed":
            inputs = SimpleNamespace(cells={}, windows={}, admitted={CONTRACT_DAY: CONTRACT_DAY})
            outputs.append(daily_futures.fixed_execution_points(inputs, day, symbol, False, clock))
        else:
            config = SimpleNamespace(dal=SimpleNamespace(revisions={}))
            outputs.append(
                daily_futures.dynamic_execution_points(
                    day,
                    {symbol},
                    config,
                    {},
                    State(),
                    tmp_path,
                    None,
                    {},
                    tmp_path,
                    [],
                    daily_close=False,
                    contract_day=False,
                    clock=clock,
                )
            )
    assert (
        outputs[0]
        == outputs[1]
        == [(timestamp, {"symbol": symbol, "timestamp": timestamp.isoformat(), "open": 101.0})]
    )
    assert seen[0] == seen[1]
    assert "contract" in decoded and "renamed_daily" in decoded


@pytest.mark.parametrize("kind", ["fixed", "dynamic"])
def test_declared_next_close_keeps_contract_day_decoding_for_any_clock(monkeypatch, tmp_path, kind):
    from types import SimpleNamespace

    from joseph_mini import batch, daily_futures
    from joseph_mini.weights import CONTRACT_DAY

    day = date(2025, 1, 6)
    symbol = "SHFE.ag2502"
    stamp = datetime.fromisoformat("2025-01-06T07:00:00+00:00")
    row = {
        "symbol": symbol,
        "timestamp": stamp.isoformat(),
        "close": 100.0,
        "volume": 50.0,
        "extra": {},
    }
    calls = []

    def contract_events(admitted, cells):
        calls.append("contract")
        yield stamp, dict(row)

    def reject_open(*args, **kwargs):
        pytest.fail("next-close must not select the next-open decoder")

    monkeypatch.setattr(daily_futures, "contract_day_execution_events", contract_events)
    monkeypatch.setattr(daily_futures, "execution_points", reject_open)

    class State:
        @staticmethod
        def admit_cached(capability, cells, **kwargs):
            return "fixture", capability

    monkeypatch.setattr(batch, "_read_provenance", lambda *args: {})
    cell = CoverageCell(CONTRACT_DAY, day, symbol)
    outputs = []
    for clock in (CONTRACT_DAY, "renamed_daily"):
        if kind == "fixed":
            inputs = SimpleNamespace(
                cells={CONTRACT_DAY: {cell}}, windows={}, admitted={CONTRACT_DAY: CONTRACT_DAY}
            )
            outputs.append(daily_futures.fixed_execution_points(inputs, day, symbol, True, clock))
        else:
            config = SimpleNamespace(dal=SimpleNamespace(revisions={}))
            outputs.append(
                daily_futures.dynamic_execution_points(
                    day,
                    {symbol},
                    config,
                    {},
                    State(),
                    tmp_path,
                    None,
                    {},
                    tmp_path,
                    [],
                    daily_close=True,
                    contract_day=True,
                    clock=clock,
                )
            )
    assert outputs[0] == outputs[1]
    assert outputs[0][0][0] == stamp and outputs[0][0][1]["close"] == 100.0
    assert outputs[0][0][1]["_point_observation"] is True
    assert calls == ["contract", "contract"]


def read_history_row(monkeypatch, tmp_path, row):
    from types import SimpleNamespace

    from joseph_mini import batch
    from joseph_mini.daily_futures import selection_history

    previous, current = date(2025, 1, 2), date(2025, 1, 3)
    cutoff = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    snapshot = SimpleNamespace(
        selector="CFFEX.IF%1", contract="CFFEX.IF2503", cutoff=cutoff, reason=None
    )
    inputs = SimpleNamespace(strategy_cells={})
    config = SimpleNamespace(dal=SimpleNamespace(revisions={}))

    def events(*args):
        yield datetime.fromisoformat(row["timestamp"]), row

    state = SimpleNamespace(admit_cached=lambda *args, **kwargs: ("fixture", object()))
    monkeypatch.setattr(batch, "_merged_events", events)
    monkeypatch.setattr(batch, "_read_provenance", lambda *args: {})
    return selection_history(
        current,
        (previous, current),
        1,
        inputs,
        lambda *args: None,
        {current: (snapshot,)},
        {},
        config,
        {},
        state,
        tmp_path,
        tmp_path,
        {},
        tmp_path,
        [],
        clock="daily-signal",
    )[-1]


@pytest.mark.parametrize("late_field", ["row", "close", "missing"])
def test_selection_history_requires_visible_row_and_close(monkeypatch, tmp_path, late_field):
    row = {
        "day": "2025-01-03",
        "subject": "CFFEX.IF2503",
        "timestamp": "2025-01-03T07:00:00+00:00",
        "known_at": "2025-01-03T07:00:00+00:00",
        "close": 2990.0,
    }
    if late_field == "row":
        row["known_at"] = "2025-01-03T07:01:00+00:00"
    elif late_field == "close":
        row["availability"] = {"close": "2025-01-03T07:01:00+00:00"}
    else:
        del row["known_at"]
    result = read_history_row(monkeypatch, tmp_path, row)
    assert result["reason"] == "daily close unavailable at cutoff"
    assert result["close"] is None and result["close_known_at"] is None


def test_selection_history_uses_actual_close_publication_clock(monkeypatch, tmp_path):
    row = {
        "day": "2025-01-03",
        "subject": "CFFEX.IF2503",
        "timestamp": "2025-01-03T07:00:00+00:00",
        "known_at": "2025-01-03T06:50:00+00:00",
        "availability": {"close": "2025-01-03T06:55:00+00:00"},
        "close": 2990.0,
    }
    result = read_history_row(monkeypatch, tmp_path, row)
    assert result["close"] == 2990.0
    assert result["close_known_at"] == datetime.fromisoformat("2025-01-03T06:55:00+00:00")


def test_daily_bar_does_not_invent_known_at():
    from joseph_mini.daily_futures import _daily_bar_row

    day = date(2025, 1, 6)
    end = datetime.fromisoformat("2025-01-06T07:00:00+00:00")
    cell = CoverageCell("daily_ticks", day, "CFFEX.IF2502")
    bar = Bar(
        symbol=cell.symbol,
        exchange="CFFEX",
        start=datetime.fromisoformat("2025-01-06T01:30:00+00:00"),
        end=end,
        open=100,
        high=110,
        low=90,
        close=105,
        volume=500,
    )
    assert "known_at" not in _daily_bar_row(bar, end, cell)
    evidenced = bar.model_copy(update={"extra": {"known_at": "2025-01-06T06:55:00+00:00"}})
    row = _daily_bar_row(evidenced, end, cell)
    assert row["known_at"] == "2025-01-06T06:55:00+00:00"
