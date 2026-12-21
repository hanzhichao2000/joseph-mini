"""Native daily decision clocks use admitted physical-contract cells."""

from datetime import date, datetime, timedelta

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
        "known_at": stamp.isoformat(),
        "start": "2025-01-03T01:00:00+00:00",
        "open": 10,
        "high": 13,
        "low": 9,
        "close": 12,
        "volume": 100,
        "open_interest": 250,
        "extra": {},
    }


@pytest.mark.parametrize(("demand_contract", "expected_close"), [(False, 11.0), (True, 22.0)])
def test_fixed_next_close_uses_demanded_execution_stream(
    monkeypatch, demand_contract, expected_close
):
    from types import SimpleNamespace

    from joseph_mini.daily_futures import CAPABILITY, fixed_execution_points
    from joseph_mini.weights import CONTRACT_DAY

    day = date(2025, 1, 3)
    symbol = "SHFE.ag2502"
    stamp = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    cells = {CAPABILITY: {CoverageCell(CAPABILITY, day, symbol)}}
    if demand_contract:
        cells[CONTRACT_DAY] = {CoverageCell(CONTRACT_DAY, day, symbol)}
    inputs = SimpleNamespace(cells=cells, admitted={CONTRACT_DAY: object()}, windows={})

    def row(close):
        return {"symbol": symbol, "timestamp": stamp.isoformat(), "close": close, "extra": {}}

    def stream(close):
        yield stamp, row(close)

    monkeypatch.setattr("joseph_mini.batch._weight_events", lambda *args: stream(11.0))
    monkeypatch.setattr(
        "joseph_mini.daily_futures.contract_day_execution_events", lambda *args: stream(22.0)
    )
    ((_, point),) = fixed_execution_points(inputs, day, symbol, daily_close=True)
    assert point["close"] == expected_close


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
    from joseph_mini.daily_futures import CAPABILITY, OPEN_CAPABILITY, plan_execution_inputs
    from joseph_mini.weights import CONTRACT_DAY

    capability = CONTRACT_DAY if timing == "next_close" else CAPABILITY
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
        dal=SimpleNamespace(sources={CAPABILITY: ["fixture"], OPEN_CAPABILITY: ["fixture"]}),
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
    from joseph_mini.daily_futures import CAPABILITY, OPEN_CAPABILITY, plan_execution_inputs
    from joseph_mini.weights import CONTRACT_DAY

    capability = CONTRACT_DAY if timing == "next_close" else CAPABILITY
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
    from joseph_mini.daily_futures import CAPABILITY, OPEN_CAPABILITY, plan_execution_inputs

    strategy = SimpleNamespace(
        primary_instrument="SHFE.ag2502", additional_instruments=(), decision_timing=timing
    )
    config = SimpleNamespace(
        gateway=DEFAULT_BAR_GATEWAY,
        trading_gateway=SimpleNamespace(params={"participation": 1.0}),
        dal=SimpleNamespace(sources={CAPABILITY: ["fixture"], OPEN_CAPABILITY: ["fixture"]}),
    )
    with pytest.raises(BatchError, match=r"SHFE\.ag2502.*SHFE\.ag"):
        plan_execution_inputs(config, strategy, ("CFFEX.IF",), (date(2025, 1, 2),), False, {})


class DailyStrategy(WeightStub):
    clock = "futures_bars"
    decision_timing = "next_open"

    def demands(self, start, end):
        cells = [CoverageCell(self.clock, day, self.primary_instrument) for day in self.sessions]
        if self.decision_timing == "next_close":
            cells.extend(
                CoverageCell("contract-day", day, self.primary_instrument) for day in self.sessions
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
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture
    import weight_stub

    original = batch_fixture.FixtureProvider.iter_events

    def events(revision, capability):
        for cell, stamp, row in original(revision, capability):
            if capability == "futures_bars":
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
                    extra=row.get("extra", {}),
                )
            if late and capability == "futures_open":
                stamp += timedelta(minutes=1)
            yield cell, stamp, row

    monkeypatch.setattr(batch_fixture.FixtureProvider, "iter_events", staticmethod(events))
    declaration = CapabilityDeclaration(
        capability_id="futures_bars", schema_version="1", source="fixture", history_mode="by_date"
    )
    monkeypatch.setattr(
        batch_fixture.FixtureProvider,
        "capabilities",
        (
            *batch_fixture.FixtureProvider.capabilities,
            declaration,
            CapabilityDeclaration(
                capability_id="futures_open",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    monkeypatch.setattr(DailyStrategy, "decision_timing", timing)
    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", DailyStrategy)
    data = rows()
    data["futures_bars"] = [
        {
            "day": day,
            "subject": "CFFEX.IF2502",
            "timestamp": shanghai(day, "15:00"),
            "start": shanghai(day, "09:30"),
        }
        for day in ("2025-01-02", "2025-01-03", "2025-01-06")
    ]
    if alter:
        data["futures_bars"][1].update(high=3200, close=3100, volume=99999)
    if bar_changes:
        data["futures_bars"][1].update(bar_changes)
    data.pop("contract-bars-5m")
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
        r
        for r in data["contract-day"]
        if r["day"] == "2025-01-03" and r["symbol"] == "CFFEX.IF2502"
    )
    extra = deepcopy(previous)
    extra.update(
        day="2025-01-06",
        timestamp=shanghai("2025-01-06", "15:00"),
        known_at=shanghai("2025-01-06", "09:00"),
    )
    extra["availability"] = {key: shanghai("2025-01-06", "09:00") for key in extra["availability"]}
    data["contract-day"].append(extra)
    if timing == "next_close":
        for bar in data["futures_bars"]:
            source = next(
                row
                for row in data["contract-day"]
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
                data["contract-day"].append(physical)
    data["trading_calendar"].extend(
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
        for cap in (*CAPABILITIES, "futures_bars", "futures_open")
        if cap != "contract-bars-5m"
    }
    if timing == "next_close":
        data.pop("futures_open")
        sources.pop("futures_open")
    config = build(
        data,
        sources=sources,
        weight=weight,
        weights_by_day={"2025-01-03": 0.0 if exit else weight, "2025-01-06": 0.0},
    )
    import yaml

    cfg = yaml.safe_load(config.read_text())
    cfg["accounts"][0]["fractional_diagnostic"] = False
    cfg["trading_gateway"] = {
        "klass": gateway,
        "params": {"participation": participation, "post_close_time": "15:00"},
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


def test_final_position_without_closing_liquidity_is_rejected(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match="replay failed"):
        run_daily_batch(tmp_path, monkeypatch, exit=False)


@pytest.mark.parametrize(
    "symbol, exchange, start",
    [
        ("CFFEX.IF2502", "CFFEX", "2025-01-06T01:30:00+00:00"),
        ("SHFE.ag2502", "SHFE", "2025-01-03T13:00:00+00:00"),
    ],
)
def test_daily_row_is_not_visible_before_its_end(monkeypatch, symbol, exchange, start):
    from datetime import UTC, timedelta
    from types import SimpleNamespace

    from joseph_mini.as_of import _visible_row
    from joseph_mini.daily_futures import _cell_events

    day = date(2025, 1, 6)
    start = datetime.fromisoformat(start)
    end = datetime(2025, 1, 6, 7, tzinfo=UTC)
    cell = CoverageCell("futures_bars", day, symbol)
    native = Bar(
        symbol=cell.symbol,
        exchange=exchange,
        start=start,
        end=end,
        open=100,
        high=110,
        low=90,
        close=105,
        volume=500,
    )

    class Stream:
        consumed = False

        def peek(self):
            return None if self.consumed else end

        def next(self):
            self.consumed = True
            return native

        def close(self):
            pass

    monkeypatch.setattr("joseph_mini.daily_futures.open_stream", lambda *_: Stream())
    _, row = next(_cell_events(SimpleNamespace(revision=None, provider=None), cell))
    assert _visible_row(row, end - timedelta(microseconds=1), False) is None
    assert _visible_row(row, end, False)["volume"] == 500


@pytest.mark.parametrize(
    "bad",
    [
        "symbol",
        "venue",
        "frequency",
        "clock",
        "missing",
        "duplicate",
        "wrong_day",
        "wrong_start",
        "local_midnight",
    ],
)
def test_daily_stream_rejects_invalid_admitted_payload(monkeypatch, bad):
    from datetime import UTC
    from types import SimpleNamespace

    from joseph_mini.daily_futures import _cell_events

    cell = CoverageCell("futures_bars", date(2025, 1, 2), "CFFEX.IF2502")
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

    class Stream:
        count = 0

        def peek(self):
            if bad == "missing" or (self.count and bad != "duplicate"):
                return None
            return start if bad == "clock" else end

        def next(self):
            self.count += 1
            return bar

        def close(self):
            pass

    monkeypatch.setattr("joseph_mini.daily_futures.open_stream", lambda *_: Stream())
    with pytest.raises(ValueError):
        list(_cell_events(SimpleNamespace(revision=None, provider=None), cell))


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
    tables = run_daily_batch(tmp_path, monkeypatch, timing="next_close", exit=False)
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

    def admit(config, capability, cells, *args, **kwargs):
        (cell,) = cells
        admitted.append((capability, cell.symbol))
        return "fixture", cell

    def events(capability, cell, cells):
        yield (
            stamp,
            {
                "symbol": cell.symbol,
                "timestamp": stamp.isoformat(),
                "volume": 0 if cell.symbol.endswith("2502") else 42,
                "extra": {"visibility_assumption": "2025-01-06T09:00:00+00:00"},
            },
        )

    monkeypatch.setattr(batch, "_admit_cached", admit)
    monkeypatch.setattr(batch, "_merged_events", events)
    monkeypatch.setattr(batch, "_read_provenance", lambda *args: {})
    config = SimpleNamespace(dal=SimpleNamespace(revisions={}))
    points = dynamic_execution_points(
        day, symbols, config, {}, {}, tmp_path, None, {}, tmp_path, [], daily_close=True
    )
    assert admitted == [("futures_bars", symbol) for symbol in sorted(symbols)]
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


def test_research_window_recomputes_visible_physical_selection():
    from copy import deepcopy
    from datetime import UTC

    from joseph_mini.daily_futures import research_window, verify_research_evidence

    day = date(2025, 1, 6)
    stamp = "2025-01-06T09:00:00+00:00"
    bars = [
        {
            "symbol": symbol,
            "day": day.isoformat(),
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100,
            "volume": 10,
            "amount": 100,
            "open_interest": interest,
            "known_at": stamp,
            "source_digest": "b" * 64,
        }
        for symbol, interest in (("SHFE.ag2502", 10), ("SHFE.ag2503", 20))
    ]
    raw = {
        "product": "SHFE.ag",
        "day": day.isoformat(),
        "cutoff": stamp,
        "roster": [
            {"symbol": item["symbol"], "listed": "2024-01-01", "expiry": "2025-03-31"}
            for item in bars
        ],
        "roster_known_at": stamp,
        "roster_digest": "a" * 64,
        "bars": bars,
        "mapping": {
            "products": {item["symbol"]: "SHFE.ag" for item in bars},
            "known_at": stamp,
            "source_digest": "c" * 64,
        },
    }
    row = {
        "day": day.isoformat(),
        "subject": "SHFE.ag",
        "timestamp": stamp,
        "known_at": stamp,
        "market_day": raw,
    }
    args = {
        "product": "SHFE.ag",
        "sessions": (day,),
        "as_of": datetime(2025, 1, 6, 10, tzinfo=UTC),
        "rows": [row],
        "rank": 1,
        "rule": "ratio",
        "open_interest_min_days": 15,
    }
    assert research_window(**args).physical_bar.symbol == "SHFE.ag2503"
    with pytest.raises(ValueError, match="duplicate"):
        research_window(**{**args, "rows": [row, row]})
    late = deepcopy(row)
    late["market_day"]["bars"][1]["known_at"] = "2025-01-06T11:00:00+00:00"
    with pytest.raises(ValueError, match="late"):
        research_window(**{**args, "rows": [late]})
    with pytest.raises(ValueError, match="missing_session"):
        research_window(**{**args, "rows": []})
    evidence = {
        "selector": "SHFE.ag%1",
        "product": "SHFE.ag",
        "rank": 1,
        "rule": "ratio",
        "open_interest_min_days": 15,
        "sessions": [day.isoformat()],
        "raw_symbol": "SHFE.ag2503",
        "physical_symbol": "SHFE.ag2503",
        "available_after": stamp,
        "listing_source_sha256": "d" * 64,
        "sources": {
            day.isoformat(): {
                "roster": "a" * 64,
                "mapping": "c" * 64,
                "bars": {item["symbol"]: "b" * 64 for item in bars},
            }
        },
    }
    maps = {
        "raw_to_canonical": {"SHFE.ag2503": "SHFE.ag2503"},
        "canonical_to_raw": {"SHFE.ag2503": "SHFE.ag2503"},
        "evidence": {"SHFE.ag2503": {"listing_source_sha256": "d" * 64}},
    }
    kwargs = {
        "evidence": evidence,
        "calendar": (day,),
        "as_of": args["as_of"],
        "rows": [row],
        "symbol_maps": maps,
    }
    assert verify_research_evidence(**kwargs) == "SHFE.ag2503"
    wrong = deepcopy(evidence)
    wrong["physical_symbol"] = "SHFE.ag2502"
    with pytest.raises(ValueError, match="does not match"):
        verify_research_evidence(**{**kwargs, "evidence": wrong})
    wrong = deepcopy(evidence)
    wrong["sources"][day.isoformat()]["bars"]["SHFE.ag2503"] = "e" * 64
    with pytest.raises(ValueError, match="does not match"):
        verify_research_evidence(**{**kwargs, "evidence": wrong})
    from types import SimpleNamespace

    from joseph_mini.portfolio import EpisodeSizing
    from joseph_mini.weights import WeightReplay, WeightStrategyError

    replay = WeightReplay(
        ("SHFE.ag",), "Asia/Shanghai", EpisodeSizing(1000), 1000, "fixture", SimpleNamespace()
    )
    binding = {
        "day": day,
        "previous_day": date(2025, 1, 3),
        "cutoff": args["as_of"],
        "calendar": (day,),
        "rows": [row],
        "evidence": {"SHFE.ag%1": wrong},
        "symbol_maps": maps,
    }
    with pytest.raises(WeightStrategyError, match="invalid research selection evidence"):
        replay.prepare_research_snapshots(**binding)
    assert replay._selector_snapshots == {}
    binding["evidence"] = {"SHFE.ag%1": evidence}
    (snapshot,) = replay.prepare_research_snapshots(**binding)
    assert snapshot.contract == "SHFE.ag2503"
    assert replay._selector_snapshots[(day, "SHFE.ag%1")] == snapshot
    replay.builder.lookback_sessions = 1
    binding["calendar"] = (date(2025, 1, 3), day)
    with pytest.raises(WeightStrategyError, match="invalid research snapshot identity"):
        replay.prepare_research_snapshots(**binding)


def test_research_binding_uses_registered_provider_and_pinned_receipts(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from joseph_dal import verify

    from joseph_mini.daily_futures import bind_research_inputs

    day = date(2025, 1, 6)
    cell = CoverageCell("research-futures-day", day, "SHFE.ag")
    other = CoverageCell("research-futures-day", day, "SHFE.au")

    class Provider:
        @staticmethod
        def compatible(revision):
            return revision is not None

        @staticmethod
        def coverage(revision):
            return SimpleNamespace(cells={cell, other})

    class Strategy:
        products = ("SHFE.ag",)
        bound = None

        def bind_research_inputs(self, **kwargs):
            self.bound = kwargs

    decoder = lambda raw: raw
    maps = {"raw_to_canonical": {}}
    module = SimpleNamespace(
        DAL_PROVIDERS={"day": Provider, "contract": Provider},
        decode_market_day=decoder,
        read_symbol_maps=lambda revision: maps,
    )
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={"research-futures-day": ["day"], "contract-day": ["contract"]},
            revisions={"research-futures-day": ["day"], "contract-day": ["contract"]},
        )
    )
    monkeypatch.setattr(verify, "admit_receipt_file", lambda path, name: object())
    providers = {name: SimpleNamespace(provider=Provider) for name in ("day", "contract")}
    strategy = Strategy()
    bind_research_inputs(config, strategy, providers, [module], tmp_path)
    assert strategy.bound == {
        "coverage": frozenset({(day, "SHFE.ag")}),
        "decoder": decoder,
        "symbol_maps": maps,
    }
    config.dal.revisions["research-futures-day"] = []
    from joseph_mini.batch_providers import BatchError

    with pytest.raises(BatchError, match="one pinned"):
        bind_research_inputs(config, strategy, providers, [module], tmp_path)


def test_research_clock_checks_observation_and_next_session():
    from datetime import UTC

    from joseph_mini.daily_futures import validate_research_clock

    friday, monday = date(2022, 3, 4), date(2022, 3, 7)
    stamp = datetime(2022, 3, 4, 10, tzinfo=UTC)
    row = {
        "day": friday.isoformat(),
        "subject": None,
        "timestamp": stamp.isoformat(),
        "known_at": stamp.isoformat(),
        "next_trading_day": monday.isoformat(),
        "is_decision_day": True,
    }
    assert validate_research_clock(friday, (friday, monday), stamp, row) is True
    with pytest.raises(ValueError, match="session calendar"):
        validate_research_clock(friday, (friday, date(2022, 3, 8)), stamp, row)
    unknown = {**row, "next_trading_day": None, "is_decision_day": None}
    assert validate_research_clock(friday, (friday,), stamp, unknown) is None
    with pytest.raises(ValueError, match="no next session"):
        validate_research_clock(friday, (friday,), stamp, {**unknown, "is_decision_day": True})


def test_research_plan_requires_local_opt_in_gateway_and_bar_source():
    from types import SimpleNamespace

    from joseph_mini.batch_providers import BatchError
    from joseph_mini.daily_futures import plan_research_inputs

    gateway = SimpleNamespace(params={"participation": 1, "post_close_time": "15:00"})
    config = SimpleNamespace(
        gateway="NaiveBarGateway", trading_gateway=gateway, dal=SimpleNamespace(sources={})
    )
    strategy = SimpleNamespace(timezone="Asia/Shanghai")
    with pytest.raises(BatchError, match="gateway and bars"):
        plan_research_inputs(config, strategy)
    config.dal.sources["futures_bars"] = ["fixture"]
    plan_research_inputs(config, strategy)
    strategy.timezone = "UTC"
    with pytest.raises(BatchError, match="gateway and bars"):
        plan_research_inputs(config, strategy)


def test_post_settlement_callback_uses_current_equity_and_portfolio_sizer():
    from types import SimpleNamespace

    from joseph_mini.daily_futures import research_resize_callback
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
    resize = research_resize_callback(replay, plan, day)
    assert resize(0, symbol, 0, False, False, 800) == 4
    assert policy.share(1) == 800
    assert replay.context[(day, 0)] == {"share": 800, "notional": 400}
    assert resize(0, symbol, 0, False, False, 1200) == 6
    assert replay.context[(day, 0)] == {"share": 1200, "notional": 600}


def test_research_sizing_rejects_missing_or_invalid_inputs():
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.daily_futures import research_target_quantity

    valid = ("SHFE.ag", 0.1, 100.0, 10.0)
    assert research_target_quantity(valid, "SHFE.ag2502", "SHFE.ag2502", 1900) == 0
    assert research_target_quantity(valid, "SHFE.ag2502", "SHFE.ag2502", 10000) == 1
    for bad, symbol, equity in (
        (None, "SHFE.ag2502", 10000),
        (valid, "SHFE.ag2503", 10000),
        (("SHFE.ag", 0.1, 0, 10), "SHFE.ag2502", 10000),
        (("SHFE.ag", float("nan"), 100, 10), "SHFE.ag2502", 10000),
        (valid, "SHFE.ag2502", float("nan")),
    ):
        with pytest.raises(BatchError, match="research decision"):
            research_target_quantity(bad, symbol, "SHFE.ag2502", equity)


def test_research_decision_prices_visible_same_day_close_without_retiming():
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
        SimpleNamespace(clock="research-decision-clock", decision_timing="next_close"),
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
