"""Native daily decision clocks use admitted physical-contract cells."""

from datetime import date, datetime, timedelta

import pytest
from joseph_api import Bar
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_weights import CAPABILITIES, env_builder, rows, shanghai
from weight_stub import WeightStub


class DailyStrategy(WeightStub):
    clock = "futures_bars"
    decision_timing = "next_open"

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, self.primary_instrument) for day in self.sessions]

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
    cfg["trading_gateway"] = {"klass": gateway, "params": {"participation": participation}}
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
                "extra": {},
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


def test_close_observation_rejects_missing_or_wrong_contract():
    from joseph_mini.daily_futures import close_execution_point

    with pytest.raises(ValueError, match="one daily close"):
        close_execution_point([], "SHFE.ag2502")
    with pytest.raises(ValueError, match="one daily close"):
        close_execution_point([{"symbol": "SHFE.ag2503"}], "SHFE.ag2502")
