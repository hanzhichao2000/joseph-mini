"""Exercise an admitted daily ETF through the installed command's ordinary Batch entry."""

import json
from datetime import date
from typing import ClassVar

import pytest
import yaml
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_weights import env_builder, local, rows

from joseph_mini import batch as joseph_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_results import read_results

SYMBOL = "NYSE_ARCA.SPY"
DAYS = ("2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03")


class DailyETF:
    instrument_kind = "etf"
    target_kind = "weights"
    clock = "spot-bar"
    decision_timing = "next_close"
    planning = "calendar"
    session_admission = False
    warmup_sessions = lookback_sessions = 0
    lot_size = 1
    timezone = "America/New_York"
    primary_instrument = SYMBOL

    def __init__(self, weight):
        self.weight = weight

    def plan(self, sessions, warmup_sessions):
        self.sessions = sessions

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, SYMBOL) for day in self.sessions]

    def decide(self, as_of, view):
        (row,) = view.rows(self.clock)
        assert row["known_at"] == as_of.isoformat()
        return [(row["symbol"], 0.5 if row["day"] == DAYS[0] else self.weight)]


@pytest.fixture
def batch(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture

    provider = batch_fixture.FixtureProvider
    monkeypatch.setattr(
        provider,
        "capabilities",
        (
            *provider.capabilities,
            CapabilityDeclaration(
                capability_id="spot-bar",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    monkeypatch.setattr(
        provider,
        "validate_daily_universe",
        staticmethod(lambda config: [item["symbol"] for item in config["universe"]] == [SYMBOL]),
        raising=False,
    )
    monkeypatch.setitem(batch_fixture.STRATEGIES, "DailyETF", DailyETF)
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(tmp_path / "calls"))
    sample = rows()
    data = {
        "trading-calendar": sample["trading-calendar"],
        "execution-costs": [
            {**r, "symbol": SYMBOL, "rate": 0.0, "multiplier": 1.0}
            for r in sample["execution-costs"]
            if r["symbol"] == "CFFEX.IF2502"
        ],
        "spot-bar": [
            {
                "day": day,
                "subject": SYMBOL,
                "symbol": SYMBOL,
                "asset_type": "ETF",
                "timestamp": local(day, "21:00"),
                "known_at": local(day, "21:00"),
                "close": price,
                "volume": 1000,
                "tradable": True,
                "split": 1,
                "dividend": 0,
            }
            for day, price in zip(DAYS, (10, 10, 10, 20), strict=True)
        ],
    }

    def run(
        weight=1.0,
        *,
        symbol=SYMBOL,
        change=None,
        price=None,
        cost_time=None,
        clock_capability="spot-bar",
        **overrides,
    ):
        if cost_time:
            for row in data["execution-costs"]:
                row["timestamp"] = row["known_at"] = local(row["day"], cost_time)
        if price is not None:
            for row in data["spot-bar"]:
                row["close"] = price
        if change:
            data["spot-bar"][1].update(change)
        if clock_capability != "spot-bar":
            monkeypatch.setattr(DailyETF, "clock", clock_capability)
            monkeypatch.setattr(
                provider,
                "capabilities",
                (
                    *provider.capabilities,
                    CapabilityDeclaration(
                        capability_id=clock_capability,
                        schema_version="1",
                        source="fixture",
                        history_mode="by_date",
                    ),
                ),
            )
        inputs = dict(data)
        if clock_capability != "spot-bar":
            inputs[clock_capability] = data["spot-bar"]
        path = build(inputs, sources={key: ["fixture"] for key in inputs})
        config = yaml.safe_load(path.read_text())
        config.update(
            start=DAYS[0],
            end=DAYS[-1],
            plugins=["batch_fixture"],
            universe=[{"symbol": symbol, "name": "Synthetic ETF"}],
            accounts=[{"id": "main", "initial_capital": 1000}],
            trading_gateway={
                "klass": "NaiveBarGateway",
                "params": {"participation": 1.0},
            },
        )
        config["strategies"][0].update(klass="DailyETF", params={"weight": weight})
        config["portfolios"][0]["klass"] = "EqualNotional"
        if overrides.pop("without_cost_source", False):
            del config["dal"]["sources"]["execution-costs"]
        config.update(overrides)
        gateway = config.get("trading_gateway", {})
        if gateway.get("klass") == "NaiveBarGateway":
            params = gateway.setdefault("params", {})
            params.setdefault("fill_timing", "next_close")
            params.setdefault("bar_class", "daily")
        path.write_text(yaml.safe_dump(config))
        return main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")])

    return run


def test_daily_raw_ohlc_reaches_funded_replay(batch, tmp_path, monkeypatch):
    from joseph_mini.weights import WeightReplay

    observed = []
    original = WeightReplay.plan_security_day

    def capture(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(WeightReplay, "plan_security_day", capture)
    assert batch(change={"open": 9, "high": 11, "low": 8}) == 0
    bars = [bar for result in observed for group in result.bars for bar in group.values()]
    raw = next(bar for bar in bars if str(bar.trading_date) == DAYS[1])
    assert (raw.open, raw.high, raw.low, raw.close) == (9, 11, 8, 10)
    assert raw.open_time == raw.timestamp
    fills = read_results(tmp_path / "out").instances["strategy-1"].tables["fills"].to_pylist()
    assert fills[0]["fill_price"] == 10


@pytest.mark.parametrize("change", [{"open": 9}, {"open": 9, "high": 8, "low": 7}])
def test_daily_partial_or_inconsistent_ohlc_is_rejected(batch, change):
    assert batch(change=change) != 0


@pytest.mark.parametrize(("weight", "target"), [(1.0, 100), (0.99, 99)])
def test_daily_funded_targets(batch, tmp_path, monkeypatch, weight, target):
    from joseph_mini.daily_securities import DailySecurity

    adapted = []
    original = joseph_batch.admit_security_strategy

    def capture(strategy, config, providers, **kwargs):
        result = original(strategy, config, providers, **kwargs)
        adapted.append((strategy, result))
        return result

    monkeypatch.setattr(joseph_batch, "admit_security_strategy", capture)

    def reject_direct_replay(*args, **kwargs):
        raise AssertionError("ETF weights must use the unified execution chain")

    monkeypatch.setattr(joseph_batch, "_run_direct_days", reject_direct_replay)
    assert batch(weight) == 0
    assert len(adapted) == 1
    assert isinstance(adapted[0][0], DailyETF)
    assert adapted[0][1] is not None and not isinstance(adapted[0][1], DailySecurity)
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    assert result.manifest["instances"][0]["decision_timing"] == "next_close"
    assert result.run["strategies"][0]["identity"]["primary_instrument"] == SYMBOL
    assert [r["weight"] for r in tables["decisions"].to_pylist()] == [
        0.5,
        weight,
        weight,
        weight,
    ]
    fills = tables["fills"].to_pylist()
    assert [(r["symbol"], r["fill_quantity"], r["timestamp"]) for r in fills] == [
        (SYMBOL, 50, DAYS[1] + "T16:00:00"),
        (SYMBOL, target - 50, DAYS[2] + "T16:00:00"),
    ]
    assert [p["quantity"] for p in tables["positions"].to_pylist()] == [
        50,
        target,
        target,
    ]
    assert [r["equity"] for r in tables["daily"].to_pylist()] == [
        1000,
        1000,
        1000,
        1000 + 10 * target,
    ]
    cash = 1000 - 10 * target
    assert [r["available"] for r in result.run["account_daily"]] == [
        500,
        cash,
        cash,
        cash,
    ]
    # The sized request is the engine's allocation record; the decision only
    # carries the published weight. A held single member keeps its units at the
    # last close even though the price doubled, so no window-end order exists.
    assert [r["requested_quantity"] for r in tables["allocations"].to_pylist()] == [
        50,
        target,
        target,
        target,
    ]
    assert all(r["target_quantity"] is None for r in tables["decisions"].to_pylist())
    assert [o["status"] for o in tables["orders"].to_pylist()] == ["FILLED", "FILLED"]


@pytest.mark.parametrize(
    ("fill_timing", "fill_days"),
    [("same_close", DAYS[:2]), ("next_close", DAYS[1:3])],
)
def test_daily_funded_gateway_controls_close_fill_timing(
    batch, tmp_path, monkeypatch, fill_timing, fill_days
):
    from joseph_trading_gw_bar import BarGateway

    commands = []
    policies = []
    submit = BarGateway.submit

    def record(self, command):
        commands.append(command)
        policies.append(self._fill_timing)
        return submit(self, command)

    monkeypatch.setattr(BarGateway, "submit", record)
    assert (
        batch(
            trading_gateway={
                "klass": "NaiveBarGateway",
                "params": {
                    "fill_timing": fill_timing,
                    "bar_class": "daily",
                    "participation": 1.0,
                },
            }
        )
        == 0
    )
    result = read_results(tmp_path / "out")
    instance = result.instances["strategy-1"]
    manifest = result.manifest["instances"][0]
    assert (manifest["decision_timing"], manifest["look_ahead_sensitive"]) == ("next_close", False)
    decisions = instance.tables["decisions"].to_pylist()
    orders = instance.tables["orders"].to_pylist()
    fills = {row["order_id"]: row for row in instance.tables["fills"].to_pylist()}
    assert len(decisions) == len(DAYS)
    assert len(commands) == len(orders) == 2
    for review_day, fill_day, decision, command, policy in zip(
        DAYS[:2], fill_days, decisions[:2], commands, policies, strict=True
    ):
        assert str(decision["trading_date"]) == review_day
        assert str(decision["execution_date"]) == review_day
        assert decision["timestamp"] == review_day + "T16:00:00"
        assert decision["decision_id"] == review_day + "#0"
        order = next(row for row in orders if row["order_id"] == command.order_id)
        assert order["decision_id"] == decision["decision_id"]
        assert order["submitted_at"] == review_day + "T16:00:00"
        assert order["filled_at"] == fill_day + "T16:00:00"
        assert fills[order["order_id"]]["timestamp"] == fill_day + "T16:00:00"
        assert command.as_of.isoformat() == review_day + "T16:00:00"
        assert not hasattr(command, "timing")
        assert policy == fill_timing
        assert decision["timestamp"] == command.as_of.isoformat()


def test_daily_funded_submission_sizes_from_the_decision_close(batch, monkeypatch):
    from joseph_trading_gw_bar import BarGateway

    commands = []
    submit = BarGateway.submit

    def record(self, command):
        commands.append(command)
        return submit(self, command)

    monkeypatch.setattr(BarGateway, "submit", record)
    assert batch(change={"close": 11}) == 0
    assert commands[0].quantity == 50
    assert commands[0].as_of.isoformat() == DAYS[0] + "T16:00:00"


@pytest.mark.parametrize(
    "bad",
    [
        {"symbol": "NYSE_ARCA.QQQ"},
        {"trading_gateway": {"klass": "CashBarGateway"}},
        {"execution": "unknown"},
        {"order_owner": "unknown"},
        {"required_execution_features": ["split"]},
        {"execution_params": {"participation": 1.0}},
        {"accounts": [{"id": "main", "initial_capital": 1000, "fractional_diagnostic": True}]},
    ],
)
def test_invalid_daily_declarations_before_provider(batch, tmp_path, bad):
    assert batch(**bad) == 1
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"split": True},
        {"dividend": False},
        {"split": 2},
        {"dividend": 1},
        {"symbol": "NYSE_ARCA.QQQ"},
        {"known_at": "2025-01-02T21:00:00+00:00"},
    ],
)
def test_reject_unsupported_daily_inputs(batch, tmp_path, change):
    assert batch(change=change) == 1
    assert not (tmp_path / "out/manifest.json").exists()


def test_suspended_balance_is_replaced_from_actual_holdings(batch, tmp_path):
    assert (
        batch(
            change={"tradable": False},
            trading_gateway={
                "klass": "NaiveBarGateway",
                "params": {"fill_timing": "same_close", "bar_class": "daily", "participation": 1.0},
            },
        )
        == 0
    )
    tables = read_results(tmp_path / "out").instances["strategy-1"].tables
    orders = tables["orders"].to_pylist()
    assert [(o["quantity"], o["filled_quantity"], o["status"]) for o in orders] == [
        (50, 50, "FILLED"),
        (50, 50, "FILLED"),
    ]
    assert tables["positions"].to_pylist()[-1]["quantity"] == 100


def test_partial_buy_stops_without_publishing(batch, tmp_path):
    assert batch(change={"volume": 20}) == 1
    assert not (tmp_path / "out/manifest.json").exists()


def test_decimal_price_uses_whole_share_budget(batch, tmp_path):
    assert batch(price=0.1, accounts=[{"id": "main", "initial_capital": 0.3}]) == 0
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    assert [r["requested_quantity"] for r in tables["allocations"].to_pylist()] == [1, 3, 3, 3]
    assert tables["positions"].to_pylist()[-1]["quantity"] == 3


@pytest.mark.parametrize(("cost_time", "expected"), [("21:00:00", 0), ("21:00:01", 1)])
def test_utc_cost_at_new_york_close(batch, tmp_path, cost_time, expected):
    # The fixture sessions close at 16:00 EST. No prior session's rate can substitute.
    assert batch(cost_time=cost_time) == expected
    if expected:
        assert not (tmp_path / "out/manifest.json").exists()
    else:
        result = read_results(tmp_path / "out")
        assert result.instances["strategy-1"].summary["fill_count"] == 2


@pytest.mark.parametrize("field", ["close", "volume", "tradable", "limit_up"])
def test_future_fields_cannot_price_or_match_orders(batch, tmp_path, field):
    change = {"availability": {field: "2025-01-02T21:00:00+00:00"}}
    if field == "limit_up":
        change[field] = 11
    assert batch(change=change) == 1
    assert not (tmp_path / "out/manifest.json").exists()


def test_daily_admission_admits_multiple_symbols_and_history():
    from types import SimpleNamespace

    from joseph_mini.daily_securities import admit_security_market

    class CrossSection(DailyETF):
        warmup_sessions = lookback_sessions = 2

    provider = SimpleNamespace(validate_daily_universe=lambda config: True)
    providers = {
        "fixture": SimpleNamespace(
            provider_id="fixture", provider=provider, capabilities={"spot-bar"}
        )
    }
    config = SimpleNamespace(
        universe=[SimpleNamespace(symbol=SYMBOL), SimpleNamespace(symbol="NYSE_ARCA.QQQ")],
        dal=SimpleNamespace(sources={"spot-bar": ["fixture"]}, providers={}),
        execution="immediate",
        order_owner="mini-reference",
        strategies=[SimpleNamespace(instruments=[SYMBOL], auxiliary_signals=None)],
        portfolios=[SimpleNamespace(klass="EqualNotional")],
        session_close=None,
        settlement_cutoffs=None,
        trading_gateway=SimpleNamespace(params={"participation": 1.0}),
        model_dump=dict,
    )
    strategy = CrossSection(1)
    market = admit_security_market(strategy, config, providers)
    assert market is not None
    assert market.symbols == (SYMBOL, "NYSE_ARCA.QQQ")


def test_late_delivery_cannot_match_at_an_earlier_close(batch, tmp_path, monkeypatch):
    from datetime import timedelta

    import batch_fixture

    provider = batch_fixture.FixtureProvider
    original = provider.iter_events

    def delayed(revision, capability):
        for cell, stamp, row in original(revision, capability):
            if capability == "spot-bar":
                stamp += timedelta(seconds=1)
            yield cell, stamp, row

    monkeypatch.setattr(provider, "iter_events", staticmethod(delayed))
    assert batch() == 1
    assert not (tmp_path / "out/manifest.json").exists()


@pytest.mark.parametrize("hold", [None, "daily", "sparse", "gap"])
def test_multi_daily_funded_rotation(tmp_path, monkeypatch, hold):
    from test_batch_weights import trading_days

    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture

    symbols = ("NYSE_ARCA.A", "NYSE_ARCA.B")
    days = tuple(trading_days(first="2024-12-16", last="2024-12-31"))
    replay = days[2:]
    gap = hold == "gap"
    reviews = {replay[0], replay[1], replay[2], replay[5]}
    provider = batch_fixture.FixtureProvider
    monkeypatch.setattr(
        provider,
        "capabilities",
        (
            *provider.capabilities,
            CapabilityDeclaration(
                capability_id="spot-bar",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    monkeypatch.setattr(
        provider,
        "validate_daily_universe",
        staticmethod(
            lambda config: [item["symbol"] for item in config["universe"]] == list(symbols)
        ),
        raising=False,
    )

    class Rotation(DailyETF):
        primary_instrument = symbols[0]
        warmup_sessions = lookback_sessions = 2

        def needs_review(self, day):
            return hold != "sparse" or day.isoformat() in reviews

        def plan(self, sessions, warmup_sessions):
            self.sessions = sessions
            self.warmup = warmup_sessions

        def demands(self, start, end):
            return [
                CoverageCell(self.clock, day, symbol)
                for day in (*self.warmup, *self.sessions)
                for symbol in symbols
            ]

        def decide(self, as_of, view):
            observed = view.rows(self.clock)
            assert len(observed) == 6
            assert all(row["timestamp"] <= as_of.isoformat() for row in observed)
            day = as_of.date().isoformat()
            index = replay.index(day)
            return (
                [(symbols[0], 1.0)]
                if index == 0
                else ([(symbols[1], 1.0)] if index < (7 if gap else 5) else [])
            )

    monkeypatch.setitem(batch_fixture.STRATEGIES, "Rotation", Rotation)
    sample = rows()
    data = {
        "trading-calendar": sample["trading-calendar"],
        "execution-costs": [
            {**r, "symbol": symbol, "rate": 0.01, "multiplier": 1.0}
            for r in sample["execution-costs"]
            if r["symbol"] == "CFFEX.IF2502"
            for symbol in symbols
        ],
        "spot-bar": [
            {
                "day": day,
                "subject": symbol,
                "symbol": symbol,
                "asset_type": "ETF",
                "timestamp": local(day, "21:00"),
                "known_at": local(day, "21:00"),
                "close": 10.2 if gap and day == replay[4] and symbol == symbols[1] else 10,
                "volume": 40 if day == replay[2] and symbol == symbols[0] else 1000,
                "tradable": True,
                "split": 1,
                "dividend": 0,
            }
            for day in days
            for symbol in symbols
        ],
    }
    path = build(data, sources={key: ["fixture"] for key in data})
    config = yaml.safe_load(path.read_text())
    config.update(
        start=replay[0],
        end=replay[-1],
        plugins=["batch_fixture"],
        universe=[{"symbol": s, "name": s} for s in symbols],
        accounts=[{"id": "main", "initial_capital": 1000}],
        trading_gateway={"klass": "NaiveBarGateway", "params": {"participation": 1.0}},
    )
    config["strategies"][0].update(klass="Rotation", params={"weight": 1})
    config["portfolios"][0]["klass"] = "EqualNotional"
    path.write_text(yaml.safe_dump(config))
    # A partial sale must stop before the replacement buy is submitted.
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out/manifest.json").exists()


def test_funded_equity_decimal_preserves_full_position(batch, tmp_path):
    assert batch(price=1.13, accounts=[{"id": "main", "initial_capital": 113}]) == 0
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    assert [row["requested_quantity"] for row in tables["allocations"].to_pylist()] == [
        50,
        100,
        100,
        100,
    ]
    assert [row["quantity"] for row in tables["positions"].to_pylist()] == [50, 100, 100]
    assert result.run["account_daily"][2]["available"] == 0
    assert all(row["side"] == "BUY" for row in tables["orders"].to_pylist())


@pytest.mark.parametrize("bp", [0, 5])
def test_daily_commission_without_cost_source(batch, tmp_path, bp):
    gateway = {"klass": "NaiveBarGateway", "params": {"participation": 1.0, "commission_bp": bp}}
    assert batch(without_cost_source=True, trading_gateway=gateway) == 0
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    fills = tables["fills"].to_pylist()
    assert fills[0]["fee"] == 500 * bp / 10000
    assert sum(f["fill_quantity"] for f in fills) == (99 if bp else 100)
    assert result.run["effective_gateway_params"]["commission_source"] == "params"


def test_daily_requires_explicit_rate_or_source(batch):
    assert batch(without_cost_source=True) == 1


BASKET = ("NYSE_ARCA.A", "NYSE_ARCA.B")
WARM = ("2024-12-26", "2024-12-27")


class Scripted(DailyETF):
    """Publish scripted weights at each review close, or None for no plan."""

    primary_instrument = BASKET[0]
    security_events: ClassVar[dict] = {}

    def __init__(self, weight, symbols, warmup=0, review_days=None):
        self.weight = weight
        self.symbols = tuple(symbols)
        self.warmup_sessions = self.lookback_sessions = warmup
        self.review_days = (
            tuple(date.fromisoformat(day) for day in review_days) if review_days else None
        )
        self.trace = []

    def plan(self, sessions, warmup_sessions):
        self.sessions = sessions
        self.warmup = warmup_sessions

    def demands(self, start, end):
        return [
            CoverageCell(self.clock, day, symbol)
            for day in (*self.warmup, *self.sessions)
            for symbol in self.symbols
            if self.security_events.get((day, symbol), {}).get("tradable", True)
        ]

    def decide(self, as_of, view):
        self.trace.append({"as_of": as_of, "rows": len(list(view.rows(self.clock)))})
        return self.weight[as_of.date().isoformat()]


@pytest.fixture
def basket(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture

    provider = batch_fixture.FixtureProvider
    monkeypatch.setattr(
        provider,
        "capabilities",
        (
            *provider.capabilities,
            CapabilityDeclaration(
                capability_id="spot-bar",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    monkeypatch.setattr(
        provider,
        "validate_daily_universe",
        staticmethod(lambda config: [i["symbol"] for i in config["universe"]] == list(BASKET)),
        raising=False,
    )
    monkeypatch.setitem(batch_fixture.STRATEGIES, "Scripted", Scripted)
    sample = rows()
    captured: list = []
    counter = iter(range(100))
    from joseph_mini.trading.day_engine import TradingDayEngine

    original = TradingDayEngine.replay_batch_day

    def capture(engine, **kwargs):
        result = original(engine, **kwargs)
        captured.append((kwargs["trading_date"], result))
        return result

    monkeypatch.setattr(TradingDayEngine, "replay_batch_day", capture)

    def run(
        decisions,
        prices,
        *,
        capital=100_000,
        bp=5,
        events=None,
        terms=None,
        raw_events=None,
        warmup=0,
        review_days=None,
        days=DAYS,
        fill_timing="next_close",
        cost_source=False,
    ):
        Scripted.security_events = {
            (date.fromisoformat(k), s): action for (k, s), action in (events or {}).items()
        }
        if terms is not None:
            monkeypatch.setattr(
                provider, "daily_terms", staticmethod(lambda config: terms), raising=False
            )
        else:
            monkeypatch.delattr(provider, "daily_terms", raising=False)
        data = {
            "trading-calendar": sample["trading-calendar"],
            "spot-bar": [
                {
                    "day": day,
                    "subject": symbol,
                    "symbol": symbol,
                    "asset_type": "ETF",
                    "timestamp": local(day, "21:00"),
                    "known_at": local(day, "21:00"),
                    "close": prices.get((day, symbol), 10),
                    **(
                        {key: prices.get((day, symbol), 10) for key in ("open", "high", "low")}
                        if fill_timing == "next_open"
                        else {}
                    ),
                    "volume": 1_000_000,
                    "tradable": True,
                    "split": 1,
                    "dividend": 0,
                    **(raw_events or {}).get((day, symbol), {}),
                }
                for day in (*WARM[:warmup], *days)
                for symbol in BASKET
                if (date.fromisoformat(day), symbol) not in Scripted.security_events
                or Scripted.security_events[(date.fromisoformat(day), symbol)].get("tradable", True)
            ],
        }
        if cost_source:
            data["execution-costs"] = [
                {
                    "day": day,
                    "subject": None,
                    "timestamp": local(day, "21:00"),
                    "known_at": local(day, "21:00"),
                    "symbol": symbol,
                    "trading_date": day,
                    "rate": 0.0001,
                    "fixed_per_lot": 0,
                    "multiplier": 1.0,
                }
                for day in (*WARM[:warmup], *days)
                for symbol in BASKET
            ]
        path = build(data, sources={key: ["fixture"] for key in data})
        config = yaml.safe_load(path.read_text())
        config.update(
            start=days[0],
            end=days[-1],
            plugins=["batch_fixture"],
            universe=[{"symbol": s, "name": s} for s in BASKET],
            accounts=[{"id": "main", "initial_capital": capital}],
            trading_gateway={
                "klass": "NaiveBarGateway",
                "params": {
                    "participation": 1.0,
                    "commission_bp": bp,
                    "fill_timing": fill_timing,
                    "bar_class": "daily",
                },
            },
        )
        if fill_timing == "next_open":
            config["trading_gateway"]["params"].pop("participation")
            config["trading_sessions"] = {
                "timezone": "America/New_York",
                "windows": [{"start": "09:30", "end": "16:00"}],
            }
        config["strategies"][0].update(
            klass="Scripted",
            params={
                "weight": decisions,
                "symbols": list(BASKET),
                "warmup": warmup,
                "review_days": list(review_days or ()),
            },
        )
        config["portfolios"][0]["klass"] = "EqualNotional"
        path.write_text(yaml.safe_dump(config))
        captured.clear()
        output = tmp_path / f"out-{next(counter)}"
        rc = main(["batch", "--path-config", str(path), "--dir-output", str(output)])
        return rc, (read_results(output) if rc == 0 else None), captured

    return run


EQUAL = {day: [[BASKET[0], 0.5], [BASKET[1], 0.5]] for day in DAYS}


@pytest.mark.parametrize("second", [10, 20])
def test_common_budget_sizes_at_the_decision_close(basket, second):
    prices = {(day, symbol): 10 if day == DAYS[0] else second for day in DAYS for symbol in BASKET}
    rc, result, captured = basket(EQUAL, prices, fill_timing="same_close")
    assert rc == 0
    tables = result.instances["strategy-1"].tables
    fills = tables["fills"].to_pylist()
    assert [(r["symbol"], r["fill_quantity"], r["fill_price"]) for r in fills[:2]] == [
        (BASKET[0], 4997.0, 10.0),
        (BASKET[1], 4997.0, 10.0),
    ]
    assert [str(r["trading_date"]) for r in fills[:2]] == [DAYS[0], DAYS[0]]
    assert all(r["target_quantity"] is None for r in tables["decisions"].to_pylist())
    day, sized = captured[0]
    assert day == date.fromisoformat(DAYS[0])
    assert sized.sizing[0].sized == (4997.0, 4997.0)
    assert sized.sizing[0].budget == 100_000
    assert sized.sizing[0].prices == {BASKET[0]: 10.0, BASKET[1]: 10.0}
    assert sized.sizing[0].lot_sizes == dict.fromkeys(BASKET, 1)
    assert sized.cash == pytest.approx(10.02, abs=1e-9)
    assert sized.market_value == pytest.approx(99_940)
    assert sized.receivables == 0
    assert result.run["account_daily"][0]["available"] == pytest.approx(10.02, abs=1e-9)
    assert [d for d, _ in captured] == [date.fromisoformat(d) for d in DAYS]


def test_confirmed_sale_funds_the_purchase_at_the_same_close(basket):
    decisions = dict(EQUAL)
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[1], 1.0], [BASKET[0], 0.0]]
    decisions[DAYS[2]] = [[BASKET[1], 1.0], [BASKET[0], 0.0]]
    rc, result, captured = basket(decisions, {}, fill_timing="same_close")
    assert rc == 0
    orders = result.instances["strategy-1"].tables["orders"].to_pylist()
    assert [
        (str(o["trading_date"]), o["symbol"], o["side"], o["quantity"], o["filled_quantity"])
        for o in orders[:3]
    ] == [
        (DAYS[0], BASKET[0], "BUY", 9995, 9995),
        (DAYS[1], BASKET[0], "SELL", 9995, 9995),
        (DAYS[1], BASKET[1], "BUY", 9985, 9985),
    ]
    _, sized = captured[1]
    # The purchase is admitted against the 99900.04 cash the sale actually credited.
    assert sized.sizing[0].sized == (9985, 0)
    assert [(r.admitted_quantity, r.reason) for r in sized.allocations] == [
        (9985, None),
        (0, None),
    ]
    assert sized.cash == pytest.approx(0.02 + 99_950 - 49.98 - 99_850 - 49.93)
    assert sized.market_value == pytest.approx(99_850)


def test_suspended_member_skips_the_whole_basket(basket):
    prices = {(day, symbol): 10 for day in DAYS for symbol in BASKET}
    suspended = {(DAYS[1], BASKET[1]): {"tradable": False}}
    rc, result, captured = basket(EQUAL, prices, events=suspended, fill_timing="same_close")
    assert rc == 0
    tables = result.instances["strategy-1"].tables
    orders = tables["orders"].to_pylist()
    assert [(str(o["trading_date"]), o["symbol"]) for o in orders[:2]] == [
        (DAYS[0], BASKET[0]),
        (DAYS[0], BASKET[1]),
    ]
    assert all(str(o["trading_date"]) != DAYS[1] for o in orders)
    assert captured[1][1].sizing == ()
    skipped = [
        row for row in tables["decisions"].to_pylist() if str(row["execution_date"]) == DAYS[1]
    ]
    assert skipped
    assert all(str(row["trading_date"]) == DAYS[1] for row in skipped)
    assert all(json.loads(row["payload"])["skipped_suspended"] == [BASKET[1]] for row in skipped)
    assert not any(str(row["trading_date"]) == DAYS[1] for row in tables["fills"].to_pylist())
    assert [len(r.sizing) for _, r in captured] == [1, 0, 1, 1]


def test_unpaid_dividend_stays_out_of_the_sizing_budget(basket):
    decisions = dict(EQUAL)
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    decisions[DAYS[2]] = [[BASKET[1], 1.0], [BASKET[0], 0.0]]
    decisions[DAYS[3]] = [[BASKET[1], 1.0], [BASKET[0], 0.0]]
    events = {(DAYS[2], BASKET[0]): {"dividend": 0.5, "payment": DAYS[3]}}
    rc, result, captured = basket(decisions, {}, events=events, fill_timing="same_close")
    assert rc == 0
    tables = result.instances["strategy-1"].tables
    # Ex-date holdings earn the receivable; it is paid only on the payment date.
    ledger = tables["ledger"].to_pylist()
    assert [
        (str(r["trading_date"]), r["entry_type"], r["amount"])
        for r in ledger
        if r["entry_type"] == "DIVIDEND"
    ] == [(DAYS[3], "DIVIDEND", 9995 * 0.5)]
    assert captured[1][1].receivables == 0
    assert captured[2][1].receivables == pytest.approx(9995 * 0.5)
    assert captured[3][1].receivables == 0
    # The switch on the ex-date sizes B from cash plus A at its mark: the
    # receivable is not spendable before it is paid.
    _, sized = captured[2]
    assert sized.sizing[0].budget == pytest.approx(0.02 + 99_950)
    assert sized.sizing[0].sized == (9985, 0)
    assert captured[3][1].cash == pytest.approx(0.11 + 9995 * 0.5)


def test_review_days_publish_at_the_last_warmup_close_and_none_plans_nothing(basket):
    reviews = (WARM[1], DAYS[1], DAYS[2])
    decisions = {WARM[1]: [[BASKET[0], 1.0], [BASKET[1], 0.0]], DAYS[1]: None, DAYS[2]: []}
    rc, result, captured = basket(
        decisions, {}, warmup=2, review_days=reviews, fill_timing="next_close"
    )
    assert rc == 0
    tables = result.instances["strategy-1"].tables
    rows = tables["decisions"].to_pylist()
    assert [
        (str(r["trading_date"]), r["decision_id"].split("#")[0], r["weight"]) for r in rows
    ] == [
        (WARM[1], WARM[1], 1.0),
        (WARM[1], WARM[1], 0.0),
        (DAYS[2], DAYS[2], 0.0),
        (DAYS[2], DAYS[2], 0.0),
    ]
    assert captured[0][0] == date.fromisoformat(WARM[1])
    assert tables["orders"].to_pylist()[0]["submitted_at"] == WARM[1] + "T16:00:00"
    assert [
        (str(r["trading_date"]), r["side"], r["fill_quantity"]) for r in tables["fills"].to_pylist()
    ] == [
        (DAYS[0], "BUY", 9995),
        (DAYS[3], "SELL", 9995),
    ]
    assert [len(r.sizing) for _, r in captured] == [1, 0, 0, 1, 0]
    assert result.run["account_daily"][0]["equity"] == pytest.approx(99_950.02)
    assert result.run["account_daily"][0]["idle_capital"] == pytest.approx(0)
    assert result.run["total_metrics"]["total_return"] == pytest.approx(-0.0009996)
    # Two warm-up closes are visible at the first review; three closes afterwards.
    assert [json.loads(r["payload"])["rows"] for r in tables["decisions"].to_pylist()] == [
        4,
        4,
        6,
        6,
    ]


def test_warmup_same_close_preserves_opening_execution_evidence(basket):
    reviews = (WARM[1], DAYS[1], DAYS[2])
    decisions = {WARM[1]: [[BASKET[0], 1.0], [BASKET[1], 0.0]], DAYS[1]: None, DAYS[2]: []}
    rc, result, _ = basket(decisions, {}, warmup=2, review_days=reviews, fill_timing="same_close")
    assert rc == 0
    instance = result.instances["strategy-1"]
    fills = instance.tables["fills"].to_pylist()
    assert [(str(row["trading_date"]), row["side"], row["fill_quantity"]) for row in fills] == [
        (WARM[1], "BUY", 9995),
        (DAYS[2], "SELL", 9995),
    ]
    assert fills[0]["fee"] == pytest.approx(49.98)
    orders = instance.tables["orders"].to_pylist()
    assert [str(row["trading_date"]) for row in orders] == [WARM[1], DAYS[2]]
    assert orders[0]["submitted_at"] == WARM[1] + "T16:00:00"
    ledger = instance.tables["ledger"].to_pylist()
    opening_commission = next(
        row
        for row in ledger
        if row["entry_type"] == "COMMISSION" and row["source_id"] == fills[0]["fill_id"]
    )
    assert str(opening_commission["trading_date"]) == WARM[1]
    daily = instance.tables["daily"].to_pylist()
    assert [str(row["trading_date"]) for row in daily] == list(DAYS)
    assert daily[0]["fees"] == 0
    assert result.run["account_daily"][0]["equity"] == pytest.approx(99_950.02)
    assert result.run["account_daily"][0]["idle_capital"] == pytest.approx(0)
    assert result.run["total_metrics"]["total_return"] == pytest.approx(-0.0009996)
    sizing = instance.tables["sizing"].to_pylist()
    assert str(sizing[0]["trading_date"]) == WARM[1]
    assert sizing[0]["symbol"] == BASKET[0]
    assert instance.summary["fill_count"] == 2
    assert instance.summary["total_fees"] == pytest.approx(99.96)


@pytest.mark.parametrize("fill_timing", ["same_close", "next_close"])
def test_warmup_review_admits_execution_costs(basket, fill_timing):
    reviews = (WARM[1], DAYS[1], DAYS[2])
    decisions = {WARM[1]: [[BASKET[0], 1.0], [BASKET[1], 0.0]], DAYS[1]: None, DAYS[2]: []}
    rc, result, captured = basket(
        decisions,
        {},
        warmup=2,
        review_days=reviews,
        fill_timing=fill_timing,
        cost_source=True,
    )
    assert rc == 0
    assert result is not None
    assert captured[0][0] == date.fromisoformat(WARM[1])
    assert captured[0][1].sizing[0].fees


def test_decisions_carry_the_real_review_trace(basket):
    rc, result, _ = basket(EQUAL, {})
    assert rc == 0
    rows = result.instances["strategy-1"].tables["decisions"].to_pylist()
    inputs = [json.loads(r["payload"]) for r in rows]
    assert inputs[0]["rows"] == 2
    assert inputs[0]["as_of"].startswith(DAYS[0])
    assert inputs[2]["as_of"].startswith(DAYS[1])


def test_provider_daily_terms_are_consumed_before_data(basket):
    listings = {BASKET[0]: date.fromisoformat(WARM[0]), BASKET[1]: date.fromisoformat(WARM[0])}
    events = {(date.fromisoformat(DAYS[1]), BASKET[1]): {"tradable": False}}
    rc, result, _ = basket(EQUAL, {}, terms=(listings, events), fill_timing="same_close")
    assert rc == 0
    orders = result.instances["strategy-1"].tables["orders"].to_pylist()
    assert [(str(o["trading_date"]), o["symbol"]) for o in orders[:2]] == [
        (DAYS[0], BASKET[0]),
        (DAYS[0], BASKET[1]),
    ]
    assert all(str(o["trading_date"]) != DAYS[1] for o in orders)
    for bad in (
        ({BASKET[0]: "2024-12-26"}, {}),
        (listings, {(date.fromisoformat(DAYS[1]), BASKET[1]): {"split": 0}}),
        (listings, {(date.fromisoformat(DAYS[1]), BASKET[1]): {"dividend": 1}}),
        (listings, {(DAYS[1], BASKET[1]): {"tradable": False}}),
    ):
        rc, _, _ = basket(EQUAL, {}, terms=bad)
        assert rc == 1
    # A provider without the method leaves the strategy's own tables alone.
    rc, result, _ = basket(EQUAL, {})
    assert rc == 0 and [
        str(o["trading_date"]) for o in result.instances["strategy-1"].tables["orders"].to_pylist()
    ] == [DAYS[1], DAYS[1]]


@pytest.mark.parametrize(
    "event", [{"dividend": 0.5, "payment": DAYS[3]}, {"split": 1.5, "round_up": True}]
)
def test_unverified_bar_cannot_supply_security_actions(basket, event):
    listings = {symbol: date.fromisoformat(WARM[0]) for symbol in BASKET}
    rc, result, captured = basket(
        EQUAL, {}, terms=(listings, {}), raw_events={(DAYS[2], BASKET[0]): event}
    )
    assert rc == 1 and result is None
    assert not captured


def test_suspension_after_a_corporate_action_does_not_repeat_it(basket):
    decisions = dict(EQUAL)
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    events = {
        (DAYS[2], BASKET[0]): {"dividend": 0.5, "payment": DAYS[3]},
        (DAYS[3], BASKET[0]): {"tradable": False},
    }
    rc, result, captured = basket(decisions, {}, events=events)
    assert rc == 0
    ledger = result.instances["strategy-1"].tables["ledger"].to_pylist()
    accrued = [r for r in ledger if r["entry_type"] == "DIVIDEND"]
    # The prior mark is reused while suspended without carrying its own event.
    assert [(str(r["trading_date"]), r["amount"]) for r in accrued] == [(DAYS[3], 9995 * 0.5)]
    assert [a["action"] for a in captured[2][1].corporate_actions] == ["dividend_accrued"]
    assert captured[3][1].corporate_actions == (
        {
            "action": "dividend_paid",
            "symbol": BASKET[0],
            "amount": 9995 * 0.5,
            "payment_date": date.fromisoformat(DAYS[3]),
        },
    )


def test_unlisted_members_are_padded_only_once_they_have_a_bar(basket):
    listings = {BASKET[0]: date.fromisoformat(WARM[0]), BASKET[1]: date.fromisoformat(DAYS[2])}
    decisions = dict(EQUAL)
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    rc, result, captured = basket(decisions, {}, terms=(listings, events_suspended_none()))
    assert rc == 0
    rows = result.instances["strategy-1"].tables["decisions"].to_pylist()
    # B has no bar before its listing: the plan never pads it, and its first
    # decision row is the session it can trade.
    assert [r["decision_id"].split("#")[0] for r in rows if r["symbol"] == BASKET[1]] == [
        DAYS[2],
        DAYS[3],
    ]
    orders = result.instances["strategy-1"].tables["orders"].to_pylist()
    # The switch executes on the first session where B has a bar.
    assert [(str(o["trading_date"]), o["symbol"], o["side"]) for o in orders] == [
        (DAYS[1], BASKET[0], "BUY"),
        (DAYS[3], BASKET[0], "SELL"),
        (DAYS[3], BASKET[1], "BUY"),
    ]
    assert [len(r.sizing) for _, r in captured] == [1, 0, 1, 1]


def events_suspended_none():
    return {}


@pytest.mark.parametrize(
    ("split", "round_up", "new_units"), [(1.5, False, 14992), (1.5, True, 14993)]
)
def test_conversion_records_the_holding_before_the_split(basket, split, round_up, new_units):
    decisions = dict(EQUAL)
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    events = {(DAYS[2], BASKET[0]): {"split": split, "round_up": round_up}}
    rc, _, captured = basket(decisions, {}, events=events)
    assert rc == 0
    assert captured[2][1].corporate_actions == (
        {
            "action": "conversion",
            "symbol": BASKET[0],
            "units": 9995,
            "ratio": split,
            "new_units": float(new_units),
        },
    )
    assert captured[2][1].positions[0].quantity == float(new_units)
    # A day without a plan keeps the converted holding.
    assert [o.status for o in captured[2][1].orders] == []


@pytest.mark.parametrize("side,offset", [("BUY", "OPEN"), ("SELL", "CLOSE")])
@pytest.mark.parametrize("cancelled", [False, True])
def test_delayed_partial_target_books_once_then_stops(side, offset, cancelled):
    from datetime import datetime
    from types import SimpleNamespace
    from unittest.mock import Mock

    from joseph_api.execution import ExecutionReportKind

    from joseph_mini.experimental.hard_risk import DefaultHardRiskPolicy
    from joseph_mini.trading.models import Order
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    stamp = datetime(2025, 1, 2, 16)
    day = stamp.date()
    order = Order(
        order_id="delayed",
        timestamp=stamp,
        symbol=SYMBOL,
        side=side,
        offset=offset,
        order_type="MARKET",
        quantity=10,
    )
    fill = SimpleNamespace(
        kind=ExecutionReportKind.FILL,
        order_id=order.order_id,
        report_id="fill-1",
        venue_clock=stamp,
        trading_day=day,
        price=10.0,
        quantity=4.0,
        fee=0.0,
    )
    cancel = SimpleNamespace(
        kind=ExecutionReportKind.CANCEL,
        order_id=order.order_id,
        venue_clock=stamp,
        reason="participation",
    )
    session = SimpleNamespace(reports=lambda: [fill, fill, *([cancel] if cancelled else [])])
    owner = MiniReferenceOrderOwner(session=session, hard_risk=DefaultHardRiskPolicy())
    owner._oms.submit(order)
    owner._oms.accept(order.order_id)
    owner._known_orders[order.order_id] = order
    owner._funded_target_orders.add(order.order_id)
    accounting = Mock()
    positions = Mock()
    owner._day = SimpleNamespace(
        funded=True,
        has_target=False,
        trading_date=day,
        integer_lots=True,
        allocated_close_id=None,
        partial_close_id=None,
        positions=positions,
        accounting=accounting,
        multipliers={SYMBOL: 1.0},
        fill_rates={SYMBOL: 0.0},
        fills=[],
        reports=[],
        published=set(),
        snapshots=[],
    )
    with pytest.raises(ValueError, match="partial target order"):
        owner.drain()
    assert owner._oms.snapshot(order.order_id).filled_quantity == 4
    assert len(owner._day.fills) == 1
    accounting.apply.assert_called_once()


def test_explicit_daily_terms_binding_requires_pinned_evidence():
    from pydantic import ValidationError

    from joseph_mini.batch_config import DalConfig

    base = {
        "sources": {"spot-bar": ["fixture"]},
        "corporate_actions": {"source": "spot-bar"},
    }
    with pytest.raises(ValidationError):
        DalConfig.model_validate(base)
    configured = DalConfig.model_validate(
        {
            **base,
            "revisions": {"spot-bar": ["/revision"]},
            "expected_records": {"spot-bar": "/independent-record.json"},
        }
    )
    assert configured.corporate_actions.source == "spot-bar"
    with pytest.raises(ValidationError):
        DalConfig.model_validate({**base, "corporate_actions": {"source": "other"}})


def test_verified_daily_terms_reject_missing_scope_and_wrong_revision():
    from types import SimpleNamespace

    from joseph_mini.daily_securities import _daily_terms

    day = date(2025, 1, 2)
    pin = SimpleNamespace(capability_id="spot-bar", window=SimpleNamespace(start=day, end=day))
    config = SimpleNamespace(universe=[SimpleNamespace(symbol=SYMBOL)], model_dump=dict)
    provider = SimpleNamespace(daily_terms=lambda _: ({SYMBOL: day}, {}))
    with pytest.raises(ValueError, match="cannot verify"):
        _daily_terms(provider, config, pin)
    provider.verified_daily_terms = lambda _: ({SYMBOL: day}, {}, pin)
    assert _daily_terms(provider, config, pin) == ({SYMBOL: day}, {})
    provider.verified_daily_terms = lambda _: ({SYMBOL: day}, {}, None)
    with pytest.raises(ValueError, match="revision mismatch"):
        _daily_terms(provider, config, pin)
    provider.verified_daily_terms = lambda _: ({}, {}, pin)
    with pytest.raises(ValueError, match="incomplete action scope"):
        _daily_terms(provider, config, pin)
    provider.verified_daily_terms = lambda _: ({SYMBOL: day}, {(date(2025, 1, 3), SYMBOL): {}}, pin)
    with pytest.raises(ValueError, match="outside action coverage"):
        _daily_terms(provider, config, pin)


def test_memory_daily_preserves_vendor_levels_and_isolates_auxiliary():
    from zoneinfo import ZoneInfo

    from joseph_mini.daily_securities import index_daily_rows, normalize_daily_rows, publish_daily
    from joseph_mini.portfolio import EpisodeSizing
    from joseph_mini.weights import WeightReplay

    hurdle = "TEST.HURDLE"
    day = date.fromisoformat(DAYS[0])
    stamp = local(DAYS[0], "21:00")
    base = {
        "day": DAYS[0],
        "timestamp": stamp,
        "known_at": stamp,
        "asset_type": "ETF",
        "close": 10.0,
        "volume": 1000,
        "tradable": True,
        "dividend": 0.0,
        "split": 1.0,
        "payment": None,
        "adj_close": 7.0,
    }
    traded = {**base, "symbol": SYMBOL, "subject": SYMBOL, "dividend": 0.25, "payment": DAYS[0]}
    auxiliary = {**base, "symbol": hurdle, "subject": hurdle, "split": 2.0, "adj_close": 8.0}
    admitted = list(
        normalize_daily_rows(
            [traded, auxiliary], (day,), (SYMBOL, hurdle), {}, {}, True, frozenset({hurdle})
        )
    )
    assert [row["adj_close"] for row in admitted] == [7.0, 8.0]
    assert admitted[0]["dividend"] == 0.25 and admitted[0]["payment"] == DAYS[0]
    indexed = index_daily_rows(
        admitted,
        (day,),
        (SYMBOL, hurdle),
        {},
        True,
        frozenset({hurdle}),
        ZoneInfo("America/New_York"),
    )
    replay = WeightReplay((SYMBOL,), "America/New_York", EpisodeSizing(1), 1, "test", None)
    plan = replay.plan_security_day(
        day, indexed[day].values(), None, (), lot_size=1, auxiliary={hurdle}
    )
    assert set(plan.bars[0]) == {SYMBOL}
    source = DailyETF(1)
    source.decide = lambda *_: [(hurdle, 1.0)]
    with pytest.raises(ValueError, match="invalid funded target"):
        publish_daily(source, day, (day,), indexed, 0, True, frozenset({hurdle}))


@pytest.mark.parametrize(
    "field,value",
    [
        ("adj_close", None),
        ("adj_close", 0.0),
        ("adj_close", float("nan")),
        ("split", 2.0),
        ("payment", ...),
        ("tradable", ...),
    ],
)
def test_memory_daily_rejects_missing_values_and_traded_splits(field, value):
    from joseph_mini.daily_securities import normalize_daily_rows

    day = date.fromisoformat(DAYS[0])
    stamp = local(DAYS[0], "21:00")
    row = {
        "day": DAYS[0],
        "symbol": SYMBOL,
        "subject": SYMBOL,
        "timestamp": stamp,
        "known_at": stamp,
        "asset_type": "ETF",
        "close": 10.0,
        "volume": 1000,
        "tradable": True,
        "dividend": 0.0,
        "split": 1.0,
        "payment": None,
        "adj_close": 7.0,
    }
    if value is ...:
        del row[field]
    else:
        row[field] = value
    with pytest.raises(ValueError):
        list(normalize_daily_rows([row], (day,), (SYMBOL,), {}, {}, True, frozenset()))


def test_memory_actions_exclude_auxiliary_from_engine():
    from joseph_mini.portfolio import EpisodeSizing
    from joseph_mini.weights import WeightReplay

    day = date.fromisoformat(DAYS[0])
    hurdle = "TEST.HURDLE"
    stamp = local(DAYS[0], "21:00")
    base = {
        "day": DAYS[0],
        "timestamp": stamp,
        "known_at": stamp,
        "close": 10.0,
        "asset_type": "ETF",
        "volume": 1000,
        "tradable": True,
        "round_up": False,
    }
    rows = [
        dict(base, symbol=SYMBOL, dividend=0.25, split=1, payment=DAYS[0]),
        dict(base, symbol=hurdle, dividend=0.1, split=2, payment=DAYS[0]),
    ]
    replay = WeightReplay((SYMBOL,), "America/New_York", EpisodeSizing(1), 1, "test", None)
    plan = replay.plan_security_day(day, rows, None, (), lot_size=1, auxiliary={hurdle})
    assert set(plan.security_actions) == {SYMBOL}
    assert plan.security_actions[SYMBOL]["payment"] == DAYS[0]


def test_memory_mode_requires_binding_and_protects_auxiliary_across_accounts(monkeypatch):
    from types import SimpleNamespace as NS

    from joseph_mini import daily_securities

    hurdle = "TEST.HURDLE"
    entries = [
        NS(instruments=[SYMBOL], accounts=["first"], auxiliary_signals={"score": [hurdle]}),
        NS(instruments=[SYMBOL], accounts=["second"], auxiliary_signals=None),
    ]
    provider = NS(validate_daily_universe=lambda _: True)
    registration = NS(provider=provider, provider_id="provider", capabilities={"spot-bar"})
    config = NS(
        dal=NS(
            sources={"spot-bar": ["provider"]},
            providers={"provider": {"cache": False}},
            corporate_actions=None,
        ),
        universe=[NS(symbol=SYMBOL), NS(symbol=hurdle)],
        execution="immediate",
        order_owner="mini-reference",
        strategies=entries,
        session_close=None,
        settlement_cutoffs=None,
        trading_gateway=NS(params={"participation": 1}),
        model_dump=dict,
    )
    monkeypatch.setattr(daily_securities, "_admitted_portfolios", lambda *_: True)
    market = daily_securities.admit_security_market(DailyETF(1), config, {"provider": registration})
    assert market is not None
    assert market.memory and market.auxiliary == {hurdle} and not market.listings
    entries[1].instruments = [hurdle]
    with pytest.raises(ValueError, match="read-only auxiliary"):
        daily_securities.admit_security_market(DailyETF(1), config, {"provider": registration})
    entries[1].instruments = [SYMBOL]
    config.dal.providers = {}
    market = daily_securities.admit_security_market(DailyETF(1), config, {"provider": registration})
    assert market is not None and not market.memory


def test_memory_adjusted_closes_are_not_rebased_or_recalculated():
    from joseph_mini.daily_securities import normalize_daily_rows

    calendar = tuple(date.fromisoformat(day) for day in DAYS[:2])
    rows = []
    for day, adjusted in zip(DAYS[:2], (7.0, 11.0), strict=True):
        stamp = local(day, "21:00")
        rows.append(
            {
                "day": day,
                "symbol": SYMBOL,
                "subject": SYMBOL,
                "timestamp": stamp,
                "known_at": stamp,
                "asset_type": "ETF",
                "close": 10.0,
                "volume": 1000,
                "tradable": True,
                "dividend": 0.0,
                "split": 1.0,
                "payment": None,
                "adj_close": adjusted,
            }
        )
    assert [
        row["adj_close"]
        for row in normalize_daily_rows(rows, calendar, (SYMBOL,), {}, {}, True, frozenset())
    ] == [7.0, 11.0]


def test_direct_daily_security_next_close_rejected_before_replay(tmp_path, monkeypatch):
    from joseph_mini.batch import BatchError, run_batch
    from joseph_mini.batch_config import load_config
    from joseph_mini.daily_securities import DailySecurity

    build = env_builder(tmp_path, monkeypatch)
    import weight_stub

    class DirectDailySecurity(DailySecurity):
        def __init__(self, **kwargs):
            super().__init__(DailyETF(1), (SYMBOL,))

        def prepare(self, *args):
            pytest.fail("replay must not start")

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", DirectDailySecurity)
    path = build(rows())
    calls = tmp_path / "provider-calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(calls))
    with pytest.raises(BatchError, match="unsupported timing.*next_close"):
        run_batch(
            load_config(path, start="2025-01-02", end="2025-01-03"),
            base_dir=tmp_path / "work",
            output=tmp_path / "out",
            date_source="cli",
        )
    assert not calls.exists() or set(calls.read_text().splitlines()) <= {
        "construct",
        "authenticate",
        "source",
    }
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("timing", ["same_close", "next_open"])
def test_direct_daily_security_other_timing_is_not_rejected_by_admission(timing):
    from types import SimpleNamespace

    from joseph_mini.daily_securities import DailySecurity, admit_security_market

    direct = DailySecurity(DailyETF(1), (SYMBOL,))
    direct.decision_timing = timing
    assert admit_security_market(direct, SimpleNamespace(universe=None), {}) is None


def test_futures_open_passes_security_admission_unchanged():
    from types import SimpleNamespace

    from joseph_mini.daily_securities import admit_security_market

    strategy = SimpleNamespace(clock="futures_open", decision_timing="next_close")
    assert admit_security_market(strategy, SimpleNamespace(universe=None), {}) is None


def test_reusable_daily_preparation_matches_existing_security():
    from zoneinfo import ZoneInfo

    from joseph_dal import CoverageCell

    from joseph_mini.daily_securities import (
        daily_demands,
        daily_review_days,
        index_daily_rows,
        normalize_daily_rows,
        plan_daily_source,
        publish_daily,
    )

    source = DailyETF(0.75)
    sessions = tuple(date.fromisoformat(day) for day in DAYS[:3])
    events = {(sessions[1], SYMBOL): {"tradable": False, "dividend": 0.5, "payment": DAYS[2]}}
    assert plan_daily_source(source, sessions, (), {}, events, None) == 0
    assert daily_demands(source, sessions, (SYMBOL,), {}, events, sessions[0], sessions[-1]) == {
        CoverageCell("spot-bar", sessions[0], SYMBOL),
        CoverageCell("spot-bar", sessions[2], SYMBOL),
    }
    raw = [
        {
            "day": day,
            "subject": SYMBOL,
            "symbol": SYMBOL,
            "timestamp": local(day, "21:00"),
            "known_at": local(day, "21:00"),
            "close": 10.0,
            "asset_type": "ETF",
            "volume": 100.0,
        }
        for day in (DAYS[0], DAYS[2])
    ]
    normalized = list(
        normalize_daily_rows(raw, sessions, (SYMBOL,), {}, events, False, frozenset())
    )
    indexed = index_daily_rows(
        normalized, sessions, (SYMBOL,), {}, False, frozenset(), ZoneInfo("America/New_York")
    )
    assert indexed[sessions[1]][SYMBOL]["tradable"] is False
    assert indexed[sessions[1]][SYMBOL]["dividend"] == 0.5
    assert daily_review_days(source, sessions, (), sessions) == sessions
    weights, trace = publish_daily(source, sessions[0], sessions, indexed, 0, False, frozenset())
    assert weights == {SYMBOL: 0.5}
    assert trace == {}


def test_daily_review_mapping_and_skipped_decision_records():
    from datetime import datetime

    from joseph_mini.daily_securities import daily_decision_records

    days = tuple(date.fromisoformat(day) for day in DAYS[:3])
    stamp = datetime.fromisoformat(local(DAYS[0], "21:00"))
    records = daily_decision_records(
        days[1], days[0], stamp, [(SYMBOL, 0.75)], {"signal": 1}, (SYMBOL,)
    )
    assert records == [
        {
            "decision_id": f"{days[1]}#0",
            "trading_date": days[0],
            "timestamp": stamp,
            "execution_date": days[1],
            "symbol": SYMBOL,
            "weight": 0.75,
            "target_quantity": None,
            "inputs": {"signal": 1, "skipped_suspended": [SYMBOL]},
        }
    ]


def test_etf_uses_shared_funding_security_plans_and_engine(batch, monkeypatch):
    from joseph_mini.portfolio import SessionFunding
    from joseph_mini.trading.day_engine import TradingDayEngine
    from joseph_mini.trading.sizing import WholeLots
    from joseph_mini.weights import WeightReplay

    calls = {"funding": 0, "plans": 0, "engine": []}
    allocate = SessionFunding.allocate
    plan_security = WeightReplay.plan_security_day
    replay_day = TradingDayEngine.replay_batch_day

    def capture_funding(self, states):
        calls["funding"] += 1
        return allocate(self, states)

    def capture_plan(self, *args, **kwargs):
        calls["plans"] += 1
        return plan_security(self, *args, **kwargs)

    def capture_engine(self, **kwargs):
        calls["engine"].append(kwargs)
        return replay_day(self, **kwargs)

    monkeypatch.setattr(SessionFunding, "allocate", capture_funding)
    monkeypatch.setattr(WeightReplay, "plan_security_day", capture_plan)
    monkeypatch.setattr(TradingDayEngine, "replay_batch_day", capture_engine)
    assert batch() == 0
    assert calls["funding"] == calls["plans"] == len(calls["engine"]) == len(DAYS)
    assert all(call["funded"] and isinstance(call["sizer"], WholeLots) for call in calls["engine"])
    assert calls["engine"][0]["portfolio_transfer"] == 1000
    assert all("security_actions" in call and call["lot_size"] == 1 for call in calls["engine"])


def test_security_admission_uses_declared_tick_name():
    from types import SimpleNamespace as NS

    from joseph_mini.daily_securities import admit_security_market, daily_demands

    class RenamedETF(DailyETF):
        clock = "renamed_daily"

    strategy = RenamedETF(1)
    day = date.fromisoformat(DAYS[0])
    strategy.plan([day], [])
    provider = NS(validate_daily_universe=lambda config: True)
    providers = {
        "fixture": NS(provider=provider, provider_id="fixture", capabilities={strategy.clock})
    }
    config = NS(
        universe=[NS(symbol=SYMBOL)],
        dal=NS(sources={strategy.clock: ["fixture"]}, providers={}, corporate_actions=None),
        execution="immediate",
        order_owner="mini-reference",
        strategies=[NS(instruments=[SYMBOL], auxiliary_signals=None)],
        portfolios=[NS(klass="EqualNotional")],
        session_close=None,
        settlement_cutoffs=None,
        trading_gateway=NS(params={"participation": 1.0}),
        model_dump=dict,
    )
    market = admit_security_market(strategy, config, providers)
    assert market is not None and market.symbols == (SYMBOL,)
    assert daily_demands(strategy, (day,), (SYMBOL,), {}, {}, day, day) == {
        CoverageCell(strategy.clock, day, SYMBOL)
    }


def test_renamed_daily_clock_keeps_funded_economics(batch, tmp_path):
    assert batch(clock_capability="renamed_daily") == 0
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    assert [row["fill_quantity"] for row in tables["fills"].to_pylist()] == [50, 50]
    assert [row["equity"] for row in tables["daily"].to_pylist()] == [1000, 1000, 1000, 2000]


def test_spot_costs_without_futures_terms(batch):
    assert batch() == 0


@pytest.mark.parametrize("kind", ["tradable_spot", "etf", "index"])
def test_securities_cost_context_matches_declared_kind(batch, monkeypatch, kind):
    from joseph_mini.batch_admission import AdmissionState

    if kind != "etf":
        monkeypatch.setattr(DailyETF, "instrument_kind", kind)
    original = AdmissionState.admit_cached
    seen = []

    def capture(self, capability, *args, **kwargs):
        if capability == "execution-costs":
            context = kwargs["context"]
            seen.append(context.instrument_kind)
            assert context.contract_binding is None
        assert capability != "future-contract-catalog"
        return original(self, capability, *args, **kwargs)

    monkeypatch.setattr(AdmissionState, "admit_cached", capture)
    assert batch() == 0
    assert seen and set(seen) == {kind}


# --- Controlled DAL four-role manifest fixtures (synthetic, not vendor proof) ---
from datetime import datetime

MS_DAYS = ("2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09")
MS_SYMS = ("NYSE_ARCA.A", "NYSE_ARCA.B")


class ManifestScripted(Scripted):
    """Scripted daily target strategy for controlled manifest fixtures."""

    primary_instrument = MS_SYMS[0]
    security_events: ClassVar[dict] = {}

    def decide(self, as_of, view):
        self.trace.append({"as_of": as_of, "rows": len(list(view.rows(self.clock)))})
        return list(self.weight[as_of.date().isoformat()].items())


def _ts(day_str: str) -> datetime:
    return datetime.fromisoformat(local(day_str, "21:00"))


def _build_controlled_manifest(
    tmp_path,
    monkeypatch,
    *,
    pre_adjusted: bool = False,
    omit_status_symbol: str | None = None,
    omit_status_role: bool = False,
    status_error: str | None = None,
    open_offset: float = 0.0,
    daily_volume: float = 1_000_000.0,
):
    """Persist four controlled fixture roles through real DAL receipts and a pinned bundle.

    These rows are synthetic controlled inputs; they never claim CNE vendor-native
    corporate-action or status evidence.
    """
    import sys
    from types import ModuleType

    from joseph_dal import role_from_preflight_manifest, write_bundle_manifest
    from joseph_dal.batch import select_preflight
    from joseph_dal.row_provider import RowProviderFactory, RowProviderSpec
    from joseph_dal.schemas import default_registry

    d0, d1, d2, d3 = (date.fromisoformat(d) for d in MS_DAYS)
    prices_a = {d0: 10.0, d1: 10.0, d2: 9.8, d3: 9.8}
    prices_b = {d0: 10.0, d2: 10.0, d3: 10.0}  # no B bar on halt day D1

    bar_fields = (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "asset_type",
        "tradable",
    )
    spot_rows = []
    for symbol, book in ((MS_SYMS[0], prices_a), (MS_SYMS[1], prices_b)):
        for day, close in book.items():
            ts = _ts(day.isoformat())
            row = {
                "day": day,
                "symbol": symbol,
                "subject": symbol,
                "open": close + open_offset,
                "high": close + 0.1,
                "low": close - 0.1,
                "close": close,
                "volume": daily_volume,
                "amount": close * daily_volume,
                "asset_type": "ETF",
                "tradable": True,
                "timestamp": ts,
                "known_at": ts,
                "field_known_at": {"close": ts, "amount": ts},
            }
            if pre_adjusted and symbol == MS_SYMS[0] and day == d2:
                row["adj_close"] = 5.0
            spot_rows.append(row)

    cal_rows = [
        {
            "day": date.fromisoformat(d),
            "is_trading": True,
            "timestamp": _ts(d),
            "known_at": _ts(d),
            "field_known_at": {"is_trading": _ts(d)},
        }
        for d in MS_DAYS
    ]

    action_rows = [
        {
            "day": d1,
            "symbol": MS_SYMS[0],
            "event_id": "controlled-div-1",
            "event_type": "dividend",
            "publication_date": d1,
            "ex_date": d2,
            "payment_date": d3,
            "cash_dividend": 0.5,
            "timestamp": _ts(d1.isoformat()),
            "known_at": _ts(d1.isoformat()),
            "field_known_at": {
                "event_type": _ts(d1.isoformat()),
                "publication_date": _ts(d1.isoformat()),
                "cash_dividend": _ts(d1.isoformat()),
            },
        }
    ]

    status_rows = []
    for symbol in MS_SYMS:
        if symbol == omit_status_symbol:
            continue
        for day_str in MS_DAYS:
            day = date.fromisoformat(day_str)
            tradable = not (symbol == MS_SYMS[1] and day == d1)
            ts = _ts(day_str)
            if symbol == MS_SYMS[0] and day == d1:
                if status_error == "missing":
                    continue
                if status_error == "late":
                    ts = datetime.fromisoformat(local(day_str, "21:01"))
            status_rows.append(
                {
                    "day": day,
                    "symbol": symbol,
                    "listing_date": d0,
                    "listed": True,
                    "tradable": tradable,
                    "timestamp": ts,
                    "known_at": ts,
                    "field_known_at": dict.fromkeys(("listing_date", "listed", "tradable"), ts),
                }
            )

    role_specs = [
        (
            "spot-bar",
            "controlled_spot_price",
            spot_rows,
            bar_fields,
            ("close", "amount"),
            lambda r: CoverageCell("spot-bar", _day_of(r["day"]), r["symbol"]),
        ),
        (
            "trading-calendar",
            "controlled_calendar",
            cal_rows,
            ("is_trading",),
            ("is_trading",),
            lambda r: CoverageCell("trading-calendar", _day_of(r["day"]), None),
        ),
        (
            "corporate-action",
            "controlled_corporate_action",
            action_rows,
            (
                "event_id",
                "event_type",
                "publication_date",
                "ex_date",
                "payment_date",
                "cash_dividend",
            ),
            ("event_type", "publication_date", "ex_date", "payment_date", "cash_dividend"),
            lambda r: CoverageCell("corporate-action", _day_of(r["publication_date"]), r["symbol"]),
        ),
        (
            "security-status",
            "controlled_security_status",
            status_rows,
            ("listing_date", "listed", "tradable"),
            (),
            lambda r: CoverageCell("security-status", _day_of(r["day"]), r["symbol"]),
        ),
    ]

    sources = {}
    factories = []
    roles = {}
    fetch_calls: list = []
    for cap, pid, rows_data, fields, pit_fields, key_fn in role_specs:
        sources[cap] = [pid]
        if omit_status_role and cap == "security-status":
            continue

        def make_create(
            rows_fixed=rows_data,
            key_fixed=key_fn,
            f_fixed=fields,
            pf_fixed=pit_fields,
            cap_fixed=cap,
            pid_fixed=pid,
        ):
            def create():
                def fetch(cells):
                    fetch_calls.append((cap_fixed, tuple(sorted(str(c.symbol) for c in cells))))
                    return [r for r in rows_fixed if key_fixed(r) in cells]

                return RowProviderSpec(
                    provider_id=pid_fixed,
                    capability_id=cap_fixed,
                    fields=f_fixed,
                    pit_fields=pf_fixed,
                    cell_key=key_fixed,
                    fetch=fetch,
                    source_identity=f"controlled.{cap_fixed}",
                    transports=("file",),
                    supported_intervals=(),
                )

            return create

        factory = RowProviderFactory(pid, cap, make_create())
        factories.append(factory)
        spec = factory.create()
        from joseph_dal.row_registration import register_row_provider

        reg = register_row_provider(spec, registry=default_registry())
        demand_cells = {key_fn(r) for r in rows_data}
        _, pre = select_preflight(
            demand_cells,
            [pid],
            {pid: reg},
            work_dir=tmp_path / f"seed-{cap}",
            cache_dir=None,
            provider_settings={pid: {"location": str(tmp_path / "receipt-store")}},
            persist_manifest=True,
        )
        roles[cap] = role_from_preflight_manifest(pre.manifest)

    bundle_ref = write_bundle_manifest(tmp_path / "bundle.json", roles)
    module = ModuleType("controlled_sec_manifest_plugin")
    module.DAL_PROVIDERS = {f.provider_id: f for f in factories}
    module.STRATEGIES = {"ManifestScripted": ManifestScripted}
    module.FACTORS = {}
    monkeypatch.setitem(sys.modules, "controlled_sec_manifest_plugin", module)

    weights = {
        MS_DAYS[0]: {MS_SYMS[0]: 1.0, MS_SYMS[1]: 0.0},
        MS_DAYS[1]: {MS_SYMS[0]: 0.5, MS_SYMS[1]: 0.5},
        MS_DAYS[2]: {MS_SYMS[0]: 0.5, MS_SYMS[1]: 0.5},
        MS_DAYS[3]: {MS_SYMS[0]: 0.5, MS_SYMS[1]: 0.5},
    }
    cfg = {
        "start": MS_DAYS[0],
        "end": MS_DAYS[-1],
        "plugins": ["controlled_sec_manifest_plugin"],
        "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 100_000}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "ManifestScripted",
                "params": {"weight": weights, "symbols": list(MS_SYMS), "warmup": 0},
            }
        ],
        "universe": [{"symbol": s, "name": "Controlled ETF"} for s in MS_SYMS],
        "trading_gateway": {
            "klass": "NaiveBarGateway",
            "params": {
                "participation": 1.0,
                "commission_bp": 0,
                "fill_timing": "next_close",
                "bar_class": "daily",
            },
        },
        "dal": {
            "manifest": {"path": str(bundle_ref.path), "sha256": bundle_ref.sha256},
            "sources": sources,
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    return cfg_path, bundle_ref, fetch_calls


def _day_of(value):
    return date.fromisoformat(value) if isinstance(value, str) else value


def test_manifest_security_prepare_run_eight_tables_dividend_and_suspension(tmp_path, monkeypatch):
    cfg_path, _ref, _calls = _build_controlled_manifest(tmp_path, monkeypatch)
    out_dir = tmp_path / "out"
    assert main(["batch", "--path-config", str(cfg_path), "--prepare-only"]) == 0
    assert main(["batch", "--path-config", str(cfg_path), "--dir-output", str(out_dir)]) == 0
    result = read_results(out_dir)
    tables = result.instances["strategy-1"].tables
    for name in (
        "daily",
        "positions",
        "fills",
        "ledger",
        "orders",
        "allocations",
        "actions",
        "decisions",
    ):
        assert name in tables, f"missing table {name}; have {sorted(tables)}"
    daily = tables["daily"].to_pylist()
    assert len(daily) == 4
    ledger = tables["ledger"].to_pylist()
    div_cash = [r for r in ledger if r["entry_type"] == "DIVIDEND"]
    assert len(div_cash) == 1
    assert str(div_cash[0]["trading_date"]) == MS_DAYS[3]
    assert div_cash[0]["amount"] > 0

    fills = tables["fills"].to_pylist()
    orders = tables["orders"].to_pylist()
    assert not any(
        str(f["trading_date"]) == MS_DAYS[1] and f["symbol"] == MS_SYMS[1] for f in fills
    )
    assert not any(
        str(o["trading_date"]) == MS_DAYS[1] and o["symbol"] == MS_SYMS[1] for o in orders
    )
    skipped = [
        json.loads(r["payload"]).get("skipped_suspended", [])
        for r in tables["decisions"].to_pylist()
        if str(r["execution_date"]) == MS_DAYS[1]
    ]
    assert any(MS_SYMS[1] in s for s in skipped)

    action_rows = tables["actions"].to_pylist()
    assert isinstance(action_rows, list)


def test_manifest_security_no_proprietary_methods_and_raw_price_once_adjustment(
    tmp_path, monkeypatch
):
    cfg_path, _ref, _calls = _build_controlled_manifest(tmp_path, monkeypatch)
    from joseph_mini.batch_config import load_config

    cfg = load_config(cfg_path, start=MS_DAYS[0], end=MS_DAYS[-1])
    from joseph_dal.schemas import default_registry as dal_default_registry

    providers = joseph_batch.discover_batch_providers(
        [__import__("sys").modules["controlled_sec_manifest_plugin"]],
        provider_ids={p for ids in cfg.dal.sources.values() for p in ids},
        provider_settings=cfg.dal.providers,
        schemas=dal_default_registry(),
    )
    # Plain provider registrations have none of the proprietary action/universe methods.
    for pid in cfg.dal.sources["spot-bar"]:
        prov = providers[pid].provider
        for attr in ("verified_daily_terms", "daily_terms", "validate_daily_universe"):
            assert not hasattr(prov, attr)

    strategy = ManifestScripted(
        {d: {MS_SYMS[0]: 1.0} for d in MS_DAYS},
        MS_SYMS,
    )
    market = joseph_batch.admit_security_strategy(strategy, cfg, providers, base_dir=tmp_path)
    assert market is not None and market.manifest_mode is True
    assert market.listings == {s: date.fromisoformat(MS_DAYS[0]) for s in MS_SYMS}
    ex_ev = market.security_events[(date.fromisoformat(MS_DAYS[2]), MS_SYMS[0])]
    assert ex_ev["dividend"] == 0.5
    assert isinstance(ex_ev["payment"], str) and date.fromisoformat(
        ex_ev["payment"]
    ) == date.fromisoformat(MS_DAYS[3])
    assert market.security_events[(date.fromisoformat(MS_DAYS[1]), MS_SYMS[1])]["tradable"] is False

    market.plan_source(strategy, [date.fromisoformat(d) for d in MS_DAYS], [])
    # Convert day to datetime.date to verify date-typed DAL days work alongside ISO strings.
    price_rows = []
    for d, sym, close in (
        (MS_DAYS[0], MS_SYMS[0], 10.0),
        (MS_DAYS[1], MS_SYMS[0], 10.0),
        (MS_DAYS[2], MS_SYMS[0], 9.8),
        (MS_DAYS[3], MS_SYMS[0], 9.8),
    ):
        ts = _ts(d)
        price_rows.append(
            {
                "day": date.fromisoformat(d),
                "symbol": sym,
                "subject": sym,
                "close": close,
                "volume": 1000.0,
                "asset_type": "ETF",
                "timestamp": ts.isoformat(),
                "known_at": ts.isoformat(),
            }
        )
    normalized = list(
        __import__(
            "joseph_mini.daily_securities", fromlist=["normalize_daily_rows"]
        ).normalize_daily_rows(
            price_rows,
            [date.fromisoformat(d) for d in MS_DAYS],
            (MS_SYMS[0],),
            {MS_SYMS[0]: market.listings[MS_SYMS[0]]},
            {k: v for k, v in market.security_events.items() if k[1] == MS_SYMS[0]},
            False,
            frozenset(),
            raw_price_only=True,
        )
    )
    assert [round(r["close"], 6) for r in normalized] == [10.0, 10.0, 9.8, 9.8]
    adj = [r["adj_close"] for r in normalized]
    assert adj[1] == pytest.approx(adj[0])
    assert adj[2] > adj[1]
    assert adj[3] == pytest.approx(adj[2])


def test_manifest_security_rejects_pre_adjusted_missing_status_and_bad_digest(
    tmp_path, monkeypatch
):
    cfg_path, _ref, _ = _build_controlled_manifest(tmp_path / "adj", monkeypatch, pre_adjusted=True)
    assert (
        main(["batch", "--path-config", str(cfg_path), "--dir-output", str(tmp_path / "adj-out")])
        != 0
    )

    cfg2, _ref2, _ = _build_controlled_manifest(
        tmp_path / "miss", monkeypatch, omit_status_symbol=MS_SYMS[1]
    )
    assert (
        main(["batch", "--path-config", str(cfg2), "--dir-output", str(tmp_path / "miss-out")]) != 0
    )

    cfg3, _ref3, _ = _build_controlled_manifest(
        tmp_path / "norole", monkeypatch, omit_status_role=True
    )
    assert (
        main(["batch", "--path-config", str(cfg3), "--dir-output", str(tmp_path / "norole-out")])
        != 0
    )

    cfg4, ref4, _ = _build_controlled_manifest(tmp_path / "tamper", monkeypatch)
    bundle_path = ref4.path
    bundle_path.write_bytes(bundle_path.read_bytes() + b" ")
    assert (
        main(["batch", "--path-config", str(cfg4), "--dir-output", str(tmp_path / "tamper-out")])
        != 0
    )


def test_non_manifest_corporate_actions_config_unchanged(tmp_path, monkeypatch):
    # Legacy non-manifest path still consumes provider terms and CorporateActionsConfig rules.
    listings = {s: date.fromisoformat(MS_DAYS[0]) for s in MS_SYMS}
    from joseph_mini.daily_securities import _daily_terms

    provider = type("LegacyProv", (), {"daily_terms": lambda self, cfg: (listings, {})})()
    got = _daily_terms(provider, type("Cfg", (), {"model_dump": lambda self: {}})())
    assert got[0] == listings


def test_manifest_security_work_dir_reuse_and_zero_temp_leak(tmp_path, monkeypatch):
    import tempfile

    from joseph_dal.schemas import default_registry as dal_default_registry

    from joseph_mini.batch_config import load_config

    cfg_path, _ref, _calls = _build_controlled_manifest(tmp_path, monkeypatch)
    cfg = load_config(cfg_path, start=MS_DAYS[0], end=MS_DAYS[-1])
    providers = joseph_batch.discover_batch_providers(
        [__import__("sys").modules["controlled_sec_manifest_plugin"]],
        provider_ids={p for ids in cfg.dal.sources.values() for p in ids},
        provider_settings=cfg.dal.providers,
        schemas=dal_default_registry(),
    )
    strategy = ManifestScripted({d: {MS_SYMS[0]: 1.0} for d in MS_DAYS}, MS_SYMS)

    leak_tmp = tmp_path / "isolated-tmp"
    leak_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(leak_tmp))

    market_auto = joseph_batch.admit_security_strategy(strategy, cfg, providers, base_dir=tmp_path)
    assert market_auto is not None and market_auto.manifest_mode is True
    assert list(leak_tmp.iterdir()) == [], (
        f"temporary directory leaked: {[p.name for p in leak_tmp.iterdir()]}"
    )

    reuse_work = tmp_path / "caller-work"
    reuse_work.mkdir()
    marker = reuse_work / "keep.txt"
    marker.write_text("caller owned")
    market_reuse = joseph_batch.admit_security_strategy(
        strategy, cfg, providers, base_dir=tmp_path, work_dir=reuse_work
    )
    assert market_reuse is not None
    assert reuse_work.exists() and marker.read_text() == "caller owned"
    assert (reuse_work / "security-roles").is_dir()
    assert list(leak_tmp.iterdir()) == []


def test_manifest_security_skips_raising_proprietary_methods_negative_control(
    tmp_path, monkeypatch
):
    from joseph_dal.schemas import default_registry as dal_default_registry

    import joseph_mini.daily_securities as ds
    from joseph_mini.batch_config import load_config

    cfg_path, _ref, _calls = _build_controlled_manifest(tmp_path, monkeypatch)
    cfg = load_config(cfg_path, start=MS_DAYS[0], end=MS_DAYS[-1])
    providers = joseph_batch.discover_batch_providers(
        [__import__("sys").modules["controlled_sec_manifest_plugin"]],
        provider_ids={p for ids in cfg.dal.sources.values() for p in ids},
        provider_settings=cfg.dal.providers,
        schemas=dal_default_registry(),
    )
    price_reg = providers[cfg.dal.sources["spot-bar"][0]]
    called: list[str] = []

    def exploding_terms(*args, **kwargs):
        called.append("proprietary")
        raise RuntimeError("proprietary terms method must not run in manifest mode")

    monkeypatch.setattr(
        price_reg.provider, "daily_terms", staticmethod(exploding_terms), raising=False
    )
    monkeypatch.setattr(
        price_reg.provider, "verified_daily_terms", staticmethod(exploding_terms), raising=False
    )

    def exploding_helper(*args, **kwargs):
        called.append("_daily_terms")
        raise RuntimeError("_daily_terms must not be called in manifest mode")

    monkeypatch.setattr(ds, "_daily_terms", exploding_helper)
    strategy = ManifestScripted({d: {MS_SYMS[0]: 1.0} for d in MS_DAYS}, MS_SYMS)
    market = ds.admit_security_strategy(strategy, cfg, providers, base_dir=tmp_path)
    assert market is not None and market.manifest_mode is True
    assert market.listings and market.security_events
    assert called == []


def test_manifest_with_corporate_actions_config_rejected_before_data_access(tmp_path, monkeypatch):
    from joseph_mini.batch_config import load_config

    cfg_path, _ref, fetch_calls = _build_controlled_manifest(tmp_path, monkeypatch)
    raw = yaml.safe_load(cfg_path.read_text())
    raw["dal"]["corporate_actions"] = {"source": "spot-bar"}
    path = tmp_path / "conflict-config.yaml"
    path.write_text(yaml.safe_dump(raw))

    before = len(fetch_calls)
    with pytest.raises(ValueError, match="corporate actions") as info:
        load_config(path, start=MS_DAYS[0], end=MS_DAYS[-1])
    assert "corporate actions" in str(info.value)
    assert main(["batch", "--path-config", str(path), "--prepare-only"]) != 0
    assert len(fetch_calls) == before


@pytest.mark.parametrize("status_error", ["missing", "late"])
def test_manifest_requires_status_by_each_session_close(tmp_path, monkeypatch, status_error):
    path, _, _ = _build_controlled_manifest(tmp_path, monkeypatch, status_error=status_error)
    assert main(["batch", "--path-config", str(path), "--prepare-only"]) != 0
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) != 0


def test_manifest_security_roles_recorded_in_admission_and_provenance(tmp_path, monkeypatch):
    from pathlib import Path

    from joseph_mini.batch_config import load_config

    cfg_path, _ref, _calls = _build_controlled_manifest(tmp_path, monkeypatch)
    captured = []
    original = joseph_batch.admit_security_strategy

    def spy_admit(*args, **kwargs):
        captured.append((kwargs.get("work_dir"), kwargs.get("admission_state")))
        return original(*args, **kwargs)

    monkeypatch.setattr(joseph_batch, "admit_security_strategy", spy_admit)

    out = tmp_path / "out"
    assert main(["batch", "--path-config", str(cfg_path), "--dir-output", str(out)]) == 0
    assert len(captured) == 1
    work_dir, state = captured[0]
    assert work_dir is not None and state is not None
    assert not Path(work_dir).exists()

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    provenance = manifest["instances"][0]["provenance"]
    for role in ("security-status", "corporate-action"):
        entries = [item for item in provenance if item.get("capability") == role]
        assert len(entries) == 1
        assert entries[0]["revisions"]

    report = joseph_batch.run_batch(
        load_config(cfg_path, start=MS_DAYS[0], end=MS_DAYS[-1]),
        base_dir=tmp_path / "prepare-work",
        date_source="cli",
        prepare_only=True,
    )
    assert report["status"] == "prepared"
    for role in ("security-status", "corporate-action"):
        assert report["capabilities"][role]["cells"] > 0
        assert report["capabilities"][role]["revisions"]
        assert "source_counters" in report["capabilities"][role]


def test_security_reviews_are_not_published_during_preparation(monkeypatch):
    from datetime import date
    from types import SimpleNamespace

    import joseph_mini.daily_securities as daily

    day = date(2025, 1, 2)
    monkeypatch.setattr(daily, "daily_review_days", lambda *args: (day,))
    monkeypatch.setattr(daily, "publish_daily", lambda *args: pytest.fail("published early"))
    published, executions = daily.prepare_security_reviews(
        object(), SimpleNamespace(warmup=()), (day,), (day,)
    )
    assert published == frozenset({day})
    assert executions is None
    warmup = date(2024, 12, 31)
    monkeypatch.setattr(daily, "daily_review_days", lambda *args: (warmup, day))
    reviews, initial = daily.prepare_security_reviews(
        object(), SimpleNamespace(warmup=(warmup,)), (day,), (warmup, day)
    )
    assert reviews == frozenset({warmup, day})
    assert initial == warmup


@pytest.mark.parametrize("fill_timing", ["same_close", "next_close", "next_open"])
def test_composed_daily_decisions_follow_gateway_submission(tmp_path, monkeypatch, fill_timing):
    import sys

    from joseph_trading_gw_bar import BarGateway
    from test_composed_decision import ROLES_MODULE, document, strategy

    from joseph_mini.decision_host import ComposedDecision

    path, _, _ = _build_controlled_manifest(
        tmp_path,
        monkeypatch,
        open_offset=-0.05,
        daily_volume=1.0 if fill_timing == "next_open" else 1_000_000.0,
    )
    cfg = yaml.safe_load(path.read_text())
    (tmp_path / "composed_roles.py").write_text(ROLES_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    doc = document()
    cfg.update(
        {k: doc[k] for k in ("decision_path", "mode", "timezone", "factors", "signal_generators")}
    )
    monkeypatch.delattr(sys.modules["controlled_sec_manifest_plugin"], "FACTORS")
    cfg["plugins"].append("composed_roles")
    cfg["accounts"][0]["lot_size"] = 1
    cfg["portfolios"] = [{"id": "p", "klass": "Equal"}]
    cfg["strategies"] = [
        strategy(klass="TestSelectAll", params={}, signals=[], instruments=list(MS_SYMS))
    ]
    cfg["factors"] = []
    cfg["signal_generators"] = []
    cfg["trading_gateway"]["params"].update(
        fill_timing=fill_timing, bar_class="daily", participation=1.0
    )
    supports_opening = False
    if fill_timing == "next_open":
        cfg["trading_gateway"]["params"].pop("participation")
        cfg["trading_sessions"] = {
            "timezone": "America/New_York",
            "windows": [{"start": "09:30", "end": "16:00"}],
        }
        try:
            effective = BarGateway.validate_params(cfg["trading_gateway"]["params"])
        except ValueError:
            effective = {}
        supports_opening = effective.get("accepts_opening_points") is True
    path.write_text(yaml.safe_dump(cfg))
    if fill_timing == "next_open" and not supports_opening:
        assert (
            main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) != 0
        )
        assert not (tmp_path / "out").exists()
        return
    events = []
    commands = []
    decide, submit = ComposedDecision.decide, BarGateway.submit

    def record_decide(self, as_of, view):
        events.append(("decide", as_of.date()))
        return decide(self, as_of, view)

    def record_submit(self, command):
        events.append(("submit", command.as_of.date()))
        commands.append(command)
        return submit(self, command)

    monkeypatch.setattr(ComposedDecision, "decide", record_decide)
    monkeypatch.setattr(BarGateway, "submit", record_submit)
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    first = next(i for i, event in enumerate(events) if event[0] == "submit")
    assert events[first - 1][0] == "decide"
    assert events[first - 1][1] == events[first][1]
    assert any(kind == "decide" and day > events[first][1] for kind, day in events[first + 1 :])
    result = read_results(tmp_path / "out")
    manifest = result.manifest["instances"][0]
    assert manifest["decision_timing"] is None
    assert manifest["look_ahead_sensitive"] is None
    tables = result.instances["decision"].tables
    order_rows = tables["orders"].to_pylist()
    command_ids = [command.order_id for command in commands]
    assert len(command_ids) == len(set(command_ids)) == len(order_rows)
    assert set(command_ids) == {row["order_id"] for row in order_rows}
    orders = {row["order_id"]: row for row in order_rows}
    fills = {row["order_id"]: row for row in tables["fills"].to_pylist()}
    command = commands[0]
    order, fill = orders[command.order_id], fills[command.order_id]
    assert order["submitted_at"][:10] == str(command.as_of.date())
    fill_day = date.fromisoformat(fill["timestamp"][:10])
    if fill_timing == "same_close":
        assert fill_day == command.as_of.date()
    else:
        trading_days = [date.fromisoformat(day) for day in MS_DAYS]
        assert fill_day == trading_days[trading_days.index(command.as_of.date()) + 1]
    if fill_timing == "next_open":
        assert fill["fill_price"] == pytest.approx(9.95)
        assert fill["timestamp"] == "2025-01-07T14:30:00"
        assert fill["fill_quantity"] == order["quantity"] == 5000.0
        assert order["status"] == "FILLED"


def test_daily_opening_point_uses_raw_open_and_skips_halt():
    from datetime import datetime, time
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from joseph_mini.daily_securities import SecurityMarket, plan_security_engine_day

    day = date(2025, 1, 2)
    zone = ZoneInfo("America/New_York")
    row = {
        "open": 9.95,
        "high": 10.1,
        "low": 9.9,
        "close": 10.0,
        "volume": 1000,
        "timestamp": datetime(2025, 1, 2, 16, tzinfo=zone),
    }
    market = SecurityMarket(
        ("NYSE.A", "NYSE.B"),
        {},
        {},
        False,
        frozenset(),
        None,
        1,
        rows={day: {"NYSE.A": row, "NYSE.B": {**row, "tradable": False}}},
        opening_sessions=SimpleNamespace(
            timezone="America/New_York",
            windows=[
                SimpleNamespace(start=time(13), previous_evening=False),
                SimpleNamespace(start=time(9, 30), previous_evening=False),
            ],
        ),
    )
    from joseph_mini.trading.models import Bar

    bar = Bar(symbol="NYSE.A", trading_date=day, open_time=row["timestamp"], **row)
    halted = Bar(symbol="NYSE.B", trading_date=day, open_time=row["timestamp"], **row)
    replay = SimpleNamespace(
        plan_security_day=lambda *args, **kwargs: SimpleNamespace(
            bars=[{"NYSE.A": bar, "NYSE.B": halted}]
        ),
        _local=lambda x: x,
    )

    def plan():
        return plan_security_engine_day(
            market, day, None, None, (day,), (), replay, finalize=False, transfer=0
        )[0]

    point = plan().contract_bars[0]["NYSE.A"]
    assert set(plan().contract_bars[0]) == {"NYSE.A"}
    assert point.timestamp == point.open_time == datetime(2025, 1, 2, 9, 30, tzinfo=zone)
    assert point.is_opening_point is True
    assert (point.open, point.high, point.low, point.close, point.volume) == (
        9.95,
        9.95,
        9.95,
        9.95,
        0,
    )
    row.pop("high")
    with pytest.raises(ValueError, match="raw OHLC"):
        plan()
    market.opening_sessions = None
    assert plan().contract_bars is None


def test_research_manifest_warning_prepare_and_replay(tmp_path, monkeypatch, capsys):
    cfg_path, ref, _ = _build_controlled_manifest(tmp_path, monkeypatch)
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["dal"]["research_inputs"] = {
        "source": "synthetic",
        "reason": "illustrative simulated timing; fixture includes publication clocks",
        "scope": "corporate actions",
        "manifest_sha256": ref.sha256,
    }
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert main(["batch", "--path-config", str(cfg_path), "--prepare-only"]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert captured.err.count("WARNING: research_inputs_low_quality") == 1
    assert report["warnings"][0]["quality"] == "low"
    out = tmp_path / "research-out"
    assert main(["batch", "--path-config", str(cfg_path), "--dir-output", str(out)]) == 0
    assert capsys.readouterr().err.count("WARNING: research_inputs_low_quality") == 1
    result = read_results(out)
    instance = result.instances["strategy-1"]
    warning = next(
        w for w in instance.summary["warnings"] if w["code"] == "research_inputs_low_quality"
    )
    assert warning["manifest_sha256"] == ref.sha256
    assert any(w["code"] == "window_end_open_positions" for w in instance.summary["warnings"])
    dividends = [r for r in instance.tables["ledger"].to_pylist() if r["entry_type"] == "DIVIDEND"]
    assert len(dividends) == 1
    assert dividends[0]["amount"] == 5000.0


def test_fractional_split_cash_batch(basket):
    decisions = {day: None for day in DAYS}
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    event = {
        "split": 0.5,
        "round_up": False,
        "fractional_cash_price": 20,
        "fractional_cash_payment": DAYS[2],
        "fractional_cash_basis": "scenario",
    }
    prices = {(day, BASKET[0]): 10 if day == DAYS[0] else 20 for day in DAYS}
    rc, result, captured = basket(
        decisions,
        prices,
        capital=1010,
        bp=0,
        events={(DAYS[1], BASKET[0]): event},
        fill_timing="same_close",
    )
    assert rc == 0
    tables = result.instances["strategy-1"].tables
    assert all(
        tables[name].num_rows
        for name in ("decisions", "orders", "fills", "positions", "ledger", "daily")
    )
    assert [
        (row["symbol"], row["fill_quantity"], row["fill_price"])
        for row in tables["fills"].to_pylist()
    ] == [(BASKET[0], 101, 10)]
    positions = tables["positions"].to_pylist()
    assert [(row["quantity"], row["avg_price"]) for row in positions] == [
        (101, 10),
        (50, 20),
        (50, 20),
        (50, 20),
    ]
    daily = tables["daily"].to_pylist()
    assert [
        (row["positions_value"], row["receivable"], row["cash"], row["equity"]) for row in daily[1:]
    ] == [(1000, 10, 0, 1010), (1000, 0, 10, 1010), (1000, 0, 10, 1010)]
    assert json.loads(daily[1]["corporate_actions"])[0]["basis"] == "scenario"
    before, after, later = (captured[i][1] for i in (1, 2, 3))
    assert (before.positions[0].quantity, before.positions[0].avg_price) == (50, 20)
    assert (before.market_value, before.receivables, before.cash, before.capital) == (
        1000,
        10,
        0,
        1010,
    )
    assert (after.receivables, after.cash, after.capital) == (0, 10, 1010)
    assert (later.receivables, later.cash, later.capital) == (0, 10, 1010)
    entries = tables["ledger"].to_pylist()
    assert [
        (entry["entry_type"], entry["amount"])
        for entry in entries
        if entry["entry_type"] == "SPLIT_CASH"
    ] == [("SPLIT_CASH", 10)]
    assert (
        result.run["strategies"][0]["identity"]["fractional_cash_terms"][0]["basis"] == "scenario"
    )
    assert any(
        action["action"] == "split_cash_accrued" and action["basis"] == "scenario"
        for action in before.corporate_actions
    )
    assert any(
        action["action"] == "split_cash_paid" and action["basis"] == "scenario"
        for action in after.corporate_actions
    )


@pytest.mark.parametrize(
    "event",
    [
        {"split": 0.5, "round_up": False, "fractional_cash_price": 20},
        {
            "split": 0.5,
            "round_up": False,
            "fractional_cash_price": 20,
            "fractional_cash_payment": DAYS[2],
            "fractional_cash_basis": "unknown",
        },
        {
            "split": 2,
            "round_up": False,
            "fractional_cash_price": 20,
            "fractional_cash_payment": DAYS[2],
            "fractional_cash_basis": "scenario",
        },
        {
            "split": 0.5,
            "round_up": True,
            "fractional_cash_price": 20,
            "fractional_cash_payment": DAYS[2],
            "fractional_cash_basis": "scenario",
        },
    ],
)
def test_fractional_cash_rejects_invalid_terms(basket, event):
    rc, _, _ = basket(EQUAL, {}, events={(DAYS[1], BASKET[0]): event})
    assert rc == 1


@pytest.mark.parametrize(
    ("capital", "split", "round_up", "specified", "quantity"),
    [
        (1000, 0.5, False, True, 50),
        (1010, 0.5, False, False, 50),
        (1010, 0.5, True, False, 51),
        (1010, 2, False, False, 202),
    ],
)
def test_conversion_without_fractional_entitlement(
    basket, capital, split, round_up, specified, quantity
):
    decisions = {day: None for day in DAYS}
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    event = {"split": split, "round_up": round_up}
    if specified:
        event.update(
            fractional_cash_price=20,
            fractional_cash_payment=DAYS[2],
            fractional_cash_basis="actual",
        )
    rc, result, captured = basket(
        decisions,
        {},
        capital=capital,
        bp=0,
        events={(DAYS[1], BASKET[0]): event},
        fill_timing="same_close",
    )
    assert rc == 0
    assert captured[1][1].positions[0].quantity == quantity
    assert all(day.receivables == 0 for _, day in captured)
    assert not any(
        row["entry_type"] == "SPLIT_CASH"
        for row in result.instances["strategy-1"].tables["ledger"].to_pylist()
    )


def test_fractional_cash_not_in_sizing_budget(basket):
    decisions = {day: None for day in DAYS}
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[0], 0.0], [BASKET[1], 1.0]]
    event = {
        "split": 0.5,
        "round_up": False,
        "fractional_cash_price": 20,
        "fractional_cash_payment": DAYS[2],
        "fractional_cash_basis": "scenario",
    }
    prices = {(day, BASKET[0]): 10 if day == DAYS[0] else 20 for day in DAYS}
    rc, _, captured = basket(
        decisions,
        prices,
        capital=1010,
        bp=0,
        events={(DAYS[1], BASKET[0]): event},
        fill_timing="same_close",
    )
    assert rc == 0
    assert captured[1][1].receivables == 10
    assert captured[1][1].sizing[0].budget == 1000


@pytest.mark.parametrize("payment, expected_hour", [(date(2025, 1, 2), 15), (date(2025, 1, 1), 10)])
def test_split_cash_settlement_timing(payment, expected_hour):
    from test_gateway_pricing import ETF, WholeLots, engine_bar, funded_engine

    host = funded_engine(0)
    morning = engine_bar(2, "10:00", ETF, 10)
    close = engine_bar(2, "15:00", ETF, 10)
    host._split_cash = [(payment, ETF, 10.0, "scenario")]
    result = host.replay_batch_day(
        trading_date=morning.trading_date,
        settlement_timestamp=close.timestamp,
        settlement_price={ETF: 10},
        margin_rates={ETF: 0},
        opportunities=[(ETF, 1, {ETF}, {ETF: morning}), (ETF, 1, {ETF}, {ETF: close})],
        contract_bars=[{ETF: morning}, {ETF: close}],
        next_open=False,
        funded=True,
        sizer=WholeLots(),
        lot_size=1,
    )
    entries = [entry for entry in result.entries if entry.entry_type == "SPLIT_CASH"]
    assert len(entries) == 1 and entries[0].timestamp.hour == expected_hour
    assert result.fills[0].timestamp.hour == expected_hour
    assert not host._split_cash


@pytest.mark.parametrize("payment", [date(2025, 1, 1), date(2025, 1, 2)])
def test_split_cash_without_market_events(payment):
    from test_gateway_pricing import ETF, WholeLots, engine_bar, funded_engine

    host = funded_engine(0)
    close = engine_bar(2, "15:00", ETF, 10)
    host._split_cash = [(payment, ETF, 10.0, "actual")]
    result = host.replay_batch_day(
        trading_date=close.trading_date,
        settlement_timestamp=close.timestamp,
        settlement_price={},
        margin_rates={},
        opportunities=[],
        contract_bars=[],
        next_open=False,
        funded=True,
        sizer=WholeLots(),
        lot_size=1,
    )
    assert result.cash == 10
    assert [
        (entry.timestamp, entry.amount)
        for entry in result.entries
        if entry.entry_type == "SPLIT_CASH"
    ] == [(close.timestamp, 10)]


def test_fractional_split_before_next_open_and_stale_order(basket):
    decisions = {day: None for day in DAYS}
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[0], 0.0], [BASKET[1], 1.0]]
    event = {
        "split": 0.5,
        "round_up": False,
        "fractional_cash_price": 20,
        "fractional_cash_payment": DAYS[3],
        "fractional_cash_basis": "scenario",
    }
    prices = {(day, BASKET[0]): 10 if day in DAYS[:2] else 20 for day in DAYS}
    rc, result, captured = basket(
        decisions,
        prices,
        capital=1010,
        bp=0,
        events={(DAYS[2], BASKET[0]): event},
        fill_timing="next_open",
    )
    assert rc == 0
    assert captured[2][1].receivables == 10
    assert captured[2][1].corporate_actions[0]["units"] == 0.5
    orders = result.instances["strategy-1"].tables["orders"].to_pylist()
    assert [(row["symbol"], row["quantity"], row["status"]) for row in orders] == [
        (BASKET[0], 101, "FILLED"),
        (BASKET[0], 101, "CANCELLED"),
    ]
    assert orders[1]["reason"] == "share split invalidated outstanding quantity"
    assert captured[2][1].positions[0].quantity == 50
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert len(fills) == 1 and fills[0]["fill_quantity"] == 101


def test_split_rounding_to_zero_and_dividend_are_distinct(basket):
    decisions = {day: None for day in DAYS}
    decisions[DAYS[0]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    event = {
        "split": 0.5,
        "round_up": False,
        "dividend": 1,
        "payment": DAYS[2],
        "fractional_cash_price": 20,
        "fractional_cash_payment": DAYS[2],
        "fractional_cash_basis": "actual",
    }
    rc, result, captured = basket(
        decisions,
        {},
        capital=10,
        bp=0,
        events={(DAYS[1], BASKET[0]): event},
        fill_timing="same_close",
    )
    assert rc == 0
    assert not captured[1][1].positions
    assert captured[1][1].receivables == 11
    entries = result.instances["strategy-1"].tables["ledger"].to_pylist()
    assert sorted(
        (e["entry_type"], e["amount"])
        for e in entries
        if e["entry_type"] in ("SPLIT_CASH", "DIVIDEND")
    ) == [("DIVIDEND", 1), ("SPLIT_CASH", 10)]


def test_split_precedes_other_symbol_opening_fill_and_cancels_stale_order(basket, monkeypatch):
    from joseph_mini.trading.position import PositionManager

    observed = []
    original = PositionManager.update

    def capture(position_manager, fill, *args, **kwargs):
        if fill.symbol == BASKET[1]:
            holding = position_manager.get_position(BASKET[0])
            observed.append((fill.timestamp.isoformat(), holding.quantity, holding.avg_price))
        return original(position_manager, fill, *args, **kwargs)

    monkeypatch.setattr(PositionManager, "update", capture)
    decisions = {day: None for day in DAYS}
    decisions[DAYS[0]] = [[BASKET[0], 0.5], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[0], 0.0], [BASKET[1], 1.0]]
    event = {
        "split": 0.5,
        "round_up": False,
        "fractional_cash_price": 20,
        "fractional_cash_payment": DAYS[3],
        "fractional_cash_basis": "scenario",
    }
    prices = {(day, BASKET[0]): 10 if day in DAYS[:2] else 20 for day in DAYS}
    rc, result, _ = basket(
        decisions,
        prices,
        capital=2020,
        bp=0,
        events={(DAYS[2], BASKET[0]): event},
        fill_timing="next_open",
    )
    assert rc == 0
    tables = result.instances["strategy-1"].tables
    orders = tables["orders"].to_pylist()
    assert [(row["symbol"], row["side"], row["quantity"], row["status"]) for row in orders] == [
        (BASKET[0], "BUY", 101, "FILLED"),
        (BASKET[0], "SELL", 101, "CANCELLED"),
        (BASKET[1], "BUY", 101, "FILLED"),
    ]
    assert orders[1]["reason"] == "share split invalidated outstanding quantity"
    fills = tables["fills"].to_pylist()
    assert [
        (row["symbol"], row["fill_quantity"], row["fill_price"], row["timestamp"]) for row in fills
    ] == [
        (BASKET[0], 101, 10, "2024-12-31T09:30:00"),
        (BASKET[1], 101, 10, "2025-01-02T09:30:00"),
    ]
    assert observed == [("2025-01-02T09:30:00", 50, 20)]
    positions = [
        row for row in tables["positions"].to_pylist() if str(row["trading_date"]) == DAYS[2]
    ]
    assert [(row["symbol"], row["quantity"], row["avg_price"]) for row in positions] == [
        (BASKET[0], 50, 20),
        (BASKET[1], 101, 10),
    ]
    ledger = tables["ledger"].to_pylist()
    purchase = next(
        row
        for row in ledger
        if row["source_id"] == fills[1]["fill_id"] and row["entry_type"] == "TRADE_VALUE"
    )
    assert (purchase["timestamp"], purchase["amount"], purchase["balance_after"]) == (
        fills[1]["timestamp"],
        -1010,
        0,
    )
    assert [
        (row["symbol"], row["amount"]) for row in ledger if row["entry_type"] == "SPLIT_CASH"
    ] == [(BASKET[0], 10)]
    daily = tables["daily"].to_pylist()
    assert (
        daily[2]["positions_value"],
        daily[2]["receivable"],
        daily[2]["cash"],
        daily[2]["equity"],
    ) == (2010, 10, 0, 2020)
    actions = json.loads(daily[2]["corporate_actions"])
    assert [(a["action"], a["units"], a.get("amount"), a.get("new_units")) for a in actions] == [
        ("split_cash_accrued", 0.5, 10, None),
        ("conversion", 101, None, 50),
    ]
    assert (daily[3]["receivable"], daily[3]["cash"], daily[3]["equity"]) == (0, 10, 2020)


def test_split_same_symbol_purchase_does_not_share_entitlement(basket):
    decisions = {day: None for day in DAYS}
    decisions[DAYS[0]] = [[BASKET[0], 0.5], [BASKET[1], 0.0]]
    decisions[DAYS[1]] = [[BASKET[0], 1.0], [BASKET[1], 0.0]]
    event = {
        "split": 0.5,
        "round_up": False,
        "fractional_cash_price": 20,
        "fractional_cash_payment": DAYS[2],
        "fractional_cash_basis": "scenario",
    }
    prices = {(day, BASKET[0]): 10 if day == DAYS[0] else 20 for day in DAYS}
    rc, result, captured = basket(
        decisions,
        prices,
        capital=2020,
        bp=0,
        events={(DAYS[1], BASKET[0]): event},
        fill_timing="same_close",
    )
    assert rc == 0
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert [(row["fill_quantity"], row["fill_price"], row["timestamp"]) for row in fills] == [
        (101, 10, "2024-12-30T16:00:00"),
        (50, 20, "2024-12-31T16:00:00"),
    ]
    day = captured[1][1]
    assert (day.positions[0].quantity, day.receivables) == (100, 10)
    assert [(a["action"], a["units"]) for a in day.corporate_actions] == [
        ("split_cash_accrued", 0.5),
        ("conversion", 101),
    ]
