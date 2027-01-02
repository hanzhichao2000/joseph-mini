"""Exercise an admitted daily ETF through the installed command's ordinary Batch entry."""

import json
from datetime import date
from typing import ClassVar
from zoneinfo import ZoneInfo

import pytest
import yaml
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_weights import env_builder, local, rows

from joseph_mini import batch as joseph_batch
from joseph_mini import daily_securities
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
        omit_bar_class=False,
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
            if not omit_bar_class:
                params.setdefault("bar_class", "daily")
        path.write_text(yaml.safe_dump(config))
        return main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")])

    return run


def test_daily_raw_ohlc_reaches_funded_replay(batch, tmp_path, monkeypatch):
    def reject_futures_inputs(*args, **kwargs):
        pytest.fail("daily securities must not initialize futures inputs")

    monkeypatch.setattr("joseph_mini.batch_weight_replay.FuturesInputs", reject_futures_inputs)

    observed = []
    original = daily_securities.plan_security_day

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(daily_securities, "plan_security_day", capture)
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


def test_partial_buy_keeps_its_fill_and_reissues_the_shortfall(batch, tmp_path):
    # Twenty of fifty shares fill at the close and the balance is cancelled; the
    # next decision plans the shortfall to its full target as a new order.
    assert batch(change={"volume": 20}) == 0
    tables = read_results(tmp_path / "out").instances["strategy-1"].tables
    orders = [
        (o["quantity"], o["status"], o["filled_quantity"], o["reason"])
        for o in tables["orders"].to_pylist()
    ]
    assert orders == [(50, "CANCELLED", 20, "participation"), (80, "FILLED", 80, None)]
    fills = [(f["fill_price"], f["fill_quantity"]) for f in tables["fills"].to_pylist()]
    assert fills == [(10, 20), (10, 80)]
    assert [p["quantity"] for p in tables["positions"].to_pylist()] == [20, 100, 100]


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
@pytest.mark.parametrize("resize", [None, False])
def test_multi_daily_funded_rotation(tmp_path, monkeypatch, hold, resize):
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
        trading_gateway={
            "klass": "NaiveBarGateway",
            "params": {"participation": 1.0, "fill_timing": "next_close", "bar_class": "daily"},
        },
    )
    if resize is False:
        config["accounts"][0]["resize_cash_buys"] = False
    config["strategies"][0].update(klass="Rotation", params={"weight": 1})
    config["portfolios"][0]["klass"] = "EqualNotional"
    path.write_text(yaml.safe_dump(config))
    # Forty of ninety-nine units sell at the thin bar and the balance is cancelled;
    # the next decision re-issues the fifty-nine unsold units and the rotation goes on.
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out/manifest.json").exists()
    tables = read_results(tmp_path / "out").instances["strategy-1"].tables
    orders = [
        (
            str(o["trading_date"]),
            o["symbol"],
            o["side"],
            o["quantity"],
            o["status"],
            o["filled_quantity"],
            o["reason"],
        )
        for o in tables["orders"].to_pylist()
    ]
    assert orders[:3] == [
        ("2024-12-19", symbols[0], "BUY", 99, "FILLED", 99, None),
        ("2024-12-20", symbols[0], "SELL", 99, "CANCELLED", 40, "participation"),
        ("2024-12-23", symbols[0], "SELL", 59, "FILLED", 59, None),
    ]
    # Default sizing keeps affordable units; explicitly disabled retains the whole-order refusal.
    if gap and resize is None:
        partial = [o for o in orders[3:] if o[6] == "unaffordable remainder"]
        assert partial == [
            ("2024-12-24", symbols[1], "BUY", 58, "CANCELLED", 56, "unaffordable remainder")
        ]
        assert all(o[4] == "FILLED" or o in partial for o in orders[3:])
    else:
        assert all(o[4] == "FILLED" or o[6] == "insufficient cash at execution" for o in orders[3:])
    assert min(row["balance_after"] for row in tables["ledger"].to_pylist()) >= 0
    last = orders[-1]
    assert last[1:3] == (symbols[1], "SELL") and last[4] == "FILLED" and last[3] == last[5]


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
        second_instance=False,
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
        if second_instance:
            config["accounts"].append({"id": "other", "initial_capital": capital})
            config["strategies"].append(
                dict(config["strategies"][0], id="strategy-2", accounts=["other"])
            )
        if fill_timing == "next_open":
            config["accounts"][0]["funding_policy"] = "sell_and_buy"
            config["trading_gateway"]["params"].pop("participation")
            config["trading_sessions"] = {
                "timezone": "America/New_York",
                "windows": [{"start": "09:30", "end": "16:00"}],
            }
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


def _partial_target_owner(side, offset, terminal, repeats=1):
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
    closing = SimpleNamespace(
        kind=ExecutionReportKind.CANCEL if terminal == "cancel" else ExecutionReportKind.REJECT,
        order_id=order.order_id,
        venue_clock=stamp,
        reason="participation" if terminal == "cancel" else "rejected by the venue",
    )
    session = SimpleNamespace(
        reports=lambda: [fill, fill, *([closing] * repeats if terminal else [])]
    )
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
    return owner, order, accounting


@pytest.mark.parametrize("side,offset", [("BUY", "OPEN"), ("SELL", "CLOSE")])
@pytest.mark.parametrize("terminal", [None, "cancel", "reject"])
def test_delayed_partial_target_books_once_and_stops_only_while_live(side, offset, terminal):
    owner, order, accounting = _partial_target_owner(side, offset, terminal)
    if terminal:
        # A cancelled or rejected balance releases the target; the day continues.
        assert owner.drain() is True
        assert order.order_id not in owner._funded_target_orders
        status = "CANCELLED" if terminal == "cancel" else "REJECTED"
        assert [s.status for s in owner._day.snapshots] == [status]
    else:
        with pytest.raises(ValueError, match="partial target order"):
            owner.drain()
    assert owner._oms.snapshot(order.order_id).filled_quantity == 4
    assert len(owner._day.fills) == 1
    accounting.apply.assert_called_once()


@pytest.mark.parametrize("side,offset", [("BUY", "OPEN"), ("SELL", "CLOSE")])
@pytest.mark.parametrize("terminal", ["cancel", "reject"])
def test_duplicate_terminal_reports_stay_idempotent(side, offset, terminal):
    # The same terminal report delivered twice books one fill, publishes one
    # snapshot and releases the target once; a repeat reject is not a conflict.
    owner, order, accounting = _partial_target_owner(side, offset, terminal, repeats=2)
    assert owner.drain() is True
    assert owner._oms.snapshot(order.order_id).filled_quantity == 4
    assert len(owner._day.fills) == 1
    assert [s.status for s in owner._day.snapshots] == [
        "CANCELLED" if terminal == "cancel" else "REJECTED"
    ]
    assert order.order_id not in owner._funded_target_orders
    assert owner._held_orders == {} and owner._cash_holds == {}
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
    from joseph_mini.daily_securities import index_daily_rows, normalize_daily_rows, publish_daily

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
    plan = daily_securities.plan_security_day(
        day,
        indexed[day].values(),
        None,
        (),
        zone=ZoneInfo("America/New_York"),
        lot_size=1,
        auxiliary={hurdle},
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
    plan = daily_securities.plan_security_day(
        day, rows, None, (), zone=ZoneInfo("America/New_York"), lot_size=1, auxiliary={hurdle}
    )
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

    calls = {"funding": 0, "plans": 0, "engine": []}
    allocate = SessionFunding.allocate
    plan_security = daily_securities.plan_security_day
    replay_day = TradingDayEngine.replay_batch_day

    def capture_funding(self, states):
        calls["funding"] += 1
        return allocate(self, states)

    def capture_plan(*args, **kwargs):
        calls["plans"] += 1
        return plan_security(*args, **kwargs)

    def capture_engine(self, **kwargs):
        calls["engine"].append(kwargs)
        return replay_day(self, **kwargs)

    monkeypatch.setattr(SessionFunding, "allocate", capture_funding)
    monkeypatch.setattr(daily_securities, "plan_security_day", capture_plan)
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
    last_price: float = 10.0,
    pre_adjusted: bool = False,
    omit_status_symbol: str | None = None,
    omit_status_role: bool = False,
    status_error: str | None = None,
    open_offset: float = 0.0,
    daily_volume: float = 1_000_000.0,
    extra_symbols: tuple[str, ...] = (),
    listing_b: date | None = None,
    missing_b_status: bool = False,
    late_b_status: bool = False,
    missing_b_price: bool = False,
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
    prices_b = {d0: 10.0, d2: 10.0, d3: last_price}  # no B bar on halt day D1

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
    for symbol, book in (
        (MS_SYMS[0], prices_a),
        (MS_SYMS[1], prices_b),
        *((symbol, prices_a) for symbol in extra_symbols),
    ):
        for day, close in book.items():
            if symbol == MS_SYMS[1] and (
                (listing_b is not None and day < listing_b) or (missing_b_price and day == d2)
            ):
                continue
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
            if symbol == MS_SYMS[1] and day == d2 and missing_b_status:
                continue
            listing = listing_b if symbol == MS_SYMS[1] and listing_b is not None else d0
            listed = day >= listing
            tradable = listed and not (symbol == MS_SYMS[1] and day == d1)
            ts = _ts(day_str)
            if symbol == MS_SYMS[1] and day == d2 and late_b_status:
                ts = datetime.fromisoformat(local(day_str, "21:01"))
            if symbol == MS_SYMS[0] and day == d1:
                if status_error == "missing":
                    continue
                if status_error == "late":
                    ts = datetime.fromisoformat(local(day_str, "21:01"))
            status_rows.append(
                {
                    "day": day,
                    "symbol": symbol,
                    "listing_date": listing,
                    "listed": listed,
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
    if listing_b is not None:
        weights = {day: {MS_SYMS[0]: 1.0, MS_SYMS[1]: 0.0} for day in MS_DAYS}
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
        # This test preserves the historical independent-cash execution comparison.
        cfg["accounts"][0]["funding_policy"] = "sell_and_buy"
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


def test_plain_daily_weights_submit_once_and_fill_at_next_open_or_next_close(tmp_path, monkeypatch):
    from joseph_trading_gw_bar import BarGateway

    # One controlled manifest per timing: the same account, strategy and funding
    # policy, with only the gateway's fill timing switched.
    submissions, outcomes = {}, {}
    submit = BarGateway.submit
    commands = []

    def record(self, command):
        commands.append((command.order_id, command.symbol, command.quantity, command.as_of))
        return submit(self, command)

    monkeypatch.setattr(BarGateway, "submit", record)
    for fill_timing in ("next_open", "next_close"):
        root = tmp_path / fill_timing
        root.mkdir()
        path, _, _ = _build_controlled_manifest(root, monkeypatch, open_offset=-0.05)
        cfg = yaml.safe_load(path.read_text())
        cfg["trading_gateway"]["params"]["fill_timing"] = fill_timing
        cfg["accounts"][0]["funding_policy"] = "sell_and_buy"
        cfg["trading_sessions"] = {
            "timezone": "America/New_York",
            "windows": [{"start": "09:30", "end": "16:00"}],
        }
        if fill_timing == "next_open":
            # Daily next_open fills at the raw opening point and refuses a
            # participation cap that would need trustworthy opening volume.
            cfg["trading_gateway"]["params"].pop("participation")
        path.write_text(yaml.safe_dump(cfg))
        seen = len(commands)
        out = root / "out"
        assert main(["batch", "--path-config", str(path), "--dir-output", str(out)]) == 0
        submissions[fill_timing] = commands[seen:]
        tables = read_results(out).instances["strategy-1"].tables
        orders = {row["order_id"]: row for row in tables["orders"].to_pylist()}
        fills = {row["order_id"]: row for row in tables["fills"].to_pylist()}
        outcomes[fill_timing] = (orders, fills)
    # The decision, its quantity and its single submission do not depend on the
    # execution timing; the first decision is submitted once at its own close.
    first_open, first_close = submissions["next_open"][0], submissions["next_close"][0]
    assert first_open == first_close
    # The decision at the first session's close sizes the whole account at 10.
    assert first_open[1:] == (MS_SYMS[0], 10_000, datetime(2025, 1, 6, 16))
    assert sum(1 for c in submissions["next_open"] if c[3] == first_open[3]) == 1
    assert sum(1 for c in submissions["next_close"] if c[3] == first_close[3]) == 1
    order = outcomes["next_close"][0][first_close[0]]
    assert order["submitted_at"] == first_close[3].isoformat()
    assert order["quantity"] == order["filled_quantity"] == 10_000
    # The same order fills at the next session's raw open or at its close.
    opening = outcomes["next_open"][1][first_open[0]]
    closing = outcomes["next_close"][1][first_close[0]]
    assert opening["fill_price"] == pytest.approx(9.95)
    assert closing["fill_price"] == pytest.approx(10.0)
    assert opening["timestamp"] == "2025-01-07T09:30:00"
    assert closing["timestamp"] == "2025-01-07T16:00:00"
    assert (opening["fill_quantity"], closing["fill_quantity"]) == (10_000, 10_000)


def test_daily_opening_point_uses_raw_open_and_skips_halt():
    from datetime import datetime, time
    from types import SimpleNamespace

    from joseph_mini.daily_securities import SecurityMarket, plan_security_engine_day

    day = date(2025, 1, 2)
    zone = ZoneInfo("America/New_York")
    row = {
        "day": day,
        "symbol": "NYSE.A",
        "asset_type": "ETF",
        "known_at": datetime(2025, 1, 2, 16, tzinfo=zone),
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
        rows={day: {"NYSE.A": row, "NYSE.B": {**row, "symbol": "NYSE.B", "tradable": False}}},
        opening_sessions=SimpleNamespace(
            timezone="America/New_York",
            windows=[
                SimpleNamespace(start=time(13), previous_evening=False),
                SimpleNamespace(start=time(9, 30), previous_evening=False),
            ],
        ),
    )

    def plan():
        return plan_security_engine_day(
            market, day, None, None, (day,), (), zone, finalize=False, transfer=0
        )[0]

    point = plan().contract_bars[0]["NYSE.A"]
    assert set(plan().contract_bars[0]) == {"NYSE.A"}
    assert point.timestamp == point.open_time == datetime(2025, 1, 2, 9, 30)
    assert point.is_opening_point is True
    assert (point.open, point.high, point.low, point.close, point.volume) == (
        9.95,
        9.95,
        9.95,
        9.95,
        0,
    )
    row.pop("high")
    with pytest.raises(ValueError, match="invalid security OHLC"):
        plan()
    row.pop("open")
    row.pop("low")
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


def test_daily_next_close_without_declared_class_fills(batch, tmp_path):
    assert batch(omit_bar_class=True) == 0
    instance = read_results(tmp_path / "out").instances["strategy-1"]
    assert instance.tables["fills"].num_rows > 0


def test_pending_order_stays_in_one_session_when_binding_check_fails(batch, tmp_path, monkeypatch):
    import joseph_trading_gw

    import joseph_mini.batch_weight_replay as weight_replay
    from joseph_mini.batch_replay import ReplayScheduler

    opened = []
    pending = []
    open_session = joseph_trading_gw.open_session
    run_day = ReplayScheduler.run_day
    binding = weight_replay._execution_input_binding

    def track_session(*args, **kwargs):
        session = open_session(*args, **kwargs)
        opened.append(session)
        return session

    def track_day(self, day):
        result = run_day(self, day)
        pending.append(bool(self.unfinished_contracts))
        return result

    def changed_binding(planner):
        if pending and pending[-1]:
            planner.inputs.admitted.pop(planner.declaration.clock, None)
        return binding(planner)

    monkeypatch.setattr(joseph_trading_gw, "open_session", track_session)
    monkeypatch.setattr(ReplayScheduler, "run_day", track_day)
    monkeypatch.setattr(weight_replay, "_execution_input_binding", changed_binding)
    assert batch(omit_bar_class=True) != 0
    assert len(opened) == 1
    assert pending and pending[-1]
    assert not (tmp_path / "out" / "run.json").exists()


@pytest.mark.parametrize(("units", "expected"), [(9995, 349.825), (1000, 35.0)])
def test_dividend_preserves_decimal_product_through_payment(basket, units, expected):
    decisions = {day: [[BASKET[0], 1.0], [BASKET[1], 0.0]] for day in DAYS}
    events = {(DAYS[2], BASKET[0]): {"dividend": 0.035, "payment": DAYS[3]}}
    rc, result, captured = basket(decisions, {}, capital=10 * units, bp=0, events=events)
    assert rc == 0
    (accrued,) = captured[2][1].corporate_actions
    assert accrued["units"] == units
    assert accrued["amount"] == captured[2][1].receivables == expected
    (paid,) = captured[3][1].corporate_actions
    assert paid["amount"] == expected
    ledger = result.instances["strategy-1"].tables["ledger"].to_pylist()
    assert [
        (str(r["trading_date"]), r["amount"]) for r in ledger if r["entry_type"] == "DIVIDEND"
    ] == [(DAYS[3], expected)]


def test_dividend_rejects_inexact_display(basket):
    decisions = {day: [[BASKET[0], 1.0], [BASKET[1], 0.0]] for day in DAYS}
    events = {(DAYS[2], BASKET[0]): {"dividend": 0.1234567890123456, "payment": DAYS[3]}}
    rc, result, _ = basket(decisions, {}, events=events)
    assert rc != 0 and result is None


def test_daily_weight_audit_checks_action_table(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config
    from joseph_mini.batch_results import audit_results

    path, _, _ = _build_controlled_manifest(tmp_path, monkeypatch)
    config = load_config(path)
    owners = {entry.id: entry.account for entry in config.strategies}
    receipts = []
    output = tmp_path / "audited"
    run_batch(
        config,
        base_dir=tmp_path,
        output=output,
        ownership_audit=True,
        ownership_receipt=receipts.append,
    )
    (run_id,) = receipts
    audited = audit_results(output, run_id=run_id, owners=owners)
    assert set(audited.instances) == set(owners)
    actions = output / "strategy-1" / "actions.parquet"
    table = pq.read_table(actions)
    pq.write_table(table.replace_schema_metadata(None), actions)
    with pytest.raises(ValueError, match="source evidence for actions"):
        audit_results(output, run_id=run_id, owners=owners)


def test_manifest_complete_unlisted_scope_preserves_cash_and_filters_price(tmp_path, monkeypatch):
    import sys

    from joseph_dal.schemas import default_registry

    from joseph_mini.batch_config import load_config

    listing = date(2025, 2, 1)
    path, _, _ = _build_controlled_manifest(tmp_path, monkeypatch, listing_b=listing)
    cfg = load_config(path, start=MS_DAYS[0], end=MS_DAYS[-1])
    providers = joseph_batch.discover_batch_providers(
        [sys.modules["controlled_sec_manifest_plugin"]],
        provider_ids={p for ids in cfg.dal.sources.values() for p in ids},
        provider_settings=cfg.dal.providers,
        schemas=default_registry(),
    )
    strategy = ManifestScripted({d: {MS_SYMS[0]: 1.0} for d in MS_DAYS}, MS_SYMS)
    market = joseph_batch.admit_security_strategy(strategy, cfg, providers, base_dir=tmp_path)
    days = [date.fromisoformat(d) for d in MS_DAYS]
    market.plan_source(strategy, days, [])
    assert market.listings[MS_SYMS[1]] == listing
    assert all(cell.symbol != MS_SYMS[1] for cell in market.demands(strategy, days[0], days[-1]))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    tables = read_results(tmp_path / "out").instances["strategy-1"].tables
    assert len(tables["daily"].to_pylist()) == len(days)
    assert all(r["symbol"] != MS_SYMS[1] for r in tables["fills"].to_pylist())


def test_manifest_listing_within_window_demands_only_available_days(tmp_path, monkeypatch):
    import sys

    from joseph_dal.schemas import default_registry

    from joseph_mini.batch_config import load_config

    listing = date.fromisoformat(MS_DAYS[2])
    path, _, _ = _build_controlled_manifest(tmp_path, monkeypatch, listing_b=listing)
    cfg = load_config(path, start=MS_DAYS[0], end=MS_DAYS[-1])
    providers = joseph_batch.discover_batch_providers(
        [sys.modules["controlled_sec_manifest_plugin"]],
        provider_ids={p for ids in cfg.dal.sources.values() for p in ids},
        provider_settings=cfg.dal.providers,
        schemas=default_registry(),
    )
    strategy = ManifestScripted({d: {MS_SYMS[0]: 1.0} for d in MS_DAYS}, MS_SYMS)
    market = joseph_batch.admit_security_strategy(strategy, cfg, providers, base_dir=tmp_path)
    days = [date.fromisoformat(d) for d in MS_DAYS]
    market.plan_source(strategy, days, [])
    assert {
        c.day for c in market.demands(strategy, days[0], days[-1]) if c.symbol == MS_SYMS[1]
    } == set(days[2:])
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0


def test_manifest_unlisted_benchmark_keeps_its_cash_account(tmp_path, monkeypatch, capsys):
    import sys

    from test_composed_decision import ROLES_MODULE, document, strategy

    monkeypatch.setattr(sys.modules[__name__], "MS_SYMS", ("SSE.SYNTHETIC", "SSE.512100"))
    path, _, _ = _build_controlled_manifest(tmp_path, monkeypatch, listing_b=date(2025, 2, 1))
    cfg = yaml.safe_load(path.read_text())
    (tmp_path / "composed_roles.py").write_text(ROLES_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    doc = document()
    cfg.update(
        {k: doc[k] for k in ("decision_path", "mode", "timezone", "factors", "signal_generators")}
    )
    monkeypatch.delattr(sys.modules["controlled_sec_manifest_plugin"], "FACTORS")
    cfg["plugins"].append("composed_roles")
    cfg["accounts"] = [
        {"id": "main", "initial_capital": 100_000, "lot_size": 1},
        {"id": "cash", "initial_capital": 100_000, "lot_size": 1},
    ]
    cfg["portfolios"] = [{"id": "p", "klass": "Equal"}, {"id": "p2", "klass": "Equal"}]
    once = [
        {
            "event": "clock",
            "schedule": "session_close",
            "every_sessions": 1,
            "once_when_ready": True,
        }
    ]
    cfg["strategies"] = [
        strategy(
            id="listed",
            accounts=["main"],
            klass="TestSelectAll",
            params={},
            signals=[],
            instruments=[MS_SYMS[0]],
            subscriptions=once,
        ),
        strategy(
            id="unlisted",
            portfolio="p2",
            accounts=["cash"],
            klass="TestSelectAll",
            params={},
            signals=[],
            instruments=[MS_SYMS[1]],
            subscriptions=once,
        ),
    ]
    cfg["factors"] = []
    cfg["signal_generators"] = []
    path.write_text(yaml.safe_dump(cfg))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    result = read_results(tmp_path / "out")
    assert "Runtime data gap" not in capsys.readouterr().err
    cash = result.instances["unlisted"].tables
    assert len(cash["daily"].to_pylist()) == len(MS_DAYS)
    assert all(row["cash"] == pytest.approx(100_000) for row in cash["daily"].to_pylist())
    assert cash["fills"].to_pylist() == []
    assert cash["positions"].to_pylist() == []
    assert result.instances["listed"].tables["fills"].to_pylist()


@pytest.mark.parametrize("issue", ["missing_b_status", "late_b_status"])
def test_unlisted_requires_complete_timely_status(tmp_path, monkeypatch, issue):
    path, _, _ = _build_controlled_manifest(
        tmp_path, monkeypatch, listing_b=date(2025, 2, 1), **{issue: True}
    )
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) != 0
    assert not (tmp_path / "out" / "run.json").exists()


def test_listed_missing_bar_does_not_become_unlisted(tmp_path, monkeypatch):
    path, _, _ = _build_controlled_manifest(
        tmp_path, monkeypatch, listing_b=date.fromisoformat(MS_DAYS[2]), missing_b_price=True
    )
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) != 0
    assert not (tmp_path / "out" / "run.json").exists()


def test_unlisted_filter_does_not_erase_an_existing_holding():
    from types import SimpleNamespace

    from joseph_mini.weight_types import WeightStrategyError

    day = date.fromisoformat(MS_DAYS[0])
    row = {
        "day": day.isoformat(),
        "symbol": MS_SYMS[0],
        "subject": MS_SYMS[0],
        "asset_type": "ETF",
        "timestamp": _ts(MS_DAYS[0]).isoformat(),
        "known_at": _ts(MS_DAYS[0]).isoformat(),
        "close": 10.0,
        "volume": 1000.0,
    }
    with pytest.raises(WeightStrategyError, match="missing security price"):
        daily_securities.plan_security_day(
            day,
            [row],
            None,
            [SimpleNamespace(symbol=MS_SYMS[1], quantity=1)],
            zone=ZoneInfo("America/New_York"),
            lot_size=1,
        )


def test_manifest_does_not_send_future_status_to_custom_eligibility_callback():
    class Custom:
        clock = "spot-bar"
        lookback_sessions = 0

        def bind_daily_eligibility(self, listings, suspended):
            self.bound = (listings, suspended)

        def plan(self, sessions, warmup):
            self.days = (*warmup, *sessions)

        def demands(self, start, end):
            return {
                CoverageCell(self.clock, day, symbol) for day in self.days for symbol in MS_SYMS
            }

    days = [date.fromisoformat(d) for d in MS_DAYS]
    future = date(2025, 2, 1)
    events = {(days[-1], MS_SYMS[0]): {"tradable": False}}
    source = Custom()
    listings = {MS_SYMS[0]: days[0], MS_SYMS[1]: future}
    daily_securities.plan_daily_source(source, days, [], listings, events, None, manifest_mode=True)
    assert source.bound == ({}, frozenset())
    assert daily_securities.daily_demands(
        source, days, MS_SYMS, listings, events, days[0], days[-1]
    ) == {CoverageCell("spot-bar", day, MS_SYMS[0]) for day in days[:-1]}


def test_all_unlisted_universe_has_no_fabricated_close():
    days = [date.fromisoformat(d) for d in MS_DAYS]
    with pytest.raises(ValueError, match="missing daily session or instrument"):
        daily_securities.index_daily_rows(
            [],
            days,
            (MS_SYMS[1],),
            {MS_SYMS[1]: date(2025, 2, 1)},
            False,
            frozenset(),
            ZoneInfo("America/New_York"),
        )
