"""Exercise an admitted daily ETF through the installed command's ordinary Batch entry."""

import pytest
import yaml
from joseph_dal import CapabilityDeclaration, CoverageCell
from test_batch_weights import env_builder, local, rows

from joseph_mini.batch_cli import main
from joseph_mini.batch_results import read_results

SYMBOL = "NYSE_ARCA.SPY"
DAYS = ("2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03")


class DailyETF:
    target_kind = "weights"
    clock = "daily_bars"
    decision_timing = "next_close"
    planning = "calendar"
    session_admission = False
    warmup_sessions = lookback_sessions = 0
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
                capability_id="daily_bars",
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
        "trading_calendar": sample["trading_calendar"],
        "execution-costs": [
            {**r, "symbol": SYMBOL, "rate": 0.0, "multiplier": 1.0}
            for r in sample["execution-costs"]
            if r["symbol"] == "CFFEX.IF2502"
        ],
        "daily_bars": [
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

    def run(weight=1.0, *, symbol=SYMBOL, change=None, price=None, cost_time=None, **overrides):
        if cost_time:
            for row in data["execution-costs"]:
                row["timestamp"] = row["known_at"] = local(row["day"], cost_time)
        if price is not None:
            for row in data["daily_bars"]:
                row["close"] = price
        if change:
            data["daily_bars"][1].update(change)
        path = build(data, sources={key: ["fixture"] for key in data})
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
        path.write_text(yaml.safe_dump(config))
        return main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")])

    return run


@pytest.mark.parametrize(("weight", "target"), [(1.0, 100), (0.99, 99)])
def test_daily_funded_targets(batch, tmp_path, weight, target):
    assert batch(weight) == 0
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
    if target == 99:
        final = tables["orders"].to_pylist()[-1]
        assert (final["status"], final["reason"], final["filled_quantity"]) == (
            "CANCELLED",
            "window end",
            0,
        )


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


@pytest.mark.parametrize(("change", "filled"), [({"tradable": False}, 0), ({"volume": 20}, 20)])
def test_unfilled_balance_is_replaced_from_actual_holdings(batch, tmp_path, change, filled):
    assert batch(change=change) == 0
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    first, second = tables["orders"].to_pylist()
    assert (first["quantity"], first["filled_quantity"], first["status"]) == (
        50,
        filled,
        "CANCELLED",
    )
    assert second["quantity"] == second["filled_quantity"] == 100 - filled
    assert tables["positions"].to_pylist()[-1]["quantity"] == 100
    assert result.run["account_daily"][-1]["available"] == 0


def test_decimal_price_uses_whole_share_budget(batch, tmp_path):
    assert batch(price=0.1, accounts=[{"id": "main", "initial_capital": 0.3}]) == 0
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    assert [r["target_quantity"] for r in tables["decisions"].to_pylist()] == [1, 3, 3, 3]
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


def test_daily_adapter_admits_multiple_symbols_and_history():
    from types import SimpleNamespace

    from joseph_mini.daily_securities import DailySecurity, adapt_daily

    class CrossSection(DailyETF):
        warmup_sessions = lookback_sessions = 2

    provider = SimpleNamespace(validate_daily_universe=lambda config: True)
    providers = {"fixture": SimpleNamespace(provider=provider, capabilities={"daily_bars"})}
    config = SimpleNamespace(
        universe=[SimpleNamespace(symbol=SYMBOL), SimpleNamespace(symbol="NYSE_ARCA.QQQ")],
        dal=SimpleNamespace(sources={"daily_bars": ["fixture"]}),
        execution="immediate",
        order_owner="mini-reference",
        strategies=[1],
        portfolios=[SimpleNamespace(klass="EqualNotional")],
        session_close=None,
        settlement_cutoffs=None,
        trading_gateway=SimpleNamespace(params={"participation": 1.0}),
        model_dump=dict,
    )
    assert isinstance(adapt_daily(CrossSection(1), config, providers), DailySecurity)


def test_late_delivery_cannot_match_at_an_earlier_close(batch, tmp_path, monkeypatch):
    from datetime import timedelta

    import batch_fixture

    provider = batch_fixture.FixtureProvider
    original = provider.iter_events

    def delayed(revision, capability):
        for cell, stamp, row in original(revision, capability):
            if capability == "daily_bars":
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
                capability_id="daily_bars",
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
        hold_between_reviews = hold is not None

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
        "trading_calendar": sample["trading_calendar"],
        "execution-costs": [
            {**r, "symbol": symbol, "rate": 0.01, "multiplier": 1.0}
            for r in sample["execution-costs"]
            if r["symbol"] == "CFFEX.IF2502"
            for symbol in symbols
        ],
        "daily_bars": [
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
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) == 0
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    orders = tables["orders"].to_pylist()
    if gap:
        # The first top-up is cancelled at the higher close. The next one
        # fills, then shares drift until the explicit exit.
        assert orders[4]["reason"] == "insufficient cash at execution"
        assert [(o["side"], o["filled_quantity"]) for o in orders[3:]] == [
            ("BUY", 39),
            ("BUY", 0),
            ("BUY", 56),
            ("SELL", 95),
        ]
        return
    assert [
        (str(r["trading_date"]), r["symbol"], r["side"], r["quantity"], r["filled_quantity"])
        for r in orders
    ] == [
        (replay[1], symbols[0], "BUY", 99, 99),
        (replay[2], symbols[0], "SELL", 99, 40),
        (replay[3], symbols[0], "SELL", 59, 59),
        (replay[3], symbols[1], "BUY", 39, 39),
        (replay[4], symbols[1], "BUY", 58, 58),
        (replay[6], symbols[1], "SELL", 97, 97),
    ]
    assert [
        (r["fill_quantity"], r["fill_price"], r["fee"]) for r in tables["fills"].to_pylist()
    ] == [
        (99, 10, 9.9),
        (40, 10, 4),
        (59, 10, 5.9),
        (39, 10, 3.9),
        (58, 10, 5.8),
        (97, 10, 9.7),
    ]
    assert orders[1]["reason"] == "participation"
    assert orders[3]["submitted_at"].startswith(replay[2])
    # The 39-share buy reserves 393.90 from the actual 396.10 cash, not the
    # proceeds of the remaining 59 shares that have yet to sell.
    assert 39 * 10 * 1.01 <= 0.1 + 40 * 10 * 0.99
    # A held switch that cash capped is completed at the next decision once the
    # sale proceeds arrive, then stays at the full position until the next review.
    decisions = tables["decisions"].to_pylist()
    targets = [(str(r["trading_date"]), r["symbol"], r["target_quantity"]) for r in decisions]
    assert [row for row in targets if row[1] == symbols[1] and row[0] >= replay[3]] == [
        (replay[3], symbols[1], 97),
        (replay[4], symbols[1], 97),
        (replay[5], symbols[1], 0),
        *((day, symbols[1], 0) for day in replay[6:]),
    ]
    daily = tables["daily"].to_pylist()
    assert [r["fees"] for r in daily] == pytest.approx([0, 9.9, 4, 9.8, 5.8, 0, 9.7, 0, 0, 0])
    assert [r["equity"] for r in daily] == pytest.approx(
        [1000, 990.1, 986.1, 976.3, 970.5, 970.5, 960.8, 960.8, 960.8, 960.8]
    )
    assert [r["available"] for r in result.run["account_daily"]] == pytest.approx(
        [0.1, 0.1, 2.2, 0.5, 0.5, 0.5, 960.8, 960.8, 960.8, 960.8]
    )
    assert [
        (str(r["trading_date"]), r["symbol"], r["quantity"])
        for r in tables["positions"].to_pylist()
    ] == [
        (replay[1], symbols[0], 99),
        (replay[2], symbols[0], 59),
        (replay[3], symbols[1], 39),
        (replay[4], symbols[1], 97),
        (replay[5], symbols[1], 97),
    ]
    assert [
        (r["weight"], decisions[i + 1]["weight"]) for i, r in enumerate(decisions) if i % 2 == 0
    ] == [(1, 0), (0, 1), (0, 1), (0, 1), (0, 1), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]


def test_funded_equity_decimal_preserves_full_position(batch, tmp_path):
    assert batch(price=1.13, accounts=[{"id": "main", "initial_capital": 113}]) == 0
    result = read_results(tmp_path / "out")
    tables = result.instances["strategy-1"].tables
    decisions = tables["decisions"].to_pylist()
    assert [row["target_quantity"] for row in decisions] == [50, 100, 100, 100]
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
