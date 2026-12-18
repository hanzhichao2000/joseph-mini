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
        "validate_cash_universe",
        staticmethod(lambda config: [item["symbol"] for item in config["universe"]] == [SYMBOL]),
        raising=False,
    )
    monkeypatch.setitem(batch_fixture.STRATEGIES, "DailyETF", DailyETF)
    monkeypatch.setattr(
        "joseph_mini.batch_cli.run_cash_cli",
        lambda *a, **k: pytest.fail("legacy entry"),
    )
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
