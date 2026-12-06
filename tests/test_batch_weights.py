import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest
import yaml

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples" / "batch-fixture"
CAPABILITIES = (
    "trading_calendar",
    "example-bars",
    "contract-bars-5m",
    "contract-day",
)
RULE = {"name": "oi", "version": "1", "metric": "open_interest"}


def local(day, clock):
    return datetime.combine(
        date.fromisoformat(day), time.fromisoformat(clock), tzinfo=UTC
    ).isoformat()


def shanghai(day, clock):
    from zoneinfo import ZoneInfo

    return (
        datetime.combine(
            date.fromisoformat(day), time.fromisoformat(clock), tzinfo=ZoneInfo("Asia/Shanghai")
        )
        .astimezone(UTC)
        .isoformat()
    )


def trading_days(first="2024-12-10", last="2025-01-03"):
    day = date.fromisoformat(first)
    while day <= date.fromisoformat(last):
        if day.weekday() < 5 and day != date(2025, 1, 1):
            yield day.isoformat()
        day = date.fromisoformat(day.isoformat()) + timedelta(days=1)


def rows(prior=True):
    trading = set(trading_days())
    calendar = [
        {
            "day": (date(2024, 12, 10) + timedelta(days=n)).isoformat(),
            "subject": None,
            "timestamp": local((date(2024, 12, 10) + timedelta(days=n)).isoformat(), "00:00"),
            "is_trading": (date(2024, 12, 10) + timedelta(days=n)).isoformat() in trading,
        }
        for n in range(25)
    ]
    bars = [
        {
            "day": day,
            "subject": "IF",
            "symbol": symbol,
            "timestamp": shanghai(day, clock),
            "open": 3000.0,
            "high": 3000.0,
            "low": 3000.0,
            "close": 3000.0,
            "volume": 100.0,
        }
        for day in ("2025-01-02", "2025-01-03")
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
        for clock in ("09:35", "15:00")
    ]
    contract_day = []
    for day in trading_days():
        if not prior and day < "2025-01-02":
            continue
        second = 3000 if day == "2025-01-03" else 1000
        for symbol, interest in (("CFFEX.IF2502", 2000), ("CFFEX.IF2503", second)):
            contract_day.append(
                {
                    "day": day,
                    "subject": "IF",
                    "product": "IF",
                    "symbol": symbol,
                    "listing_date": "2024-06-01",
                    "timestamp": shanghai(day, "15:00"),
                    "known_at": shanghai(day, "15:00"),
                    "open_interest": float(interest),
                    "volume": 10.0,
                    "multiplier": 300.0,
                    "margin_rate": 0.1,
                    "settle": 3000.0,
                    "maturity_date": "2025-02-21",
                }
            )
    return {
        "trading_calendar": calendar,
        "example-bars": [
            {
                "day": day,
                "subject": "IF",
                "symbol": "IF",
                "timestamp": shanghai(day, clock),
                "close": 3000.0,
            }
            for day in ("2025-01-02", "2025-01-03")
            for clock in ("09:35", "15:00")
        ],
        "contract-bars-5m": bars,
        "contract-day": contract_day,
    }


def env_builder(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.syspath_prepend(str(ROOT / "tests"))

    def build(
        data,
        *,
        sources=None,
        universe=RULE,
        initial=None,
        weight=0.6,
        products=("IF",),
        weights_by_day=None,
    ):
        path = tmp_path / "rows.json"
        path.write_text(json.dumps(data))
        monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        credentials = tmp_path / "xdg" / "joseph" / ".env"
        credentials.parent.mkdir(parents=True, exist_ok=True)
        credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
        credentials.chmod(0o600)
        config = {
            "plugins": ["weight_stub", "batch_fixture"],
            "portfolio": {
                "accounts": [{"initial_capital": 3_000_000, "commission": {"rate": 0.0001}}],
                "allocation": "equal_notional",
            },
            "strategies": [
                {
                    "klass": "WeightStub",
                    "params": {
                        "weight": weight,
                        "products": list(products),
                        "weights_by_day": weights_by_day,
                    },
                }
            ],
            "dal": {
                "cache_dir": "cache",
                "sources": sources or {c: ["fixture"] for c in CAPABILITIES},
            },
        }
        if universe is not None:
            config["universe"] = {
                "rule": universe,
                "initial": {"IF": "CFFEX.IF2502"} if initial is None else initial,
            }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    return build


@pytest.fixture
def env(tmp_path, monkeypatch):
    return env_builder(tmp_path, monkeypatch)


def run(tmp_path, config, output="out"):
    run_batch(
        load_config(config, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path / f"{output}-work",  # each run keeps its own DAL cache
        output=tmp_path / output,
        date_source="cli",
    )
    return read_results(tmp_path / output)


def test_weights_become_engine_days_sized_by_the_portfolio(tmp_path, env):
    result = run(tmp_path, env(rows()))
    assert result.manifest["format_version"] == "v2"
    capabilities = [entry["capability"] for entry in result.manifest["instances"][0]["provenance"]]
    assert set(capabilities) == set(CAPABILITIES)
    tables = result.instances["strategy-1"].tables
    decisions = tables["decisions"].to_pylist()
    assert [row["weight"] for row in decisions] == [0.6] * 4
    assert all(row["target_quantity"] is None for row in decisions)
    allocations = tables["allocations"].to_pylist()
    assert [(row["share"], row["notional"]) for row in allocations] == [(3_000_000, 1_800_000)] * 4
    assert all(row["requested_quantity"] == 2.0 for row in allocations)
    assert len(tables["positions"].to_pylist()) == 1
    orders = tables["orders"].to_pylist()
    assert [row["kind"] for row in orders] == ["decision", "finalization"]
    assert orders[0]["quantity"] == 2.0 and orders[0]["decision_id"] == "2025-01-02#0"
    assert result.instances["strategy-1"].summary["fill_count"] == 2
    universe = result.run["strategies"][0]["universe"]
    assert [(e["day"], e["index"], e["contract"], e["status"]) for e in universe] == [
        ("2025-01-02", 0, "CFFEX.IF2502", "hold"),
        ("2025-01-02", 1, "CFFEX.IF2502", "hold"),
        ("2025-01-03", 0, "CFFEX.IF2502", "gap"),
        ("2025-01-03", 1, "CFFEX.IF2502", "gap"),
    ]
    assert all(entry["rule"] == {"name": "oi", "version": "1"} for entry in universe)


def test_missing_initial_state_is_an_explicit_gap(tmp_path, env):
    result = run(tmp_path, env(rows(), initial={}))
    tables = result.instances["strategy-1"].tables
    assert tables["orders"].num_rows == 0
    assert all("universe gap" in row["reason"] for row in tables["allocations"].to_pylist())
    assert [entry["status"] for entry in result.run["strategies"][0]["universe"]] == ["gap"] * 4
    assert [row["weight"] for row in tables["decisions"].to_pylist()] == [0.6] * 4


def test_framework_demands_need_sources_and_a_rule(tmp_path, env):
    data = rows()
    sources = {c: ["fixture"] for c in CAPABILITIES if c != "contract-day"}
    with pytest.raises(BatchError, match="configure sources for each demand"):
        run(tmp_path, env(data, sources=sources))
    with pytest.raises(BatchError, match="needs a universe rule"):
        run(tmp_path, env(data, universe=None))


def _after_cut_rows():
    """The 15:00 bars and the end-of-day open interest of 2025-01-02 favour IF2503."""
    data = rows()
    for row in data["contract-bars-5m"]:
        if row["day"] == "2025-01-02" and row["timestamp"].endswith("07:00:00+00:00"):
            row.update(open=3100.0, high=3100.0, low=3100.0, close=3100.0)
    for row in data["contract-day"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["open_interest"] = 9000.0
    return data


def _decision_rows(result, decision_id):
    """The decision record, its allocation and the orders and fills it produced."""
    tables = result.instances["strategy-1"].tables
    decisions = [r for r in tables["decisions"].to_pylist() if r["decision_id"] == decision_id]
    allocations = [r for r in tables["allocations"].to_pylist() if r["decision_id"] == decision_id]
    orders = [r for r in tables["orders"].to_pylist() if r["decision_id"] == decision_id]
    order_ids = {r["order_id"] for r in orders}
    fills = [r for r in tables["fills"].to_pylist() if r["order_id"] in order_ids]
    return decisions, allocations, orders, fills


def _universe(result, day, index=0):
    entries = [
        e
        for e in result.run["strategies"][0]["universe"]
        if e["day"] == day and e["index"] == index
    ]
    assert len(entries) == 1
    return entries[0]


def test_intraday_truncation_leaves_the_morning_decision_unchanged(tmp_path, env):
    baseline = run(tmp_path, env(rows()), output="base")
    altered = run(tmp_path, env(_after_cut_rows()), output="altered")
    morning = "2025-01-02#0"  # the 09:35 decision
    for name, left, right in zip(
        ("decisions", "allocations", "orders", "fills"),
        _decision_rows(baseline, morning),
        _decision_rows(altered, morning),
        strict=True,
    ):
        assert left, f"{name}: the morning decision produced no rows"
        assert left == right, name
    # The 15:00 data is unknown at 09:35, so the morning mapping is the same in both runs.
    # The 15:00 decision reads it and moves the main contract from the next trading day on;
    # that day only reports a gap because the calendar ends there.
    assert _universe(altered, "2025-01-02") == _universe(baseline, "2025-01-02")
    for result, contract in ((baseline, "CFFEX.IF2502"), (altered, "CFFEX.IF2503")):
        entry = _universe(result, "2025-01-03")
        assert (entry["contract"], entry["status"]) == (contract, "gap")


def test_a_later_field_does_not_hide_a_value_known_at_the_decision(tmp_path, env):
    data = _after_cut_rows()
    # IF2503's open interest is known at 14:40 and its settlement only at 14:55; the
    # decision at 14:55 would pull that later field into a bundle shared by the day.
    for row in data["contract-day"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["known_at"] = shanghai("2025-01-02", "14:40")
            row["availability"] = {"settle": shanghai("2025-01-02", "14:55")}
    for day in ("2025-01-02", "2025-01-03"):
        for clock in ("14:45", "14:55"):
            stamp = shanghai(day, clock)
            data["example-bars"].append(
                {"day": day, "subject": "IF", "symbol": "IF", "timestamp": stamp, "close": 3000.0}
            )
            for symbol in ("CFFEX.IF2502", "CFFEX.IF2503"):
                data["contract-bars-5m"].append(
                    {
                        "day": day,
                        "subject": "IF",
                        "symbol": symbol,
                        "timestamp": stamp,
                        "open": 3000.0,
                        "high": 3000.0,
                        "low": 3000.0,
                        "close": 3000.0,
                        "volume": 100.0,
                    }
                )
    result = run(tmp_path, env(data))
    entries = [
        (e["index"], e["status"])
        for e in result.run["strategies"][0]["universe"]
        if e["day"] == "2025-01-02"
    ]
    assert entries == [(0, "hold"), (1, "roll"), (2, "roll"), (3, "roll")]
    assert _universe(result, "2025-01-03")["contract"] == "CFFEX.IF2503"


def test_allocation_rows_link_to_the_weight_decision_they_come_from(tmp_path, env):
    data = rows()
    ih = "CFFEX.IH2502"
    for day in trading_days():
        data["contract-day"].append(
            {
                "day": day,
                "subject": "IH",
                "product": "IH",
                "symbol": ih,
                "listing_date": "2024-06-01",
                "timestamp": shanghai(day, "15:00"),
                "known_at": shanghai(day, "15:00"),
                "open_interest": 1500.0,
                "volume": 10.0,
                "multiplier": 300.0,
                "margin_rate": 0.1,
                "settle": 3000.0,
                "maturity_date": "2025-02-21",
            }
        )
    for day in ("2025-01-02", "2025-01-03"):
        for clock in ("09:35", "15:00"):
            stamp = shanghai(day, clock)
            data["example-bars"].append(
                {"day": day, "subject": "IH", "symbol": "IH", "timestamp": stamp, "close": 3000.0}
            )
            data["contract-bars-5m"].append(
                {
                    "day": day,
                    "subject": "IH",
                    "symbol": ih,
                    "timestamp": stamp,
                    "open": 3000.0,
                    "high": 3000.0,
                    "low": 3000.0,
                    "close": 3000.0,
                    "volume": 100.0,
                }
            )
    # IF has no initial state, so its targets gap while IH's fill.
    result = run(tmp_path, env(data, initial={"IH": ih}, products=("IF", "IH")))
    tables = result.instances["strategy-1"].tables
    decisions = tables["decisions"].to_pylist()
    assert [(r["decision_id"], r["symbol"]) for r in decisions][:2] == [
        ("2025-01-02#0", "IF"),
        ("2025-01-02#1", "IH"),
    ]
    allocations = tables["allocations"].to_pylist()
    assert [r["decision_id"] for r in allocations if r["requested_quantity"] is None] == [
        "2025-01-02#0",
        "2025-01-02#2",
        "2025-01-03#0",
        "2025-01-03#2",
    ]
    filled = [r for r in allocations if r["requested_quantity"] is not None]
    assert [(r["decision_id"], r["requested_quantity"]) for r in filled] == [
        ("2025-01-02#1", 2.0),
        ("2025-01-02#3", 2.0),
        ("2025-01-03#1", 2.0),
        ("2025-01-03#3", 2.0),
    ]
    orders = [r for r in tables["orders"].to_pylist() if r["kind"] == "decision"]
    assert [(r["decision_id"], r["symbol"]) for r in orders] == [("2025-01-02#1", ih)]


def test_a_night_bar_keeps_the_trading_day_of_its_row(tmp_path, env):
    data = rows()
    # A bar stamped 21:00 on 2025-01-02 belongs to the 2025-01-03 trading day.
    stamp = shanghai("2025-01-02", "21:00")
    data["example-bars"].append(
        {"day": "2025-01-03", "subject": "IF", "symbol": "IF", "timestamp": stamp, "close": 3000.0}
    )
    for symbol in ("CFFEX.IF2502", "CFFEX.IF2503"):
        data["contract-bars-5m"].append(
            {
                "day": "2025-01-03",
                "subject": "IF",
                "symbol": symbol,
                "timestamp": stamp,
                "open": 3000.0,
                "high": 3000.0,
                "low": 3000.0,
                "close": 3000.0,
                "volume": 100.0,
            }
        )
    result = run(tmp_path, env(data))
    decisions = [
        r["decision_id"]
        for r in result.instances["strategy-1"].tables["decisions"].to_pylist()
        if r["trading_date"].isoformat() == "2025-01-03"
    ]
    assert decisions == ["2025-01-03#0", "2025-01-03#1", "2025-01-03#2"]


def test_a_weight_strategy_is_never_bound_to_an_account(tmp_path, env, monkeypatch):
    import weight_stub

    bound = []

    class BoundWeights(weight_stub.WeightStub):
        def bind_account(self, share):
            bound.append(share)

    monkeypatch.setitem(weight_stub.STRATEGIES, "BoundWeights", BoundWeights)
    config = env(rows())
    data = yaml.safe_load(config.read_text())
    data["strategies"][0]["klass"] = "BoundWeights"
    config.write_text(yaml.safe_dump(data))
    result = run(tmp_path, config)
    assert bound == []
    assert result.instances["strategy-1"].tables["allocations"].num_rows == 4
