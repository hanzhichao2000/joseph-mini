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


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.syspath_prepend(str(ROOT / "tests"))

    def build(data, *, sources=None, universe=RULE, initial=None, weight=0.6):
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
            "strategies": [{"klass": "WeightStub", "params": {"weight": weight}}],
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


def run(tmp_path, config, output="out"):
    run_batch(
        load_config(config, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path,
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
    assert [(entry["day"], entry["contract"], entry["status"]) for entry in universe] == [
        ("2025-01-02", "CFFEX.IF2502", "hold"),
        ("2025-01-03", "CFFEX.IF2502", "gap"),
    ]
    assert all(entry["rule"] == {"name": "oi", "version": "1"} for entry in universe)


def test_missing_initial_state_is_an_explicit_gap(tmp_path, env):
    result = run(tmp_path, env(rows(), initial={}))
    tables = result.instances["strategy-1"].tables
    assert tables["orders"].num_rows == 0
    assert all("universe gap" in row["reason"] for row in tables["allocations"].to_pylist())
    assert [entry["status"] for entry in result.run["strategies"][0]["universe"]] == ["gap", "gap"]
    assert [row["weight"] for row in tables["decisions"].to_pylist()] == [0.6] * 4


def test_framework_demands_need_sources_and_a_rule(tmp_path, env):
    data = rows()
    sources = {c: ["fixture"] for c in CAPABILITIES if c != "contract-day"}
    with pytest.raises(BatchError, match="configure sources for each demand"):
        run(tmp_path, env(data, sources=sources))
    with pytest.raises(BatchError, match="needs a universe rule"):
        run(tmp_path, env(data, universe=None))
