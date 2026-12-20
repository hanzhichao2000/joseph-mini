"""In-memory DAL providers reach the composed Batch with no cache, work directory or revision.

The plugin below is an engineering counterexample: its rows are generated from a fixed
table, carry a vendor-style adjusted close and arrive at an assumed session close. They
prove the admission path, never a market result. Such a batch runs in memory and returns
its published result; the command, which always names an output directory, refuses the
configuration before any provider is consulted.
"""

import json
import logging
import sys
import tempfile
from datetime import date, datetime, timedelta
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest
import yaml
from joseph_dal import CapabilityDeclaration
from test_batch_weights import local

from joseph_mini import notebook
from joseph_mini.batch import BatchError, run_batch, runtime_context
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import ConfigError, validate_batch_config
from joseph_mini.batch_results import PublishedBatch
from joseph_mini.daily_securities import DailySecurity

SYMBOLS = ("NYSE_ARCA.A", "NYSE_ARCA.B", "NYSE_ARCA.C", "NYSE_ARCA.H")
TRADED = SYMBOLS[:3]
FIRST = date(2024, 11, 25)
SESSIONS = tuple(
    FIRST + timedelta(days=n) for n in range(10) if (FIRST + timedelta(days=n)).weekday() < 5
)
START, END = SESSIONS[3], SESSIONS[-1]
CLOSES = {
    SYMBOLS[0]: (100, 100, 100, 110, 110, 121, 121, 121, 121, 121),
    SYMBOLS[1]: (100, 100, 100, 120, 120, 120, 120, 120, 120, 120),
    SYMBOLS[2]: (100, 100, 100, 100, 108, 108, 108, 108, 108, 108),
    SYMBOLS[3]: (100, 100, 100, 100, 100, 100, 100, 100, 100, 100),
}
# A vendor-style adjusted close: smooth, independent of the raw close's ex-date drop.
LEVELS = {symbol: tuple(100 * 1.01**n for n in range(10)) for symbol in SYMBOLS}
LEVELS[SYMBOLS[1]] = (100, 100, 100, 103, 103, 103, 103, 103, 103, 103)
EX_DATE = SESSIONS[5]
DIVIDEND = {SYMBOLS[0]: 1.0}

DAILY_DECLARATION = CapabilityDeclaration(
    capability_id="daily_bars",
    source="memory_fixture",
    schema_version="memory-v1",
    history_mode="by_date",
)
CALENDAR_DECLARATION = CapabilityDeclaration(
    capability_id="trading_calendar",
    source="memory_fixture",
    schema_version="memory-v1",
    history_mode="by_date",
)


def stamp(day):
    return datetime.fromisoformat(local(day.isoformat(), "21:00"))


def daily_row(symbol, index):
    day = SESSIONS[index]
    dividend = DIVIDEND.get(symbol, 0.0) if day == EX_DATE else 0.0
    moment = stamp(day).isoformat()
    return {
        "symbol": symbol,
        "subject": symbol,
        "day": day.isoformat(),
        "date": day.isoformat(),
        "asset_type": "ETF",
        "source": "memory_fixture",
        "price_basis": "unadjusted",
        "adj_close_basis": "vendor",
        "close": CLOSES[symbol][index] - dividend,
        "volume": 1000,
        "adj_close": LEVELS[symbol][index],
        "dividend": dividend,
        "split": 1.0,
        "payment": day.isoformat() if dividend else None,
        "tradable": True,
        "timestamp": moment,
        "known_at": moment,
    }


class MemoryCalendarSource:
    provider_id = "memory_calendar"
    declaration = CALENDAR_DECLARATION
    availability = "scheduled_calendar"

    def rows(self, demand):
        for cell in sorted(demand, key=lambda item: item.day):
            moment = datetime.fromisoformat(local(cell.day.isoformat(), "00:00"))
            yield (
                cell,
                moment,
                {
                    "trade_date": cell.day,
                    "day": cell.day,
                    "is_trading": cell.day in SESSIONS,
                    "timestamp": moment,
                },
            )


class MemoryCalendar:
    provider_id = "memory_calendar"
    memory_batch = True
    transports = ("live",)
    replay_policy = "idempotent_refetch"
    capabilities = (CALENDAR_DECLARATION,)
    constructed = 0

    def __init__(self):
        type(self).constructed += 1

    def memory_sources(self, capability, settings):
        if capability != "trading_calendar" or settings.get("calendar") != "XNYS":
            raise ValueError("calendar settings do not match")
        return MemoryCalendarSource()


class MemoryDailySource:
    provider_id = "memory_daily"
    declaration = DAILY_DECLARATION
    availability = "assumed_session_close"

    def __init__(self, mappings):
        self.mappings = dict(mappings)
        self.requests = 0

    def rows(self, demand):
        self.requests += 1
        for cell in sorted(demand, key=lambda item: (item.day, item.symbol)):
            if cell.symbol in self.mappings and cell.day in SESSIONS:
                yield cell, stamp(cell.day), daily_row(cell.symbol, SESSIONS.index(cell.day))


class MemoryDaily:
    provider_id = "memory_daily"
    memory_batch = True
    transports = ("live",)
    replay_policy = "idempotent_refetch"
    capabilities = (DAILY_DECLARATION,)
    sources: ClassVar[list[MemoryDailySource]] = []

    @staticmethod
    def validate_daily_universe(config):
        dal = config["dal"]
        if dal.get("cache_dir") or dal.get("revisions") or dal.get("corporate_actions"):
            return False
        declared = dal["memory"]["providers"]["memory_daily"]["mappings"]
        return {item["symbol"] for item in declared} == {
            item["symbol"] for item in config["universe"]
        }

    def memory_sources(self, capability, settings):
        if capability != "daily_bars":
            raise ValueError("daily only")
        source = MemoryDailySource(
            {item["symbol"]: item["ticker"] for item in settings["mappings"]}
        )
        type(self).sources.append(source)
        return source


@pytest.fixture
def plugin(monkeypatch):
    module = ModuleType("memory_fixture_plugin")
    module.DAL_PROVIDERS = {"memory_daily": MemoryDaily, "memory_calendar": MemoryCalendar}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    MemoryDaily.sources.clear()
    MemoryCalendar.constructed = 0
    return module


def mappings(symbols=SYMBOLS):
    return [
        {
            "symbol": symbol,
            "ticker": symbol.split(".")[1],
            "start": SESSIONS[0].isoformat(),
            "end": SESSIONS[-1].isoformat(),
        }
        for symbol in symbols
    ]


def document(**overrides):
    doc = {
        "decision_path": "composed",
        "mode": "event",
        "timezone": "America/New_York",
        "start": START.isoformat(),
        "end": END.isoformat(),
        "plugins": ["memory_fixture_plugin"],
        "portfolios": [
            {"id": "p", "klass": "joseph_alpha.components.EqualWeight", "params": {"gross": 1.0}}
        ],
        "accounts": [{"id": "main", "initial_capital": 100000, "lot_size": 1}],
        "strategies": [
            {
                "id": "decision",
                "portfolio": "p",
                "accounts": ["main"],
                "klass": "joseph_alpha.components.TopK",
                "params": {"k": 1, "threshold": 0.0},
                "instruments": list(TRADED),
                "signals": ["score"],
                "schedule": {"at": "trading_day_close", "every_trading_days": 1},
            }
        ],
        "factors": [
            {
                "id": "trend",
                "klass": "joseph_alpha.components.Momentum",
                "inputs": ["adj_close"],
                "params": {"lookback": 2},
            }
        ],
        "signal_generators": [
            {
                "id": "score",
                "factors": ["trend"],
                "klass": "joseph_alpha.signals.ReturnScore",
                "params": {"unit": "ratio"},
            }
        ],
        "universe": [{"symbol": symbol, "name": symbol} for symbol in SYMBOLS],
        "dal": {
            "sources": {"daily_bars": ["memory_daily"], "trading_calendar": ["memory_calendar"]},
            "memory": {
                "providers": {
                    "memory_daily": {"calendar": "XNYS", "mappings": mappings()},
                    "memory_calendar": {"calendar": "XNYS"},
                }
            },
        },
        "trading_gateway": {
            "klass": "NaiveBarGateway",
            "params": {"participation": 1.0, "commission_bp": 5},
        },
    }
    doc.update(overrides)
    return doc


def write(tmp_path, doc):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def isolated(tmp_path, monkeypatch):
    """Keep every home, cache and temporary location a run could touch under tmp_path."""
    scratch = tmp_path / "home" / "tmp"
    scratch.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))


def memory_run(tmp_path, doc):
    config = validate_batch_config(doc)
    return run_batch(config, base_dir=tmp_path, runtime=runtime_context(config), date_source="cli")


def without_cell(day, symbol):
    """A daily source that drops one demanded cell, like a vendor gap."""
    original = MemoryDailySource.rows

    def rows(self, demand):
        for cell, moment, row in original(self, demand):
            if (cell.day, cell.symbol) != (day, symbol):
                yield cell, moment, row

    return rows


def test_daily_and_calendar_providers_must_agree_on_exchange():
    data = document()
    data["dal"]["memory"]["providers"]["memory_calendar"]["calendar"] = "XSHG"
    with pytest.raises(ValueError, match="same exchange calendar"):
        validate_batch_config(data)


def test_memory_config_rejects_every_persistent_companion():
    validate_batch_config(document())
    dal = document()["dal"]
    for change, message in (
        ({"cache_dir": "cache"}, "cannot be combined with dal.cache_dir"),
        # The independent action evidence guard fires first and still refuses.
        ({"corporate_actions": {"source": "daily_bars"}}, "corporate actions require"),
        ({"revisions": {"daily_bars": ["rev"]}}, "explicit replay requires pins"),
        ({"replay_manifests": {"daily_bars": "m.json"}}, "explicit replay requires pins"),
        (
            {"expected_records": {"daily_bars": "r.json", "trading_calendar": "c.json"}},
            "expected records require exactly one revision",
        ),
        (
            {
                "sources": {
                    "daily_bars": ["memory_daily", "other"],
                    "trading_calendar": ["memory_calendar"],
                }
            },
            "share a source",
        ),
        ({"sources": {"daily_bars": ["memory_daily"]}}, "exactly one source"),
        (
            {"sources": {"daily_bars": ["memory_daily"], "trading_calendar": ["memory_daily"]}},
            "exactly one source",
        ),
        (
            {
                "memory": {
                    "providers": {
                        "memory_daily": {"calendar": "XNYS", "mappings": mappings()},
                        "memory_calendar": {"calendar": "XNYS", "mappings": mappings()},
                    }
                }
            },
            "takes no mappings",
        ),
        (
            {
                "memory": {
                    "providers": {
                        "memory_daily": {"calendar": "XNYS"},
                        "memory_calendar": {"calendar": "XNYS"},
                    }
                }
            },
            "requires symbol mappings",
        ),
        (
            {
                "memory": {
                    "providers": {
                        "memory_daily": {"calendar": "", "mappings": mappings()},
                        "memory_calendar": {"calendar": "XNYS"},
                    }
                }
            },
            "calendar name",
        ),
        (
            {
                "memory": {
                    "providers": {
                        "memory_daily": {
                            "calendar": "XNYS",
                            "mappings": mappings()
                            + [
                                {
                                    "symbol": "NYSE_ARCA.X",
                                    "ticker": "a",
                                    "start": "2024-11-25",
                                    "end": "2024-12-06",
                                }
                            ],
                        },
                        "memory_calendar": {"calendar": "XNYS"},
                    }
                }
            },
            "repeats a symbol or ticker",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            validate_batch_config({**document(), "dal": {**dal, **change}})
    with pytest.raises(ConfigError, match="exactly the universe symbols"):
        validate_batch_config(
            {
                **document(),
                "dal": {
                    **dal,
                    "memory": {
                        "providers": {
                            "memory_daily": {"calendar": "XNYS", "mappings": mappings(TRADED)},
                            "memory_calendar": {"calendar": "XNYS"},
                        }
                    },
                },
            }
        )


def test_cli_refuses_an_output_directory_before_any_memory_data(
    plugin, tmp_path, monkeypatch, capsys
):
    isolated(tmp_path, monkeypatch)
    path = write(tmp_path, document())
    before = set(tmp_path.rglob("*"))
    assert main(["batch", "--path-config", str(path), "--dir-output", str(tmp_path / "out")]) != 0
    assert "cannot publish to an output directory" in capsys.readouterr().err
    assert MemoryCalendar.constructed == 0 and MemoryDaily.sources == []
    assert set(tmp_path.rglob("*")) == before


requires_memory = pytest.mark.skipif(
    find_spec("joseph_alpha.signals") is None or find_spec("joseph_dal.memory_batch") is None,
    reason="requires Alpha composed signals and DAL in-memory admission",
)


@requires_memory
def test_composed_batch_runs_in_memory_without_any_file(plugin, tmp_path, monkeypatch, caplog):
    isolated(tmp_path, monkeypatch)
    write(tmp_path, document())
    before = set(tmp_path.rglob("*"))
    with caplog.at_level(logging.INFO):
        published = memory_run(tmp_path, document())
    assert isinstance(published, PublishedBatch)
    assert MemoryCalendar.constructed == 1 and len(MemoryDaily.sources) == 1
    assert MemoryDaily.sources[0].requests == 1
    provenance = published.manifest["instances"][0]["provenance"]
    assert [
        (entry["capability"], entry["mode"], entry["availability"]) for entry in provenance
    ] == [
        ("trading_calendar", "memory", "scheduled_calendar"),
        ("daily_bars", "memory", "assumed_session_close"),
    ]
    assert provenance[1]["rows"] == 4 * len(SESSIONS)
    assert all(entry["revisions"][0]["revision_id"] for entry in provenance)
    assert published.manifest["status"] == "complete" and published.manifest["run"] == "run.json"
    assert published.run is not None and "memory_fixture" in json.dumps(published.run)
    decisions = published.instances["decision"].tables["decisions"].to_pylist()
    assert {row["symbol"] for row in decisions if row["weight"] > 0} == {SYMBOLS[1], SYMBOLS[0]}
    assert set(tmp_path.rglob("*")) == before, sorted(set(tmp_path.rglob("*")) - before)
    assert not (tmp_path / "xdg-cache").exists()
    for token in ("adj_close", "121", "120", "108"):
        assert token not in caplog.text


@requires_memory
def test_notebook_runs_a_memory_batch_in_process(plugin, tmp_path, monkeypatch, capsys):
    pytest.importorskip("exchange_calendars")
    isolated(tmp_path, monkeypatch)
    # 2024-12-02 to 2024-12-04: three fixture weekdays that are all XNYS sessions.
    path = write(tmp_path, document(start=SESSIONS[5].isoformat()))
    before = set(tmp_path.rglob("*"))
    run = notebook.run(notebook.load(path))
    assert run.output is None and run.work is None and run.published is not None
    result = notebook.read_results(run, calendar="XNYS")
    assert result is run.published
    assert "Results: 1 account, 3 sessions; run in memory" in capsys.readouterr().out
    assert set(tmp_path.rglob("*")) == before


@requires_memory
def test_notebook_memory_failure_keeps_no_diagnostic(plugin, tmp_path, monkeypatch):
    isolated(tmp_path, monkeypatch)
    monkeypatch.setattr(MemoryDailySource, "rows", without_cell(SESSIONS[4], SYMBOLS[2]))
    path = write(tmp_path, document())
    before = set(tmp_path.rglob("*"))
    with pytest.raises(
        notebook.NotebookRunError,
        match="insufficient coverage for daily_bars: 1 missing cells on 2024-11-29",
    ):
        notebook.run(notebook.load(path))
    assert set(tmp_path.rglob("*")) == before


@requires_memory
def test_notebook_memory_result_failure_keeps_no_diagnostic(plugin, tmp_path, monkeypatch):
    pytest.importorskip("exchange_calendars")
    isolated(tmp_path, monkeypatch)
    config = notebook.load(write(tmp_path, document(start=SESSIONS[5].isoformat())))
    before = set(tmp_path.rglob("*"))
    run = notebook.run(config)
    run.published.run["account_daily"].pop()
    with pytest.raises(notebook.NotebookRunError, match="in-memory run kept no files"):
        notebook.read_results(run, calendar="XNYS")
    assert set(tmp_path.rglob("*")) == before


@requires_memory
def test_notebook_memory_run_reports_progress_through_the_same_display(
    plugin, tmp_path, monkeypatch
):
    pytest.importorskip("exchange_calendars")
    ipy_display = pytest.importorskip("IPython.display")
    isolated(tmp_path, monkeypatch)
    monkeypatch.delenv("CI", raising=False)
    shown = []

    class Handle:
        def update(self, value):
            shown.append(value)

    monkeypatch.setattr(
        ipy_display, "display", lambda value, **_: (shown.append(value), Handle())[1]
    )
    run = notebook.run(notebook.load(write(tmp_path, document())), progress=True)
    assert run.published is not None
    assert shown[0] == "Batch: starting" and shown[-1].startswith("Batch complete")
    assert any(text.startswith("Batch · replay") for text in shown)


@requires_memory
def test_gap_is_reported_like_file_preflight(plugin, tmp_path, monkeypatch):
    isolated(tmp_path, monkeypatch)
    monkeypatch.setattr(MemoryDailySource, "rows", without_cell(SESSIONS[4], SYMBOLS[2]))
    write(tmp_path, document())
    with pytest.raises(
        BatchError, match="insufficient coverage for daily_bars: 1 missing cells on 2024-11-29"
    ):
        memory_run(tmp_path, document())
    assert not (tmp_path / "xdg-cache").exists()


def test_memory_provider_without_declared_settings_fails_before_data(plugin, tmp_path, monkeypatch):
    isolated(tmp_path, monkeypatch)
    doc = document()
    del doc["dal"]["memory"]["providers"]["memory_calendar"]
    write(tmp_path, doc)
    with pytest.raises(ConfigError, match="every source"):
        memory_run(tmp_path, doc)
    assert MemoryDaily.sources == []


@requires_memory
def test_file_registration_in_memory_batch_fails_before_fetch(plugin, tmp_path, monkeypatch):
    isolated(tmp_path, monkeypatch)
    monkeypatch.setattr(MemoryCalendar, "memory_batch", False)
    write(tmp_path, document())
    with pytest.raises(BatchError, match="registration must match"):
        memory_run(tmp_path, document())
    assert MemoryDaily.sources == []


@requires_memory
def test_source_errors_surface_as_data_access_failures(plugin, tmp_path, monkeypatch):
    isolated(tmp_path, monkeypatch)

    def broken(self, demand):
        raise ValueError("vendor returned incomplete coverage")
        yield  # pragma: no cover

    monkeypatch.setattr(MemoryDailySource, "rows", broken)
    write(tmp_path, document())
    with pytest.raises(BatchError) as caught:
        memory_run(tmp_path, document())
    assert "data access failed for daily_bars" in str(caught.value)
    assert "vendor returned" not in str(caught.value)


def test_memory_adapter_uses_vendor_adjustment_without_rebuilding_it():
    strategy = SimpleNamespace(
        primary_instrument=SYMBOLS[0],
        warmup_sessions=3,
        lookback_sessions=2,
        lot_size=1,
        timezone="America/New_York",
    )
    executor = DailySecurity(strategy, SYMBOLS, None, memory_rows=True)
    executor.calendar = SESSIONS
    rows = [daily_row(symbol, index) for index in range(len(SESSIONS)) for symbol in SYMBOLS]
    rebuilt = {(row["day"], row["symbol"]): row for row in executor._security_rows(rows)}
    ex = rebuilt[(EX_DATE.isoformat(), SYMBOLS[0])]
    assert ex["adj_close_basis"] == "vendor"
    assert ex["payment"] == EX_DATE.isoformat() and ex["dividend"] == 1.0
    assert ex["adj_close"] == pytest.approx(LEVELS[SYMBOLS[0]][5])
