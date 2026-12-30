import importlib
import json
from datetime import date, timedelta

import pytest
import weight_stub
import yaml
from joseph_dal.coverage import CoverageCell
from test_batch_weights import CAPABILITIES, ROOT, default_sources, rows, shanghai

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results
from joseph_mini.batch_universe import (
    framework_cells,
    framework_minute_interval,
    minute_interval_warning,
)
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weights import WeightReplay

DAYS = ("2025-01-02", "2025-01-03")
CLOCKS = ("09:35", "15:00")


def minute_rows(interval, **extra):
    return [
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
            "interval": interval,
            **extra,
        }
        for day in DAYS
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
        for clock in CLOCKS
    ]


@pytest.fixture
def build(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples" / "batch-fixture"))
    monkeypatch.syspath_prepend(str(ROOT / "tests"))

    def make(data, klasses=("MinuteClockStub",)):
        path = tmp_path / "rows.json"
        path.write_text(json.dumps(data))
        monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        credentials = tmp_path / "xdg" / "joseph" / ".env"
        credentials.parent.mkdir(parents=True, exist_ok=True)
        credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
        credentials.chmod(0o600)
        config = {
            "plugins": ["minute_interval_stub"],
            "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
            "accounts": [
                {"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}
            ],
            "strategies": [
                {
                    "id": f"strategy-{index}",
                    "portfolio": "equal",
                    "accounts": ["main"],
                    "klass": klass,
                    "params": {
                        "weight": 0.3,
                        "products": ["IF"],
                        "primary_instrument": "CFFEX.IF2502",
                    },
                }
                for index, klass in enumerate(klasses, 1)
            ],
            "dal": {
                "cache_dir": "cache",
                "sources": default_sources((*CAPABILITIES, "spot-bar-minute")),
            },
            "trading_gateway": {
                "params": {"fill_timing": weight_stub.STRATEGIES["WeightStub"].decision_timing}
            },
        }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    return make


def dataset(*minute, spot=()):
    data = rows()
    data["future-bar-minute"] = [row for group in minute for row in group]
    data["spot-bar-minute"] = list(spot)
    return data


def run(tmp_path, config):
    run_batch(
        load_config(config, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path / "work",
        output=tmp_path / "out",
        date_source="cli",
    )
    return read_results(tmp_path / "out")


def minute_intervals(result, instance):
    return sorted(
        {
            cell["interval"]
            for entry in next(
                item for item in result.manifest["instances"] if item["instance_id"] == instance
            )["provenance"]
            if entry["capability"] == "future-bar-minute"
            for revision in entry["revisions"]
            for cell in revision["scope"]
        }
    )


def codes(result, instance):
    return [item["code"] for item in result.instances[instance].summary["warnings"]]


def test_one_minute_clock_runs_one_minute_execution_bars(tmp_path, build, capsys, monkeypatch):
    import joseph_mini.batch_weight_replay as replay_module

    def unexpected(*args, **kwargs):
        pytest.fail("a fixed physical contract must not trigger selector admission")

    monkeypatch.setattr(replay_module, "_admit_group", unexpected)
    result = run(tmp_path, build(dataset(minute_rows(1))))
    assert minute_intervals(result, "strategy-1") == [1]
    assert "minute_interval_mismatch" not in codes(result, "strategy-1")
    assert "minute_interval_mismatch" not in capsys.readouterr().err
    replay = WeightReplay(("IF",), "UTC", EpisodeSizing(1), 1, "fixture", None, bar_interval=1)
    day = date(2025, 1, 2)
    row = {**minute_rows(1)[0], "timestamp": "2025-01-02T09:35:00+00:00"}
    replay.retain_bar_window(day, 0, (day,), replay.load_bars([row]))
    (bar,) = replay.bars.values()
    assert bar.timestamp - bar.open_time == timedelta(minutes=1)


def test_five_minute_clocks_keep_the_registry_interval(tmp_path, build):
    cell = CoverageCell("future-bar-minute", date(2025, 1, 2), "IF", 5)
    spot = CoverageCell("spot-bar-minute", date(2025, 1, 2), "IF", 1)
    daily = CoverageCell("future-bar", date(2025, 1, 2), "IF")
    assert framework_minute_interval("future-bar-minute", {"future-bar-minute": {cell}}) == 5
    assert framework_minute_interval("spot-bar-minute", {"spot-bar-minute": {spot}}) == 5
    assert framework_minute_interval("future-bar", {"future-bar": {daily}}) == 5
    assert {item.interval for item in framework_cells((), (date(2025, 1, 2),), "IF")} == {5}
    replay = WeightReplay(("IF",), "UTC", EpisodeSizing(1), 1, "fixture", None)
    day = date(2025, 1, 2)
    row = {**minute_rows(5)[0], "timestamp": "2025-01-02T09:35:00+00:00"}
    replay.retain_bar_window(day, 0, (day,), replay.load_bars([row]))
    (bar,) = replay.bars.values()
    assert bar.timestamp - bar.open_time == timedelta(minutes=5)
    result = run(tmp_path, build(dataset(minute_rows(5)), ("FiveMinuteClockStub",)))
    assert minute_intervals(result, "strategy-1") == [5]
    assert "minute_interval_mismatch" not in codes(result, "strategy-1")


def test_replay_guard_names_the_cell_and_its_row_intervals(tmp_path, build):
    first = minute_rows(1, cell_interval=1)
    first[1] = {**first[1], "interval": 5}
    with pytest.raises(BatchError, match=r"future-bar-minute cell IF on 2025-01-02.*several.*1, 5"):
        run(tmp_path, build(dataset(first)))


def test_row_interval_differing_from_the_bar_interval_is_distinguished(tmp_path, build):
    wrong = minute_rows(5, cell_interval=1)
    with pytest.raises(BatchError, match=r"row interval 5 that differs from the instance bar") as e:
        run(tmp_path, build(dataset(wrong)))
    assert "several" not in str(e.value)


def test_admission_refuses_one_demand_at_several_intervals_before_any_day_executes(tmp_path, build):
    data = dataset(minute_rows(1), minute_rows(5))
    config = build(data, ("DualIntervalStub",))
    stub = importlib.import_module("minute_interval_stub").DualIntervalStub
    stub.executed.clear()
    with pytest.raises(
        BatchError, match=r"future-bar-minute.*unsupported minute interval: \[1, 5\]"
    ):
        run(tmp_path, config)
    assert stub.executed == []


def test_one_and_five_minute_cells_coexist_in_one_batch(tmp_path, build):
    config = build(
        dataset(minute_rows(1), minute_rows(5)), ("MinuteClockStub", "FiveMinuteClockStub")
    )
    result = run(tmp_path, config)
    assert minute_intervals(result, "strategy-1") == [1]
    assert minute_intervals(result, "strategy-2") == [5]
    revisions = {
        instance: {
            revision["revision_id"]
            for entry in next(
                item for item in result.manifest["instances"] if item["instance_id"] == instance
            )["provenance"]
            if entry["capability"] == "future-bar-minute"
            for revision in entry["revisions"]
        }
        for instance in ("strategy-1", "strategy-2")
    }
    assert revisions["strategy-1"].isdisjoint(revisions["strategy-2"])
    for instance in ("strategy-1", "strategy-2"):
        assert "minute_interval_mismatch" not in codes(result, instance)


def test_interval_mismatch_warns_and_the_run_continues(tmp_path, build, capsys):
    data = dataset(minute_rows(1), spot=minute_rows(5, symbol="IF"))
    result = run(tmp_path, build(data, ("MixedDemandStub",)))
    (warning,) = [
        item
        for item in result.instances["strategy-1"].summary["warnings"]
        if item["code"] == "minute_interval_mismatch"
    ]
    assert warning["demands"] == [
        {"capability": "future-bar-minute", "interval": 1, "component": "clock"},
        {
            "capability": "future-bar-minute",
            "interval": 1,
            "component": "framework execution bars",
        },
        {"capability": "spot-bar-minute", "interval": 5, "component": "MixedDemandStub"},
    ]
    assert "minute_interval_mismatch for MixedDemandStub" in capsys.readouterr().err


def test_single_interval_demands_make_no_warning():
    cell = CoverageCell("future-bar-minute", date(2025, 1, 2), "IF", 1)
    other = CoverageCell("spot-bar-minute", date(2025, 1, 2), "IF", 1)
    cells = {"future-bar-minute": {cell}, "spot-bar-minute": {other}}
    assert minute_interval_warning("future-bar-minute", cells, [cell], "strategy") is None
    mixed = {
        **cells,
        "spot-bar-minute": {CoverageCell("spot-bar-minute", date(2025, 1, 2), "IF", 5)},
    }
    assert minute_interval_warning("future-bar-minute", mixed, [cell], "strategy") is not None
