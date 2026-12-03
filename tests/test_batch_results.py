import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from joseph_mini.batch_results import (
    BatchInstanceResult,
    read_results,
    reserve_output,
    write_results,
)
from joseph_mini.trading.day_engine import TradingDayEngine
from joseph_mini.trading.economics import ProductCommissionConfig
from joseph_mini.trading.models import Bar

START, END = date(2024, 1, 3), date(2024, 1, 4)
SYMBOL = "CFFEX.IF2401"


@pytest.fixture
def instance():
    engine = TradingDayEngine(
        initial_capital=10_000,
        multiplier=10,
        margin_rate=0.1,
        commission_config=ProductCommissionConfig(fixed_per_lot=2),
    )
    results = []
    for day in (START, END):
        timestamp = datetime.combine(day, time(10))
        bar = Bar(
            timestamp=timestamp,
            open_time=timestamp - timedelta(minutes=5),
            trading_date=day,
            symbol=SYMBOL,
            open=100,
            high=100,
            low=100,
            close=100,
            volume=10,
        )
        result = engine.replay_target_day(
            trading_date=day,
            opportunities=[(SYMBOL, 1, {SYMBOL}, {SYMBOL: bar})],
            settlement_price={SYMBOL: 101},
            margin_rates={SYMBOL: 0.1},
            settlement_timestamp=datetime.combine(day, time(15)),
        )
        results.append((day, result))
    return BatchInstanceResult(
        "strategy-1",
        "Example",
        tuple(results),
        [{"capability": "bars", "provider": "fixture", "revisions": []}],
        "same_close",
    )


def test_round_trip_keeps_settlement_and_counts_cumulative_ledger_once(tmp_path, instance):
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    warm.mkdir()
    for path in (cold, warm):
        reserve_output(path)
        write_results(path, START, END, [instance])

    result = read_results(cold)
    assert result == read_results(warm)
    published = result.instances["strategy-1"]
    assert published.summary == {
        "terminal_equity": instance.days[-1][1].capital,
        "total_fees": 2.0,
        "fill_count": 1,
    }
    assert result.manifest["instances"][0]["provenance"] == instance.provenance
    assert result.manifest["instances"][0]["look_ahead_sensitive"] is True
    assert published.tables["daily"]["trading_date"].to_pylist() == [START, END]
    assert published.tables["daily"]["fees"].to_pylist() == [2.0, 0.0]
    assert published.tables["fills"]["fee"].to_pylist() == [2.0]
    assert published.tables["positions"].num_rows == 2
    assert published.tables["ledger"].num_rows == len(instance.days[-1][1].entries)

    with pytest.raises(ValueError, match="new or empty"):
        reserve_output(cold)
    assert read_results(cold) == result


def test_flat_no_signal_days_keep_daily_equity(tmp_path):
    engine = TradingDayEngine(
        initial_capital=10_000,
        multiplier=10,
        margin_rate=0.1,
        commission_config=ProductCommissionConfig(fixed_per_lot=2),
    )
    timestamp = datetime.combine(END, time(10))
    bar = Bar(
        timestamp=timestamp,
        open_time=timestamp - timedelta(minutes=5),
        trading_date=END,
        symbol=SYMBOL,
        open=100,
        high=100,
        low=100,
        close=100,
        volume=10,
    )
    later = bar.model_copy(
        update={
            "timestamp": timestamp + timedelta(minutes=5),
            "open_time": timestamp,
        }
    )
    targets = [(SYMBOL, 1, {SYMBOL}, {SYMBOL: bar}), (SYMBOL, 0, {SYMBOL}, {SYMBOL: later})]
    final_day = END + timedelta(days=1)
    days = tuple(
        (
            day,
            engine.replay_target_day(
                trading_date=day,
                opportunities=targets if day == END else [],
                settlement_price=100,
                margin_rates={SYMBOL: 0.1},
                settlement_timestamp=datetime.combine(day, time(15)),
                finalize=day == final_day,
            ),
        )
        for day in (START, END, final_day)
    )
    instance = BatchInstanceResult("strategy-1", "Example", days, [], "same_close")
    reserve_output(tmp_path)
    write_results(tmp_path, START, final_day, [instance])
    published = read_results(tmp_path).instances["strategy-1"]
    assert published.tables["daily"]["trading_date"].to_pylist() == [START, END, final_day]
    assert published.tables["daily"]["fill_count"].to_pylist() == [0, 2, 0]
    assert published.tables["daily"]["equity"].to_pylist() == [10_000.0, 9_996.0, 9_996.0]
    assert published.summary["terminal_equity"] == 9_996.0
    assert published.tables["ledger"]["entry_type"].to_pylist().count("INIT") == 1


def test_interrupted_publication_rejected(tmp_path, instance):
    reserve_output(tmp_path)
    (tmp_path / instance.instance_id).mkdir()
    with pytest.raises(ValueError, match="manifest.json"):
        read_results(tmp_path)
    with pytest.raises(ValueError, match="new or empty"):
        reserve_output(tmp_path)


@pytest.mark.parametrize("changed", ["version", "path", "missing", "corrupt"])
def test_reader_rejects_incompatible_or_missing_results(
    tmp_path: Path, instance: BatchInstanceResult, changed: str
):
    reserve_output(tmp_path)
    write_results(tmp_path, START, END, [instance])
    manifest = tmp_path / "manifest.json"
    fills = tmp_path / instance.instance_id / "fills.parquet"
    if changed == "missing":
        fills.unlink()
    elif changed == "corrupt":
        fills.write_bytes(b"invalid")
    else:
        document = json.loads(manifest.read_text())
        if changed == "version":
            document["format_version"] = "v2"
        else:
            document["instances"][0]["files"]["fills"] = "../fills.parquet"
        manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        read_results(tmp_path)
