import json
from dataclasses import replace
from datetime import date

import pytest

from joseph_mini.batch_results import (
    BatchInstanceResult,
    read_results,
    reserve_output,
    write_results,
)

DAY = date(2025, 1, 2)


@pytest.fixture
def spot():
    return BatchInstanceResult(
        "strategy-1",
        "Spot",
        (),
        [],
        "next_close",
        decisions_recorded=True,
        sessions=(DAY,),
        nav_sessions=(DAY,),
        nav_start=DAY,
        spot_tables={
            "decisions": [],
            "strategy_checks": [],
            "orders": [],
            "fills": [],
            "nav": [{"day": DAY, "nav": "100"}],
            "spot_ledger": [
                {"day": DAY, "positions": [], "cash": "100", "receivables": [], "nav": "100"}
            ],
        },
    )


@pytest.mark.parametrize("timing", ["same_close", "next_open"])
def test_writer_rejects_non_next_close_spot(tmp_path, spot, timing):
    reserve_output(tmp_path)
    with pytest.raises(ValueError):
        write_results(
            tmp_path, DAY, DAY, [replace(spot, decision_timing=timing)], date_source="config"
        )
    with pytest.raises(ValueError):
        read_results(tmp_path)


@pytest.mark.parametrize("timing", ["same_close", "next_open"])
def test_reader_rejects_non_next_close_spot(tmp_path, spot, timing):
    reserve_output(tmp_path)
    write_results(tmp_path, DAY, DAY, [spot], date_source="config")
    path = tmp_path / "manifest.json"
    doc = json.loads(path.read_text())
    entry = doc["instances"][0]
    entry["decision_timing"] = timing
    entry["look_ahead_sensitive"] = timing == "same_close"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        read_results(tmp_path)


def test_reader_rejects_unordered_spot_ledger(tmp_path, spot):
    import pyarrow as pa
    import pyarrow.parquet as pq

    reserve_output(tmp_path)
    write_results(tmp_path, DAY, DAY, [spot], date_source="config")
    path = tmp_path / "strategy-1" / "spot_ledger.parquet"
    table = pq.read_table(path)
    pq.write_table(pa.concat_tables([table, table]), path)
    with pytest.raises(ValueError):
        read_results(tmp_path)


def test_reader_rejects_missing_nav_session(tmp_path, spot):
    import pyarrow.parquet as pq

    reserve_output(tmp_path)
    write_results(tmp_path, DAY, DAY, [spot], date_source="config")
    path = tmp_path / "strategy-1" / "nav.parquet"
    table = pq.read_table(path)
    pq.write_table(table.slice(0, 0), path)
    with pytest.raises(ValueError, match="nav days"):
        read_results(tmp_path)


def test_reader_rejects_tampered_expected_nav_sessions(tmp_path, spot):
    reserve_output(tmp_path)
    write_results(tmp_path, DAY, DAY, [spot], date_source="config")
    path = tmp_path / "run.json"
    run = json.loads(path.read_text())
    run["strategies"][0]["nav_sessions"] = []
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="nav days"):
        read_results(tmp_path)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "99"])
def test_reader_rejects_invalid_nav(tmp_path, spot, value):
    import pyarrow as pa
    import pyarrow.parquet as pq

    reserve_output(tmp_path)
    write_results(tmp_path, DAY, DAY, [spot], date_source="config")
    path = tmp_path / "strategy-1" / "nav.parquet"
    schema = pq.read_table(path).schema
    pq.write_table(pa.Table.from_pylist([{"day": DAY, "nav": value}], schema=schema), path)
    with pytest.raises(ValueError):
        read_results(tmp_path)


def test_writer_rejects_invalid_exact_quantity(tmp_path, spot):
    tables = dict(spot.spot_tables)
    tables["orders"] = [
        {
            "order_id": "one",
            "side": "BUY",
            "symbol": "TEST",
            "timing": "next_close",
            "as_of": "2025-01-02T15:00:00+08:00",
            "quantity": None,
            "exact_quantity": None,
            "cash_budget": 100.0,
            "funding_order_ids": [],
        }
    ]
    tables["fills"] = [
        {
            "order_id": "one",
            "side": "BUY",
            "timestamp": "2025-01-02T15:00:00+08:00",
            "symbol": "TEST",
            "price": 1.0,
            "exact_quantity": "not-a-number",
            "fee": 0.0,
        }
    ]
    reserve_output(tmp_path)
    with pytest.raises(ValueError):
        write_results(tmp_path, DAY, DAY, [replace(spot, spot_tables=tables)], date_source="config")
    with pytest.raises(ValueError):
        read_results(tmp_path)


@pytest.mark.parametrize("payload", ["not-json", "NaN"])
def test_reader_rejects_invalid_strategy_check_payload(tmp_path, spot, payload):
    import pyarrow as pa
    import pyarrow.parquet as pq

    reserve_output(tmp_path)
    write_results(tmp_path, DAY, DAY, [spot], date_source="config")
    path = tmp_path / "strategy-1" / "strategy_checks.parquet"
    table = pq.read_table(path)
    pq.write_table(
        pa.Table.from_pylist(
            [{"as_of": "2025-01-02T15:00:00+08:00", "payload": payload}], schema=table.schema
        ),
        path,
    )
    with pytest.raises(ValueError):
        read_results(tmp_path)


def test_writer_rejects_untraced_spot(tmp_path, spot):
    reserve_output(tmp_path)
    with pytest.raises(ValueError):
        write_results(tmp_path, DAY, DAY, [spot])
    with pytest.raises(ValueError):
        read_results(tmp_path)


def test_reader_requires_all_spot_files(tmp_path, spot):
    reserve_output(tmp_path)
    write_results(tmp_path, DAY, DAY, [spot], date_source="config")
    (tmp_path / "strategy-1" / "fills.parquet").unlink()
    with pytest.raises(ValueError):
        read_results(tmp_path)
