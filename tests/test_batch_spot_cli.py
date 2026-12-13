import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from spot_batch_fixture import SYMBOL, publish_fixture

from joseph_mini.batch_results import read_results

ROOT = Path(__file__).resolve().parents[1]


def test_spot_batch_cli_publishes_next_close_fill_and_nav(tmp_path):
    revisions = publish_fixture(tmp_path)
    config = {
        "mode": "spot_daily",
        "plugins": ["spot_batch_fixture"],
        "start": "2025-01-02",
        "end": "2025-01-05",
        "portfolio": {"accounts": [{"initial_capital": 100}], "allocation": "equal_notional"},
        "strategies": [{"klass": "JournalWeightFixture"}],
        "dal": {"sources": {name: ["spot-fixture"] for name in revisions}, "revisions": revisions},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "out"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "tests"), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [
            str(Path(sys.executable).parent / "joseph"),
            "batch",
            "--path-config",
            str(path),
            "--dir-output",
            str(output),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    published = read_results(output)
    instance = published.instances["strategy-1"]
    checks = instance.tables["strategy_checks"].to_pylist()
    assert [json.loads(row["payload"])["call"] for row in checks] == list(range(1, len(checks) + 1))
    assert len(checks) > 1
    assert all(json.loads(row["payload"])["date"] == row["as_of"][:10] for row in checks)
    decisions = instance.tables["decisions"].to_pylist()
    assert len(decisions) == 1
    assert str(decisions[0]["as_of"]) == "2025-01-02 15:00:00+08:00"
    assert decisions[0]["symbol"] == SYMBOL and decisions[0]["weight"] == 1
    orders = instance.tables["orders"].to_pylist()
    assert len(orders) == 1
    assert orders[0] == {
        "order_id": "spot-1-0",
        "side": "BUY",
        "symbol": SYMBOL,
        "timing": "next_close",
        "as_of": "2025-01-02 15:00:00+08:00",
        "quantity": None,
        "exact_quantity": None,
        "cash_budget": 100.0,
        "funding_order_ids": [],
    }
    fills = instance.tables["fills"].to_pylist()
    assert len(fills) == 1
    fill = fills[0]
    assert (fill["order_id"], fill["side"]) == (orders[0]["order_id"], "BUY")
    import pyarrow as pa
    import pyarrow.parquet as pq

    fill_path = output / "strategy-1" / "fills.parquet"
    table = pq.read_table(fill_path)
    pq.write_table(table.set_column(1, "side", pa.array(["SELL"])), fill_path)
    import pytest

    with pytest.raises(ValueError):
        read_results(output)
    assert str(fill["timestamp"]) == "2025-01-03 15:00:00+08:00"
    assert fill["symbol"] == SYMBOL and fill["price"] == 3
    assert Decimal(fill["exact_quantity"]) == Decimal("33.003333333333")
    assert Decimal(str(fill["fee"])) == Decimal("0.99")
    assert [
        (str(row["day"]), Decimal(row["nav"])) for row in instance.tables["nav"].to_pylist()
    ] == [("2025-01-02", Decimal(100)), ("2025-01-03", Decimal("99.01"))]
    ledger = {str(row["day"]): row for row in instance.tables["spot_ledger"].to_pylist()}
    assert ledger["2025-01-02"]["positions"] == []
    assert Decimal(ledger["2025-01-02"]["cash"]) == 100
    assert Decimal(ledger["2025-01-02"]["nav"]) == 100
    assert Decimal(ledger["2025-01-03"]["positions"][0]["exact_quantity"]) == Decimal(
        "33.003333333333"
    )
    assert Decimal(ledger["2025-01-03"]["cash"]) == Decimal("0.000000000001")
    assert ledger["2025-01-03"]["receivables"] == []
    assert Decimal(ledger["2025-01-03"]["nav"]) == Decimal("99.01")
    assert Decimal(ledger["2025-01-04"]["receivables"][0]["amount"]) == Decimal("3.3003333333333")
    assert Decimal(ledger["2025-01-04"]["nav"]) == Decimal("102.3103333333333")
    assert ledger["2025-01-05"]["receivables"] == []
    assert Decimal(ledger["2025-01-05"]["cash"]) == Decimal("3.3003333333343")
    assert Decimal(ledger["2025-01-05"]["nav"]) == Decimal("102.3103333333333")
    assert published.run is not None
    assert published.manifest["format_version"] == "v3"
    assert published.manifest["instances"][0]["decisions_recorded"] is True
    manifest_text = json.dumps(published.manifest)
    for capability in revisions:
        assert capability in manifest_text
    assert "receipt_ref" in manifest_text


def test_multi_target_cli_buys_once_and_rejects_overcommit(tmp_path):
    revisions = publish_fixture(tmp_path, multi=True)
    config = {
        "mode": "spot_daily",
        "plugins": ["spot_batch_fixture"],
        "start": "2025-01-02",
        "end": "2025-01-05",
        "portfolio": {"accounts": [{"initial_capital": 100}], "allocation": "equal_notional"},
        "strategies": [{"klass": "MultiWeightFixture"}],
        "dal": {"sources": {name: ["spot-fixture"] for name in revisions}, "revisions": revisions},
    }
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "tests"), env.get("PYTHONPATH")]))
    path = tmp_path / "multi.json"
    path.write_text(json.dumps(config))

    def run(output):
        return subprocess.run(
            [
                str(Path(sys.executable).parent / "joseph"),
                "batch",
                "--path-config",
                str(path),
                "--dir-output",
                str(output),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    result = run(tmp_path / "multi-out")
    assert result.returncode == 0, result.stderr
    instance = read_results(tmp_path / "multi-out").instances["strategy-1"]
    orders = instance.tables["orders"].to_pylist()
    fills = instance.tables["fills"].to_pylist()
    assert len(orders) == len(fills) == 4
    assert len({o["order_id"] for o in orders}) == 4
    assert all(
        o["side"] == "BUY" and o["cash_budget"] == 25 and not o["funding_order_ids"] for o in orders
    )
    assert len({o["as_of"] for o in orders}) == 1
    ledger = {str(row["day"]): row for row in instance.tables["spot_ledger"].to_pylist()}
    assert len(ledger["2025-01-03"]["positions"]) == 4
    assert ledger["2025-01-03"]["positions"] == ledger["2025-01-04"]["positions"]
    config["strategies"][0]["klass"] = "OvercommitWeightFixture"
    path.write_text(json.dumps(config))
    result = run(tmp_path / "overcommit-out")
    assert result.returncode != 0
    assert not (tmp_path / "overcommit-out").exists()
