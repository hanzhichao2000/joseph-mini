import json

import pytest
from spot_batch_fixture import SYMBOL, publish_fixture

from joseph_mini.batch_results import read_results
from joseph_mini.spot_batch import run_spot_batch


@pytest.mark.parametrize(
    "strategy,fill_count,liquidated",
    [("RepeatedWeightFixture", 1, False), ("CashWeightFixture", 2, True)],
)
def test_repeated_or_cash_target(tmp_path, strategy, fill_count, liquidated):
    revisions = publish_fixture(tmp_path, repeated=True)
    config = {
        "mode": "spot_daily",
        "plugins": ["spot_batch_fixture"],
        "start": "2025-01-02",
        "end": "2025-01-05",
        "portfolio": {"accounts": [{"initial_capital": 100}], "allocation": "equal_notional"},
        "strategies": [{"klass": strategy}],
        "dal": {"sources": {name: ["spot-fixture"] for name in revisions}, "revisions": revisions},
    }
    output = tmp_path / "out"
    run_spot_batch(
        json.loads(json.dumps(config)), base_dir=tmp_path, output=output, start=None, end=None
    )
    instance = read_results(output).instances["strategy-1"]
    assert [row["symbol"] for row in instance.tables["decisions"].to_pylist()] == [SYMBOL, SYMBOL]
    fills = instance.tables["fills"].to_pylist()
    orders = instance.tables["orders"].to_pylist()
    assert len(fills) == len(orders) == fill_count
    assert [(f["order_id"], f["side"]) for f in fills] == [
        (o["order_id"], o["side"]) for o in orders
    ]
    if liquidated:
        assert [o["side"] for o in orders] == ["BUY", "SELL"]
        assert orders[1]["exact_quantity"] == fills[0]["exact_quantity"]
        assert orders[1]["funding_order_ids"] == []
    ledger = {str(row["day"]): row for row in instance.tables["spot_ledger"].to_pylist()}
    if liquidated:
        assert not ledger["2025-01-04"]["positions"]
    else:
        assert ledger["2025-01-03"]["positions"] == ledger["2025-01-04"]["positions"]
