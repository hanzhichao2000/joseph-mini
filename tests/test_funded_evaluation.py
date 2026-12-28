import json
from datetime import date
from types import SimpleNamespace

import pytest
from test_daily_securities import BASKET, DAYS, basket  # noqa: F401

from joseph_mini.experimental.strategy_evaluation import evaluate_batch, evaluate_batch_result


def test_funded_ledger_and_dividend(basket, tmp_path):  # noqa: F811
    decisions = dict.fromkeys(DAYS)
    decisions[DAYS[0]] = [[BASKET[0], 0.1], [BASKET[1], 0.0]]
    events = {(DAYS[2], BASKET[0]): {"dividend": 0.1, "payment": DAYS[3]}}
    rc, batch, _ = basket(decisions, {}, capital=1000, bp=100, events=events)
    assert rc == 0
    instance = batch.instances["strategy-1"]
    tables = {k: instance.tables[k].to_pylist() for k in ("daily", "ledger", "fills")}
    assert [
        (r["cash"], r["positions_value"], r["receivable"], r["equity"]) for r in tables["daily"]
    ] == [(1000, 0, 0, 1000), (899, 100, 0, 999), (899, 100, 1, 1000), (900, 100, 0, 1000)]
    for report in (evaluate_batch(batch), evaluate_batch_result(tmp_path / "out-0")):
        curve = [
            r["nav"] for r in report.curves if r["name"] == "Portfolio" and r["mode"] == "as_booked"
        ]
        assert curve == pytest.approx([1, 0.999, 1, 1])
        assert all(m["fees_booked"] == 1 for m in report.metrics)
    last = tables["daily"][-1]
    duplicate = dict(last, cash=901, equity=1001)
    for count in (1, 2):
        duplicate["corporate_actions"] = json.dumps(json.loads(last["corporate_actions"]) * count)
        repeated = SimpleNamespace(
            tables={
                **tables,
                "daily": [*tables["daily"][:-1], duplicate],
                "ledger": [*tables["ledger"], dict(tables["ledger"][-1], balance_after=901)],
            },
            summary={**instance.summary, "terminal_equity": 1001},
        )
        with pytest.raises(ValueError, match="dividend"):
            evaluate_batch(SimpleNamespace(run=batch.run, instances={"strategy-1": repeated}))
    shifted = [dict(r) for r in tables["daily"]]
    shifted[2].update(positions_value=99, receivable=2)
    altered = SimpleNamespace(tables={**tables, "daily": shifted}, summary=instance.summary)
    with pytest.raises(ValueError, match="receivable"):
        evaluate_batch(SimpleNamespace(run=batch.run, instances={"strategy-1": altered}))
    for name, index, field in (
        ("daily", 1, "cash"),
        ("daily", 2, "receivable"),
        ("daily", 1, "positions_value"),
        ("ledger", 1, "balance_after"),
        ("fills", 0, "fee"),
        ("fills", 0, "fill_price"),
    ):
        bad = [dict(r) for r in tables[name]]
        bad[index][field] += 1
        altered = SimpleNamespace(tables={**tables, name: bad}, summary=instance.summary)
        with pytest.raises(ValueError):
            evaluate_batch(SimpleNamespace(run=batch.run, instances={"strategy-1": altered}))


def test_dividend_requires_holdings_and_matching_accrual():
    day = date(2025, 1, 2)
    paid = '[{"action":"dividend_paid","symbol":"A","amount":1,"payment_date":"2025-01-02"}]'
    daily = {
        "trading_date": day,
        "equity": 1001,
        "cash": 1001,
        "receivable": 0,
        "positions_value": 0,
        "corporate_actions": paid,
        "fees": 0,
        "fill_count": 0,
    }
    ledger = [
        {"trading_date": day, "entry_type": "INIT", "amount": 1000, "balance_after": 1000},
        {
            "trading_date": day,
            "entry_type": "DIVIDEND",
            "symbol": "A",
            "amount": 1,
            "balance_after": 1001,
        },
    ]
    instance = SimpleNamespace(
        tables={"daily": [daily], "ledger": ledger, "fills": []},
        summary={"terminal_equity": 1001, "total_fees": 0, "fill_count": 0},
    )
    batch = SimpleNamespace(
        run={"configuration": {"accounts": [{"initial_capital": 1000}]}}, instances={"s": instance}
    )
    with pytest.raises(ValueError, match="dividend"):
        evaluate_batch(batch)
    daily["corporate_actions"] = json.dumps(
        [
            {
                "action": "dividend_accrued",
                "symbol": "A",
                "amount": 1,
                "payment_date": "2025-01-02",
                "units": 1,
                "cash_per_unit": 1,
            },
            *json.loads(paid),
        ]
    )
    with pytest.raises(ValueError, match="dividend"):
        evaluate_batch(batch)


def test_conversion_quantity_limits_dividend_ownership(basket):  # noqa: F811
    decisions = dict.fromkeys(DAYS)
    decisions[DAYS[0]] = [[BASKET[0], 0.1], [BASKET[1], 0.0]]
    events = {
        (DAYS[2], BASKET[0]): {"split": 2, "round_up": False},
        (DAYS[3], BASKET[0]): {"dividend": 1, "payment": DAYS[3]},
    }
    rc, batch, _ = basket(decisions, {}, capital=1000, bp=0, events=events)
    assert rc == 0
    evaluate_batch(batch)
    instance = batch.instances["strategy-1"]
    tables = {k: instance.tables[k].to_pylist() for k in ("daily", "ledger", "fills")}
    row = tables["daily"][2]
    actions = json.loads(row["corporate_actions"])
    assert actions[0]["new_units"] == 20
    actions[0]["new_units"] = 100
    row["corporate_actions"] = json.dumps(actions)
    altered = SimpleNamespace(tables=tables, summary=instance.summary)
    with pytest.raises(ValueError, match="Conversion"):
        evaluate_batch(SimpleNamespace(run=batch.run, instances={"strategy-1": altered}))
