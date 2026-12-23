import copy
import math
import subprocess
import sys
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from joseph_mini.experimental.strategy_evaluation import (
    evaluate_batch,
    evaluate_batch_result,
    evaluate_nav,
)

D1 = date(2020, 1, 1)
D2 = date(2020, 1, 2)


def _instance(capital, terminal, *, fee=1.0, qty=1.0, symbol="AU"):
    return SimpleNamespace(
        summary={"terminal_equity": terminal, "fill_count": 1, "total_fees": fee},
        tables={
            "daily": [
                {"trading_date": D1, "equity": capital - fee, "fees": fee, "fill_count": 1},
                {"trading_date": D2, "equity": terminal, "fees": 0.0, "fill_count": 0},
            ],
            "fills": [
                {
                    "trading_date": D1,
                    "fee": fee,
                    "fill_quantity": qty,
                    "symbol": symbol,
                    "fill_id": "f1",
                }
            ],
            "ledger": [
                {
                    "entry_type": "INIT",
                    "amount": float(capital),
                    "trading_date": D1,
                    "symbol": None,
                    "source_id": None,
                    "balance_after": float(capital),
                },
                {
                    "entry_type": "COMMISSION",
                    "amount": -fee,
                    "trading_date": D1,
                    "symbol": symbol,
                    "source_id": "f1",
                    "balance_after": capital - fee,
                },
                {
                    "entry_type": "SETTLEMENT",
                    "amount": terminal - capital + fee,
                    "trading_date": D2,
                    "symbol": symbol,
                    "source_id": None,
                    "balance_after": float(terminal),
                },
            ],
        },
    )


def _batch():
    return SimpleNamespace(
        run={"configuration": {"accounts": [{"initial_capital": 400}]}},
        instances={"SleeveA": _instance(100, 110), "SleeveB": _instance(300, 298)},
    )


def _transfer(inst, amount, day):
    ledger = inst.tables["ledger"]
    ledger.append(
        {
            "entry_type": "PORTFOLIO_TRANSFER",
            "amount": float(amount),
            "trading_date": day,
            "symbol": None,
            "source_id": None,
            "balance_after": 0.0,
        }
    )
    ledger.sort(key=lambda r: r["trading_date"])
    running = 0.0
    for row in ledger:
        running += row["amount"]
        row["balance_after"] = running
    for row in inst.tables["daily"]:
        if row["trading_date"] >= day:
            row["equity"] += amount
    inst.summary["terminal_equity"] += amount


def test_nav_hand_computed_metrics_and_annual():
    days = [date(2020, 12, 31), date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6)]
    nav = [0.9, 0.99, 1.1, 1.05]
    res = evaluate_nav(nav, dates=days, years=5)
    m = res.metrics[0]
    values = np.r_[1.0, nav]
    returns = np.diff(values) / values[:-1]
    assert m["name"] == "Portfolio" and m["mode"] == "as_booked" and m["days"] == 4
    assert m["years"] == 5.0
    assert m["total"] == pytest.approx(0.05)
    assert m["cagr"] == pytest.approx(1.05**0.2 - 1)
    assert m["max_drawdown"] == pytest.approx(-0.1)
    assert m["max_drawdown_days"] == 2
    assert m["calmar"] == pytest.approx(m["cagr"] / 0.1)
    assert m["vol"] == pytest.approx(returns.std(ddof=1) * np.sqrt(252))
    assert m["sharpe"] == pytest.approx(returns.mean() * 252 / m["vol"])
    downside = np.sqrt(252 * np.mean(np.minimum(returns, 0) ** 2))
    assert m["sortino"] == pytest.approx(returns.mean() * 252 / downside)
    assert res.annual == [
        {"name": "Portfolio", "mode": "as_booked", "year": 2020, "total": pytest.approx(-0.1)},
        {
            "name": "Portfolio",
            "mode": "as_booked",
            "year": 2021,
            "total": pytest.approx(1.05 / 0.9 - 1),
        },
    ]
    assert [c["nav"] for c in res.curves] == nav
    assert res.fractional_fills is None and res.excluded_instances == ()


def test_nav_drawdown_duration_inclusive_years_and_noise_floor():
    flat = evaluate_nav(
        [1.0, 1.0, 1.0], dates=[date(2025, 1, 1) + timedelta(days=i) for i in range(3)]
    )
    assert flat.metrics[0]["years"] == pytest.approx(3 / 365.2425)
    assert math_isnan_all(flat.metrics[0], ("sharpe", "sortino", "calmar"))
    assert flat.metrics[0]["max_drawdown_days"] == 0
    loss = evaluate_nav(
        [1.0, 0.9, 0.95], dates=[date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3)]
    )
    assert loss.metrics[0]["max_drawdown_days"] == 2
    growth = evaluate_nav(
        1.01 ** np.arange(1, 11), dates=[date(2025, 1, 1) + timedelta(days=i) for i in range(10)]
    )
    assert growth.metrics[0]["vol"] == 0.0 and math.isnan(growth.metrics[0]["sharpe"])


def math_isnan_all(row, keys):
    return all(math.isnan(row[k]) for k in keys)


@pytest.mark.parametrize(
    "nav,days,years",
    [
        ([], [], None),
        ([0.0], [D1], None),
        ([-1.0], [D1], None),
        ([float("nan")], [D1], None),
        ([float("inf")], [D1], None),
        ([1.0, 1.0], [D1, D1], None),
        ([1.0, 1.0], [D2, D1], None),
        ([1.0], [D1], 0.0),
        ([1.0], [D1], -1.0),
        ([1.0], [D1], float("nan")),
        ([1.0], [D1], float("inf")),
    ],
)
def test_invalid_nav_inputs_raise(nav, days, years):
    with pytest.raises(ValueError):
        evaluate_nav(nav, dates=days, years=years)


def test_valid_batch_modes_and_fee_add_back():
    res = evaluate_batch(_batch())
    assert len(res.metrics) == 6
    assert res.fractional_fills == 0 and res.excluded_instances == ()
    port = {(m["name"], m["mode"]): m for m in res.metrics}["Portfolio", "as_booked"]
    assert port["total"] == pytest.approx(0.02)
    assert port["fees_booked"] == pytest.approx(2.0) and port["fills"] == 2
    gross_curves = [
        c["nav"] for c in res.curves if c["name"] == "Portfolio" and c["mode"] == "add_back_fees"
    ]
    assert gross_curves == pytest.approx([1.0, 1.025])
    sleeve_a = {(m["name"], m["mode"]): m for m in res.metrics}["SleeveA", "add_back_fees"]
    assert sleeve_a["capital"] == 100.0 and sleeve_a["fees_booked"] == pytest.approx(1.0)


def test_nested_accounts_and_zero_or_transferred_exclusion():
    nested = _batch()
    cfg = nested.run["configuration"]
    cfg["portfolio"] = {"accounts": cfg.pop("accounts")}
    left, right = evaluate_batch(nested), evaluate_batch(_batch())
    assert left.annual == right.annual and left.curves == right.curves
    assert len(left.metrics) == len(right.metrics)
    for a, b in zip(left.metrics, right.metrics, strict=True):
        for k in a:
            if isinstance(a[k], float) and math.isnan(a[k]):
                assert math.isnan(b[k])
            else:
                assert a[k] == b[k]

    b = _batch()
    _transfer(b.instances["SleeveA"], -10, D2)
    _transfer(b.instances["SleeveB"], 10, D2)
    res = evaluate_batch(b)
    assert res.excluded_instances == ("SleeveA", "SleeveB")
    assert {m["name"] for m in res.metrics} == {"Portfolio"}
    assert res.metrics[0]["total"] == pytest.approx(0.02)


def test_unbalanced_transfers_and_capital_mismatch_rejected():
    b = _batch()
    _transfer(b.instances["SleeveA"], -10, D1)
    _transfer(b.instances["SleeveB"], 10, D2)
    with pytest.raises(ValueError, match="transfer"):
        evaluate_batch(b)
    b2 = _batch()
    b2.run["configuration"]["accounts"][0]["initial_capital"] = 399
    with pytest.raises(ValueError, match="capital"):
        evaluate_batch(b2)


def test_fractional_fill_count_threshold():
    b = _batch()
    b.instances["SleeveA"].tables["fills"][0]["fill_quantity"] = 1.5
    b.instances["SleeveB"].tables["fills"][0]["fill_quantity"] = 1.0 + 1e-10
    assert evaluate_batch(b).fractional_fills == 1


def test_commission_tolerance_wrong_contract_and_unbooked():
    ok = _batch()
    ok.instances["SleeveA"].tables["ledger"][1]["amount"] = -1.0 + 0.5e-7
    ok.instances["SleeveA"].tables["ledger"][1]["balance_after"] = 99.0 + 0.5e-7
    ok.instances["SleeveA"].tables["ledger"][2]["amount"] += -0.5e-7
    ok.instances["SleeveA"].tables["ledger"][2]["balance_after"] = 110.0
    evaluate_batch(ok)

    bad = _batch()
    bad.instances["SleeveA"].tables["ledger"][1]["amount"] = -1.0 + 2e-7
    bad.instances["SleeveA"].tables["ledger"][1]["balance_after"] = 99.0 + 2e-7
    bad.instances["SleeveA"].tables["ledger"][2]["amount"] += -2e-7
    with pytest.raises(ValueError, match="COMMISSION"):
        evaluate_batch(bad)

    one_yuan = _batch()
    one_yuan.instances["SleeveA"].tables["fills"][0]["fee"] = 2.0
    with pytest.raises(ValueError, match="fees"):
        evaluate_batch(one_yuan)

    wrong = _batch()
    inst = wrong.instances.pop("SleeveA")
    wrong.instances["SleeveC"] = inst
    inst.tables["fills"][0]["symbol"] = "RB"
    with pytest.raises(ValueError, match="COMMISSION"):
        evaluate_batch(wrong)

    unbooked = _batch()
    ua = unbooked.instances["SleeveA"]
    ua.summary["total_fees"] = 0.0
    ua.tables["daily"][0]["fees"] = 0.0
    ua.tables["fills"][0]["fee"] = 0.0
    ua.tables["ledger"] = [ua.tables["ledger"][0], ua.tables["ledger"][2]]
    ua.tables["ledger"][1]["balance_after"] = 100.0
    ua.tables["daily"][0]["equity"] = 100.0
    ua.tables["ledger"][1]["amount"] = 10.0  # SETTLEMENT +10 on day1 then adjust day2 below
    ua.tables["ledger"] = [
        ua.tables["ledger"][0],
        dict(ua.tables["ledger"][1], amount=10.0, balance_after=110.0),
    ]
    with pytest.raises(ValueError):
        evaluate_batch(unbooked)


def test_ledger_balance_fill_pnl_and_sequence_rejections():
    b1 = _batch()
    b1.instances["SleeveA"].tables["ledger"][2]["balance_after"] += 1e-5
    with pytest.raises(ValueError, match="ledger sequence"):
        evaluate_batch(b1)

    b_ok = _batch()
    b_ok.instances["SleeveA"].tables["ledger"][2]["balance_after"] += 5e-7
    evaluate_batch(b_ok)

    b2 = _batch()
    l2 = b2.instances["SleeveA"].tables["ledger"]
    l2[2]["entry_type"] = "FILL_PNL"
    l2[2]["source_id"] = "not-a-fill"
    with pytest.raises(ValueError, match="COMMISSION"):
        evaluate_batch(b2)

    from joseph_mini.experimental.strategy_evaluation import reconcile_ledger

    b3 = _batch()
    f3 = b3.instances["SleeveA"].tables["fills"]
    f3.append(dict(f3[0], fee=1.0))
    with pytest.raises(ValueError, match="duplicate fill_id"):
        reconcile_ledger(
            b3.instances["SleeveA"].tables["ledger"],
            f3,
            [D1, D2],
            [99.0, 110.0],
        )

    b4 = _batch()
    b4.instances["SleeveA"].tables["ledger"][0]["entry_type"] = "SETTLEMENT"
    with pytest.raises(ValueError, match="ledger sequence"):
        evaluate_batch(b4)

    b5 = _batch()
    b5.instances["SleeveA"].tables["ledger"][2]["entry_type"] = "OTHER"
    with pytest.raises(ValueError, match="unsupported"):
        evaluate_batch(b5)

    b6 = _batch()
    b6.instances["SleeveA"].tables["daily"][0]["equity"] = 98.0
    with pytest.raises(ValueError, match="Daily equity"):
        evaluate_batch(b6)

    b7 = _batch()
    b7.instances["SleeveA"].tables["ledger"][0]["balance_after"] = 999.0
    with pytest.raises(ValueError, match="ledger sequence"):
        evaluate_batch(b7)


@pytest.mark.parametrize(
    "field,value", [("total_fees", 2.0), ("terminal_equity", 111.0), ("fill_count", 3)]
)
def test_summary_reconciliation_failures(field, value):
    b = _batch()
    b.instances["SleeveA"].summary[field] = value
    with pytest.raises(ValueError):
        evaluate_batch(b)


@pytest.mark.parametrize("qty", [0.0, -1.0, float("nan"), float("inf")])
def test_fill_quantity_failures(qty):
    b = _batch()
    b.instances["SleeveA"].tables["fills"][0]["fill_quantity"] = qty
    with pytest.raises(ValueError, match="quantity"):
        evaluate_batch(b)


@pytest.mark.parametrize(
    "run_cfg",
    [
        None,
        {},
        {"configuration": None},
        {"configuration": {}},
        {"configuration": {"portfolio": {}}},
        {"configuration": {"portfolio": None}},
        {"configuration": {"accounts": None}},
        {"configuration": {"accounts": {}}},
        {"configuration": {"accounts": "bad"}},
        {"configuration": {"accounts": [None]}},
        {"configuration": {"accounts": [{}]}},
        {"configuration": {"accounts": [{"initial_capital": "bad"}]}},
        {"configuration": {"accounts": [{"initial_capital": True}]}},
        {
            "configuration": {
                "accounts": [{"initial_capital": 400}],
                "portfolio": {"accounts": [{"initial_capital": 400}]},
            }
        },
        {"configuration": {"accounts": [{"initial_capital": 200}, {"initial_capital": 200}]}},
    ],
)
def test_run_configuration_rejections(run_cfg):
    b = _batch()
    b.run = run_cfg if run_cfg is None else copy.deepcopy(run_cfg)
    with pytest.raises(ValueError):
        evaluate_batch(b)


def test_evaluate_batch_result_lazy_read_results_and_pure_import(monkeypatch):
    import joseph_mini.batch_results as br

    batch = _batch()
    seen = []

    def fake_read(path):
        seen.append(path)
        return batch

    monkeypatch.setattr(br, "read_results", fake_read)
    res = evaluate_batch_result("synthetic-result")
    assert len(seen) == 1 and len(res.metrics) == 6

    code = (
        "import sys; import joseph_mini.experimental.strategy_evaluation; "
        "assert 'pandas' not in sys.modules; "
        "assert 'joseph_mini.batch_results' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


@pytest.mark.parametrize("bad_capital", [0, 0.0, -100, -5e-7, -1e-12])
def test_configured_initial_capital_must_be_positive_direct(bad_capital):
    from joseph_mini.experimental.strategy_evaluation import _read_account_config

    b = _batch()
    b.run["configuration"]["accounts"][0]["initial_capital"] = bad_capital
    with pytest.raises(ValueError, match="capital"):
        _read_account_config(b)


def test_configured_negative_capital_within_tolerance_fails_end_to_end():
    b = _batch()
    b.instances["SleeveA"] = _instance(4e-7, 4.4e-7)
    b.instances["SleeveB"] = _instance(4e-7, 3.6e-7)
    b.run["configuration"]["accounts"][0]["initial_capital"] = -1e-7
    with pytest.raises(ValueError, match="capital"):
        evaluate_batch(b)

    positive = _batch()
    assert positive.run["configuration"]["accounts"][0]["initial_capital"] == 400
    assert len(evaluate_batch(positive).metrics) == 6
