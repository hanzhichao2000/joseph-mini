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
    with pytest.raises(ValueError, match="ledger balance"):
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
    with pytest.raises(ValueError, match="ledger balance"):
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


@pytest.mark.parametrize("opening_day", [D1, D1 - timedelta(days=1)])
def test_opening_is_carried_once_into_idle_and_traded_first_day(opening_day):
    from joseph_mini.experimental.strategy_evaluation import reconcile_ledger

    opening = {
        "entry_type": "INIT",
        "trading_date": opening_day,
        "amount": 100,
        "balance_after": 100,
    }
    reconcile_ledger([opening], [], [D1, D2], [100, 100])
    fill = {"trading_date": D1, "symbol": "AU", "fill_id": "f", "fee": 1}
    commission = {
        "entry_type": "COMMISSION",
        "trading_date": D1,
        "amount": -1,
        "balance_after": 99,
        "symbol": "AU",
        "source_id": "f",
    }
    reconcile_ledger([opening, commission], [fill], [D1, D2], [99, 99])
    assert opening["trading_date"] == opening_day


@pytest.mark.parametrize("case", ["missing", "duplicate", "late", "regression", "gap", "empty"])
def test_opening_rejects_invalid_date_sequence(case):
    from joseph_mini.experimental.strategy_evaluation import reconcile_ledger

    opening = {"entry_type": "INIT", "trading_date": D1, "amount": 100, "balance_after": 100}
    entry = {"entry_type": "SETTLEMENT", "trading_date": D2, "amount": 0, "balance_after": 100}
    ledger, days, equity = [opening], [D1, D2], [100, 100]
    if case == "missing":
        ledger = [entry]
    elif case == "duplicate":
        ledger.append(dict(opening, amount=0))
    elif case == "late":
        ledger[0] = dict(opening, trading_date=D2)
    elif case == "regression":
        ledger += [entry, dict(entry, trading_date=D1)]
    elif case == "gap":
        ledger.append(dict(entry, trading_date=D2))
        days, equity = [D1, D2 + timedelta(days=1)], [100, 100]
    else:
        days, equity = [], []
    with pytest.raises(ValueError, match="date|sequence|trading dates"):
        reconcile_ledger(ledger, [], days, equity)


@pytest.mark.parametrize(
    "amount,balance", [(100, 99), (-1, -1), (float("nan"), 100), (100, float("inf"))]
)
def test_opening_rejects_invalid_amounts(amount, balance):
    from joseph_mini.experimental.strategy_evaluation import reconcile_ledger

    with pytest.raises(ValueError, match="balance|amount"):
        reconcile_ledger(
            [
                {
                    "entry_type": "INIT",
                    "trading_date": D1,
                    "amount": amount,
                    "balance_after": balance,
                }
            ],
            [],
            [D1],
            [100],
        )


def _allocation_evidence(batch, policy="EqualNotional"):
    batch.run["configuration"].update(
        {
            "accounts": [{"id": "account", "initial_capital": 400}],
            "portfolios": [{"id": "pool", "klass": policy}],
            "strategies": [
                {"id": name, "portfolio": "pool", "accounts": ["account"]}
                for name in batch.instances
            ],
        }
    )
    batch.run["strategies"] = [
        {
            "instance_id": name,
            "portfolio": "pool",
            "account": "account",
            "execution_scope": "independent_subledger",
            "budget": 200,
        }
        for name in batch.instances
    ]


def test_fixed_allocation_rejects_offsetting_openings_but_active_pool_does_not():
    batch = _batch()
    _allocation_evidence(batch)
    with pytest.raises(ValueError, match="fixed allocation"):
        evaluate_batch(batch)
    batch.run["configuration"]["portfolios"][0]["klass"] = "ActiveEqualNotional"
    assert evaluate_batch(batch).metrics
    batch.run["configuration"]["portfolios"][0]["klass"] = "EqualNotional"
    batch.run["strategies"][0]["execution_scope"] = "shared_portfolio"
    batch.run["strategies"][1]["execution_scope"] = "shared_portfolio"
    assert evaluate_batch(batch).metrics


def test_fixed_allocation_rejects_conflicting_and_duplicate_records():
    batch = _batch()
    _allocation_evidence(batch)
    batch.run["strategies"][0]["budget"] = 201
    with pytest.raises(ValueError, match="budget"):
        evaluate_batch(batch)
    batch.run["strategies"][0]["budget"] = 200
    batch.run["strategies"].append(dict(batch.run["strategies"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_batch(batch)


def test_native_uncached_batch_opening_reconciles(tmp_path, monkeypatch):
    from types import ModuleType

    import test_batch_memory as memory

    module = ModuleType("memory_fixture_plugin")
    module.DAL_PROVIDERS = {
        "memory_daily": memory.MemoryDaily,
        "memory_calendar": memory.MemoryCalendar,
    }
    monkeypatch.setitem(sys.modules, module.__name__, module)
    memory.isolated(tmp_path, monkeypatch)
    config = memory.document()
    config["strategies"][0]["params"]["threshold"] = 100.0
    result = memory.memory_run(tmp_path, config)
    ledger = result.instances["decision"].tables["ledger"].to_pylist()
    daily = result.instances["decision"].tables["daily"].to_pylist()
    assert ledger[0]["entry_type"] == "INIT"
    assert ledger[0]["amount"] == ledger[0]["balance_after"] == 100000
    assert ledger[0]["trading_date"] <= daily[0]["trading_date"]
    assert sum(row["entry_type"] == "INIT" for row in ledger) == 1
    assert evaluate_batch(result).metrics


def test_funded_opening_first_day_trade_reconciles_cash_and_equity():
    batch = SimpleNamespace(
        run={"configuration": {"accounts": [{"initial_capital": 100}]}},
        instances={
            "funded": SimpleNamespace(
                summary={"terminal_equity": 99, "fill_count": 1, "total_fees": 1},
                tables={
                    "daily": [
                        {
                            "trading_date": D1,
                            "cash": 79,
                            "positions_value": 20,
                            "receivable": 0,
                            "equity": 99,
                            "fees": 1,
                            "fill_count": 1,
                        },
                        {
                            "trading_date": D2,
                            "cash": 79,
                            "positions_value": 20,
                            "receivable": 0,
                            "equity": 99,
                            "fees": 0,
                            "fill_count": 0,
                        },
                    ],
                    "fills": [
                        {
                            "trading_date": D1,
                            "symbol": "AU",
                            "fill_id": "f",
                            "fee": 1,
                            "side": "BUY",
                            "fill_price": 20,
                            "fill_quantity": 1,
                        }
                    ],
                    "ledger": [
                        {
                            "trading_date": D1 - timedelta(days=1),
                            "entry_type": "INIT",
                            "amount": 100,
                            "balance_after": 100,
                        },
                        {
                            "trading_date": D1,
                            "entry_type": "TRADE_VALUE",
                            "amount": -20,
                            "balance_after": 80,
                            "symbol": "AU",
                            "source_id": "f",
                        },
                        {
                            "trading_date": D1,
                            "entry_type": "COMMISSION",
                            "amount": -1,
                            "balance_after": 79,
                            "symbol": "AU",
                            "source_id": "f",
                        },
                    ],
                },
            )
        },
    )
    result = evaluate_batch(batch)
    assert result.curves[0]["nav"] == pytest.approx(0.99)


def test_zero_opening_and_later_paired_transfers():
    def sleeve(initial, transfer):
        return SimpleNamespace(
            summary={"terminal_equity": initial + transfer, "fill_count": 0, "total_fees": 0},
            tables={
                "daily": [
                    {"trading_date": D1, "equity": initial, "fees": 0, "fill_count": 0},
                    {"trading_date": D2, "equity": initial + transfer, "fees": 0, "fill_count": 0},
                ],
                "fills": [],
                "ledger": [
                    {
                        "trading_date": D1 - timedelta(days=1),
                        "entry_type": "INIT",
                        "amount": initial,
                        "balance_after": initial,
                    },
                    {
                        "trading_date": D2,
                        "entry_type": "PORTFOLIO_TRANSFER",
                        "amount": transfer,
                        "balance_after": initial + transfer,
                    },
                ],
            },
        )

    batch = SimpleNamespace(
        run={"configuration": {"accounts": [{"initial_capital": 100}]}},
        instances={"left": sleeve(100, -10), "right": sleeve(0, 10)},
    )
    result = evaluate_batch(batch)
    assert result.excluded_instances == ("left", "right")
    assert all(row["nav"] == 1 for row in result.curves)
    opening = batch.instances["right"].tables["ledger"][0]
    opening["balance_after"] = -5e-7
    with pytest.raises(ValueError, match="Invalid ledger balance"):
        evaluate_batch(batch)
    opening["balance_after"] = 0.0
    batch.instances["right"].tables["ledger"][1]["amount"] = 9
    batch.instances["right"].tables["ledger"][1]["balance_after"] = 9
    batch.instances["right"].tables["daily"][1]["equity"] = 9
    batch.instances["right"].summary["terminal_equity"] = 9
    with pytest.raises(ValueError, match="transfers do not balance"):
        evaluate_batch(batch)


def test_fixed_evidence_matches_ids_instead_of_list_order():
    batch = _batch()
    batch.instances["SleeveA"] = _instance(200, 210)
    batch.instances["SleeveB"] = _instance(200, 198)
    _allocation_evidence(batch)
    batch.run["strategies"].reverse()
    assert evaluate_batch(batch).metrics
    batch.run["strategies"][0]["account"] = "wrong"
    with pytest.raises(ValueError, match="binding"):
        evaluate_batch(batch)


def test_unmapped_generated_identity_is_not_assigned_nominal_budget():
    batch = _batch()
    _allocation_evidence(batch)
    batch.run["strategies"][0]["instance_id"] = "generated"
    batch.run["strategies"][1]["instance_id"] = "also-generated"
    assert evaluate_batch(batch).metrics
    batch.run["configuration"]["accounts"][0]["initial_capital"] = 401
    with pytest.raises(ValueError, match="Initial capital"):
        evaluate_batch(batch)


@pytest.mark.parametrize("case", ["missing", "duplicate", "late", "amount", "negative_balance"])
def test_native_writer_rejects_invalid_opening(case):
    from dataclasses import replace

    from test_batch_results import END, START, instance

    from joseph_mini.batch_results import build_results
    from joseph_mini.trading.ledger import EntryType

    original = instance.__wrapped__()
    days = list(original.days)
    if case == "missing":
        days = [
            (
                day,
                replace(
                    result,
                    entries=tuple(
                        entry for entry in result.entries if entry.entry_type != EntryType.INIT
                    ),
                ),
            )
            for day, result in days
        ]
    elif case == "late":
        days[0] = (days[0][0], replace(days[0][1], entries=(), fills=()))
    else:
        day, result = days[0]
        opening = result.entries[0]
        if case == "duplicate":
            entries = (*result.entries, opening.model_copy(update={"entry_id": "duplicate"}))
        elif case == "negative_balance":
            entries = (
                opening.model_copy(update={"amount": 0.0, "balance_after": -5e-7}),
                *result.entries[1:],
            )
        else:
            entries = (
                opening.model_copy(update={"balance_after": opening.amount - 1}),
                *result.entries[1:],
            )
        days[0] = (day, replace(result, entries=entries))
    with pytest.raises(ValueError, match="opening ledger"):
        build_results(START, END, [replace(original, days=tuple(days))], date_source=None)


def test_session_funding_reachable_opening_and_transfer():
    from joseph_mini.portfolio import SessionCapital, SessionFunding

    funding = SessionFunding(100)
    count, first = funding.allocate(
        {0: SessionCapital(True, 0, False), 1: SessionCapital(False, 0, False)}
    )
    assert count == 1 and first == {0: 100, 1: 0}
    count, second = funding.allocate(
        {0: SessionCapital(True, 100, False), 1: SessionCapital(True, 0, False)}
    )
    assert count == 2 and second == {0: -50, 1: 50}


@pytest.mark.parametrize(
    "null_day,eligibility,openings,transfers",
    [
        ("2025-01-02", [True, True], [1_500_000, 1_500_000], [-1_500_000, 1_500_000]),
        ("2024-12-31", [False, True], [0, 3_000_000], [1_500_000, -1_500_000]),
    ],
)
def test_native_active_funding_transfers_reconcile_from_disk(
    tmp_path, monkeypatch, null_day, eligibility, openings, transfers
):
    import yaml
    from test_batch_universe_wiring import (
        _activate_selector_fixture,
        _selector_config,
        _selector_data_with_null_on,
    )
    from test_batch_weights import env_builder, run

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(null_day)
    full = _selector_data_with_null_on(None)
    for capability in (
        "example-bars",
        "future-bar",
        "future-bar-minute",
        "future-contract-catalog",
        "execution-terms",
    ):
        for row in full[capability]:
            if "IF" not in row["symbol"]:
                continue
            clone = copy.deepcopy(row)
            for key in ("subject", "symbol", "product"):
                if clone.get(key) is not None:
                    clone[key] = clone[key].replace("IF", "IM")
            if capability in ("future-bar", "future-contract-catalog"):
                clone["product"] = "CFFEX.IM"
            data[capability].append(clone)
    for row in data["execution-terms"]:
        for key in (
            "margin_rate_long",
            "margin_rate_short",
            "hedge_margin_rate_long",
            "hedge_margin_rate_short",
        ):
            row[key] = 1.0
    for capability in ("example-bars", "future-bar-minute"):
        for row in data[capability]:
            if row["day"] == "2025-01-03" and row["subject"] == "IF":
                row["timestamp"] = row["timestamp"].replace("T01:35:", "T01:40:")
    path = _selector_config(build, data)
    config = yaml.safe_load(path.read_text())
    config["strategies"][0]["params"]["weight"] = 0.0
    config["strategies"].append(
        {
            "id": "strategy-2",
            "portfolio": "equal",
            "accounts": ["main"],
            "klass": "WeightStub",
            "params": {
                "products": ["IM"],
                "primary_instrument": "CFFEX.IM%1",
                "weights_by_day": {"2025-01-02": 0.0},
            },
        }
    )
    path.write_text(yaml.safe_dump(config))
    import joseph_mini.batch as native_batch
    from joseph_mini.batch_results import build_results

    saved = []
    writer = native_batch.write_results
    from joseph_mini.portfolio import SessionFunding

    funding_states = []
    allocate = SessionFunding.allocate

    def observe_funding(pool, states):
        result = allocate(pool, states)
        funding_states.append((dict(states), result))
        return result

    monkeypatch.setattr(SessionFunding, "allocate", observe_funding)

    def observe(path, start, end, instances, **kwargs):
        saved.append(build_results(start, end, instances, **kwargs))
        return writer(path, start, end, instances, **kwargs)

    monkeypatch.setattr(native_batch, "write_results", observe)
    result = run(tmp_path, path)
    assert len(saved) == 1
    assert len(funding_states) == 2
    assert [state.eligible for state in funding_states[0][0].values()] == eligibility
    memory = evaluate_batch(saved[0])
    disk = evaluate_batch_result(tmp_path / "out")
    assert memory.curves == disk.curves
    assert memory.annual == disk.annual
    assert memory.excluded_instances == disk.excluded_instances == ("strategy-1", "strategy-2")
    assert memory.fractional_fills == disk.fractional_fills
    for name in result.instances:
        for table in ("ledger", "daily", "fills"):
            assert (
                saved[0].instances[name].tables[table].equals(result.instances[name].tables[table])
            )
    for left, right in zip(memory.metrics, disk.metrics, strict=True):
        assert left.keys() == right.keys()
        for key, value in left.items():
            if isinstance(value, float):
                assert value == pytest.approx(right[key], nan_ok=True)
            else:
                assert value == right[key]
    for index, name in enumerate(("strategy-1", "strategy-2")):
        ledger = result.instances[name].tables["ledger"].to_pylist()
        assert ledger[0]["entry_type"] == "INIT" and ledger[0]["amount"] == openings[index]
        assert [r["amount"] for r in ledger if r["entry_type"] == "PORTFOLIO_TRANSFER"] == [
            transfers[index]
        ]
    assert disk.metrics
    if openings[0] == 0:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = tmp_path / "out" / "strategy-1" / "ledger.parquet"
        table = pq.read_table(path)
        records = table.to_pylist()
        records[0]["balance_after"] = -5e-7
        pq.write_table(pa.Table.from_pylist(records, schema=table.schema), path)
        with pytest.raises(ValueError, match="Invalid ledger balance"):
            evaluate_batch_result(tmp_path / "out")


def test_native_uncached_weight_same_day_funding(tmp_path, monkeypatch):
    from types import ModuleType

    import test_batch_memory as memory
    from joseph_dal import CoverageCell

    class EmptyWeight:
        instrument_kind = "etf"
        target_kind = "weights"
        clock = "spot-bar"
        decision_timing = "next_close"
        planning = "calendar"
        session_admission = False
        warmup_sessions = lookback_sessions = 0
        lot_size = 1
        timezone = "America/New_York"
        primary_instrument = memory.SYMBOLS[0]

        def plan(self, sessions, warmup_sessions):
            self.sessions = sessions

        def demands(self, start, end):
            return [CoverageCell(self.clock, day, self.primary_instrument) for day in self.sessions]

        def decide(self, as_of, view):
            return [(self.primary_instrument, 0.0)]

    module = ModuleType("memory_fixture_plugin")
    module.DAL_PROVIDERS = {
        "memory_daily": memory.MemoryDaily,
        "memory_calendar": memory.MemoryCalendar,
    }
    module.STRATEGIES = {"EmptyWeight": EmptyWeight}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    memory.isolated(tmp_path, monkeypatch)
    config = memory.document()
    for field in ("decision_path", "mode", "timezone", "factors", "signal_generators"):
        config.pop(field)
    config["accounts"][0].pop("lot_size")
    config["portfolios"] = [{"id": "p", "klass": "EqualNotional"}]
    config["strategies"] = [
        {
            "id": "decision",
            "portfolio": "p",
            "accounts": ["main"],
            "klass": "EmptyWeight",
            "params": {},
        }
    ]
    config["universe"] = config["universe"][:1]
    config["dal"]["providers"]["memory_daily"]["mappings"] = memory.mappings(memory.SYMBOLS[:1])
    config["trading_gateway"]["params"]["fill_timing"] = "next_close"
    result = memory.memory_run(tmp_path, config)
    tables = result.instances["decision"].tables
    ledger, daily = tables["ledger"].to_pylist(), tables["daily"].to_pylist()
    assert [(r["entry_type"], r["amount"]) for r in ledger] == [("INIT", 100000)]
    assert ledger[0]["trading_date"] == daily[0]["trading_date"]
    assert evaluate_batch(result).metrics
