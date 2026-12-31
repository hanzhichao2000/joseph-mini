from datetime import date, datetime

import pytest
import test_daily_securities as daily_securities
from test_gateway_pricing import engine_bar, funded_engine


@pytest.fixture
def batch_basket(tmp_path, monkeypatch):
    return daily_securities.basket.__wrapped__(tmp_path, monkeypatch)


class Fixed:
    def size(self, targets, **kwargs):
        return tuple(5.0 if t.weight else 0.0 for t in targets)


@pytest.mark.parametrize("price", [20, 31, 39.98])
def test_probe(price):
    a, b = "SSE.510050", "SSE.512100"
    host = funded_engine(200, fill_timing="next_close", commission_bp=10, round_fees=False)

    def run(n, p, targets):
        prices = {a: 10, b: p}
        bars = {s: engine_bar(n, "15:00", s, x) for s, x in prices.items()}
        return host.replay_batch_day(
            trading_date=date(2025, 1, n),
            settlement_timestamp=datetime(2025, 1, n, 15),
            settlement_price=prices,
            margin_rates={a: 0, b: 0},
            opportunities=[(s, w, {s}, {s: bars[s]}) for s, w in targets],
            contract_bars=[bars],
            next_open=False,
            next_close=True,
            funded=True,
            sizer=Fixed(),
            lot_size=1,
        )

    run(2, 10, [(a, 1.0)])
    first = run(3, 10, [])
    assert first.cash == pytest.approx(149.95)
    run(4, 10, [(a, 0.0), (b, 1.0)])
    result = run(5, price, [])
    sale, buy = result.orders
    assert [(o.side, o.quantity) for o in (sale, buy)] == [("SELL", 5), ("BUY", 5)]
    assert sale.submitted_at == buy.submitted_at == datetime(2025, 1, 4, 15)
    assert sale.filled_at == datetime(2025, 1, 5, 15)
    assert sale.status == "FILLED" and sale.filled_quantity == 5
    assert result.entries[3].source_id == result.fills[0].fill_id
    assert [e.amount for e in result.entries[3:5]] == pytest.approx([50, -0.05])
    if price in (31, 39.98):
        assert buy.status == "CANCELLED" and buy.reason == "insufficient cash at execution"
        assert buy.filled_quantity == 0 and len(result.fills) == 1
        assert result.cash == pytest.approx(199.9)
        if price == 39.98:
            assert 5 * price == pytest.approx(199.9)  # principal fits, fee does not
    else:
        assert buy.status == "FILLED" and buy.filled_quantity == 5
        assert buy.filled_at == sale.filled_at
        assert [f.side for f in result.fills] == ["SELL", "BUY"]
        assert [f.fee for f in result.fills] == pytest.approx([0.05, 5 * price * 0.001])
        assert [e.amount for e in result.entries[5:]] == pytest.approx(
            [-5 * price, -5 * price * 0.001]
        )
        assert result.entries[5].source_id == result.fills[1].fill_id
        assert result.cash == pytest.approx(199.9 - 5 * price * 1.001)


@pytest.mark.parametrize("price", [5, 20, 100.4])
@pytest.mark.parametrize("resize", [None, False])
def test_eight_account_batch(batch_basket, monkeypatch, price, resize):
    import copy

    import yaml
    from test_daily_securities import BASKET, DAYS

    dump = yaml.safe_dump

    def eight(document, *args, **kwargs):
        if (
            isinstance(document, dict)
            and document.get("strategies")
            and document.get("accounts")
            and document.get("trading_gateway")
            and document["strategies"][0].get("klass") == "Scripted"
        ):
            accounts, strategies, portfolios = [], [], []
            for i in range(8):
                account = copy.deepcopy(document["accounts"][0])
                account["id"] = f"account-{i}"
                if resize is False:
                    account["resize_cash_buys"] = False
                strategy = copy.deepcopy(document["strategies"][0])
                strategy["id"] = f"strategy-{i}"
                strategy["accounts"] = [account["id"]]
                portfolio = copy.deepcopy(document["portfolios"][0])
                strategy["portfolio"] = portfolio["id"]
                accounts.append(account)
                strategies.append(strategy)
                portfolios.append(portfolio)
            document.update(accounts=accounts, strategies=strategies, portfolios=portfolios[:1])
        return dump(document, *args, **kwargs)

    monkeypatch.setattr(yaml, "safe_dump", eight)
    decisions = {
        day: [[BASKET[0], 0.9 if i == 0 else 0.0], [BASKET[1], 0.0 if i == 0 else 1.0]]
        for i, day in enumerate(DAYS)
    }
    rc, result, _captured = batch_basket(
        decisions, {(DAYS[2], BASKET[1]): price}, fill_timing="next_close", review_days=DAYS[:2]
    )
    assert rc == 0
    assert set(result.instances) == {f"strategy-{i}" for i in range(8)}
    assert {row["account"] for row in result.run["account_daily"]} == {
        f"account-{i}" for i in range(8)
    }
    for instance in result.instances.values():
        orders = instance.tables["orders"].to_pylist()
        fills = instance.tables["fills"].to_pylist()
        ledger = instance.tables["ledger"].to_pylist()
        _first, sale, buy = orders
        assert [(o["side"], o["quantity"]) for o in orders] == [
            ("BUY", 9000),
            ("SELL", 9000),
            ("BUY", 995),
        ]
        assert sale["submitted_at"] == buy["submitted_at"] == "2024-12-31T16:00:00"
        assert sale["filled_at"] == "2025-01-02T16:00:00" and sale["status"] == "FILLED"
        assert [x["amount"] for x in ledger[:5]] == pytest.approx([100000, -90000, -45, 90000, -45])
        assert ledger[4]["balance_after"] == pytest.approx(99910)
        assert fills[1]["order_id"] == sale["order_id"] and fills[1]["fee"] == 45
        assert all(
            row["source_id"] == fills[i]["fill_id"]
            for i in range(len(fills))
            for row in ledger[1 + 2 * i : 3 + 2 * i]
        )
        if price in (20, 100.4) and resize is False:
            assert (
                buy["status"] == "CANCELLED" and buy["reason"] == "insufficient cash at execution"
            )
            assert buy["filled_quantity"] == 0 and len(fills) == 2
            if price == 100.4:
                assert 995 * price < 99910 < 995 * price * 1.0005
            assert ledger[-1]["balance_after"] == 99910
        else:
            expected_quantity = {5: 995, 20: 497, 100.4: 99}[price]
            assert buy["filled_quantity"] == expected_quantity
            assert buy["status"] == ("FILLED" if price == 5 else "CANCELLED")
            assert buy["reason"] == (None if price == 5 else "unaffordable remainder")
            assert buy["filled_at"] == sale["filled_at"] and len(fills) == 3
            assert fills[2]["order_id"] == buy["order_id"]
            fee = round(expected_quantity * price * 0.0005, 2)
            assert fills[2]["fee"] == pytest.approx(fee)
            assert [x["amount"] for x in ledger[5:]] == pytest.approx(
                [-expected_quantity * price, -fee]
            )
            assert ledger[-1]["balance_after"] == pytest.approx(
                99910 - expected_quantity * price - fee
            )
