import json
from datetime import date, datetime
from decimal import Decimal

import pytest

from joseph_mini.trading.models import Fill
from joseph_mini.trading.spot_ledger import Distribution, SpotLedger


def fill(fill_id, day, side, units, price, fee):
    return Fill(
        timestamp=datetime.combine(day, datetime.min.time()),
        trading_date=day,
        fill_id=fill_id,
        order_id=fill_id,
        symbol="SSE.SPOT",
        side=side,
        offset="OPEN" if side == "BUY" else "CLOSE",
        fill_quantity=float(units),
        exact_quantity=units,
        fill_price=price,
        fee=fee,
    )


def test_exact_purchase_sale_and_atomic_rejections():
    a = date(2024, 1, 2)
    ledger = SpotLedger(Decimal(100))
    buy = fill("a", a, "BUY", "3.000000000000000001", 10, 1)
    ledger.apply_fill(buy)
    rows = ledger.publish(a, {"SSE.SPOT": Decimal(10)})
    assert Decimal(rows["cash"]["amount"]) == Decimal("68.99999999999999999")
    assert rows["positions"][0]["exact_quantity"] == "3.000000000000000001"
    ledger.apply_fill(buy)
    with pytest.raises(ValueError):
        ledger.apply_fill(buy.model_copy(update={"fee": 2}))
    with pytest.raises(ValueError):
        ledger.apply_fill(fill("b", date(2024, 1, 3), "SELL", "4", 10, 0))
    with pytest.raises(ValueError):
        ledger.apply_fill(fill("c", date(2024, 1, 3), "BUY", "100", 10, 0))
    ledger.apply_fill(fill("d", date(2024, 1, 3), "SELL", "3.000000000000000001", 10, 1))
    result = ledger.publish(date(2024, 1, 3), {})
    assert Decimal(result["cash"]["amount"]) == Decimal(98)
    assert result["positions"] == []
    json.dumps(result)


def test_distribution_record_ex_payment_and_publication():
    a, b, c, d = (date(2024, 2, n) for n in (1, 2, 3, 4))
    ledger = SpotLedger(Decimal(100))
    event = Distribution("dist", "SSE.SPOT", a, b, c, d, Decimal("0.5"))
    with pytest.raises(ValueError):
        ledger.add_distribution(event, date(2024, 1, 31))
    ledger.add_distribution(event, a)
    ledger.apply_fill(fill("buy", b, "BUY", "4", 10, 0))
    before = ledger.publish(b, {"SSE.SPOT": Decimal(10)})
    ledger.apply_fill(fill("sell", c, "SELL", "4", 10, 0))
    ex = ledger.publish(c, {})
    assert Decimal(ex["cash"]["amount"]) == Decimal(100)
    assert ex["receivables"][0]["amount"] == "2.0"
    assert ex["nav"]["amount"] == "102.0"
    paid = ledger.publish(d, {})
    assert Decimal(paid["cash"]["amount"]) == Decimal(102)
    assert paid["receivables"] == []
    assert ledger.publish(d, {}) == paid
    assert Decimal(before["cash"]["amount"]) == Decimal(60)
    with pytest.raises(ValueError):
        ledger.add_distribution(Distribution("late", "SSE.SPOT", a, b, c, d, Decimal(1)), d)
    assert ledger.publish(d, {}) == paid


def test_invalid_and_missing_exact_fill_do_not_mutate():
    ledger = SpotLedger(Decimal(10))
    day = date(2024, 1, 1)
    with pytest.raises(ValueError):
        ledger.apply_fill(
            fill("a", day, "BUY", "1", 1, 0).model_copy(update={"exact_quantity": None})
        )
    assert ledger.publish(day, {})["cash"]["amount"] == "10"
    with pytest.raises(ValueError):
        ledger.add_distribution(
            Distribution("bad", "SSE.SPOT", day, day, day, day, Decimal(-1)), day
        )


def test_chronology_and_unpublished_milestones_fail_atomically():
    a, b, c, d = (date(2024, 3, n) for n in (1, 2, 3, 4))
    ledger = SpotLedger(Decimal(100))
    ledger.add_distribution(Distribution("e", "SSE.SPOT", a, b, c, d, Decimal(1)), a)
    with pytest.raises(ValueError):
        ledger.apply_fill(fill("late", c, "BUY", "1", 10, 0))
    ledger.apply_fill(fill("buy", b, "BUY", "1", 10, 0))
    with pytest.raises(ValueError):
        ledger.apply_fill(fill("past", a, "BUY", "1", 10, 0))
    row = ledger.publish(b, {"SSE.SPOT": Decimal(10)})
    assert Decimal(row["cash"]["amount"]) == 90
    row["positions"].clear()
    assert ledger.publish(b, {})["positions"]
