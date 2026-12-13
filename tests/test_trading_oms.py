from datetime import datetime

import pytest

from joseph_mini.trading.models import Fill, Order
from joseph_mini.trading.oms import OrderManager

NOW = datetime(2024, 1, 2, 9, 30)


def order() -> Order:
    return Order(
        timestamp=NOW, order_id="o1", symbol="CFFEX.IF2401", side="BUY", offset="OPEN", quantity=3
    )


def fill(fill_id: str, quantity: float, price: float = 100) -> Fill:
    return Fill(
        timestamp=NOW,
        fill_id=fill_id,
        order_id="o1",
        symbol="CFFEX.IF2401",
        side="BUY",
        offset="OPEN",
        fill_quantity=quantity,
        fill_price=price,
    )


def test_reports_apply_once_and_maintain_weighted_state() -> None:
    manager = OrderManager()
    manager.submit(order())
    manager.accept("o1")
    assert manager.apply_fill(fill("f1", 1)).status == "PARTIAL"
    assert manager.apply_fill(fill("f1", 1)).filled_quantity == 1
    state = manager.apply_fill(fill("f2", 2, 103))
    assert state.status == "FILLED"
    assert state.filled_quantity == 3
    assert state.average_fill_price == 102
    with pytest.raises(ValueError):
        manager.cancel("o1")


def test_conflicting_and_overfill_reports_do_not_mutate_state() -> None:
    manager = OrderManager()
    manager.submit(order())
    manager.accept("o1")
    manager.apply_fill(fill("f1", 1))
    with pytest.raises(ValueError):
        manager.apply_fill(fill("f1", 2))
    with pytest.raises(ValueError):
        manager.apply_fill(fill("f2", 3))
    assert manager.snapshot("o1").filled_quantity == 1


def test_cancel_partial_and_reject_invalid_fill() -> None:
    manager = OrderManager()
    manager.submit(order())
    with pytest.raises(ValueError):
        manager.apply_fill(fill("f1", 1))
    manager.accept("o1")
    manager.apply_fill(fill("f1", 1))
    assert manager.cancel("o1").status == "CANCELLED"
    with pytest.raises(ValueError):
        manager.apply_fill(fill("f2", 1))


def test_duplicate_order_and_mismatched_fill_are_rejected() -> None:
    manager = OrderManager()
    manager.submit(order())
    with pytest.raises(ValueError):
        manager.submit(order())
    manager.accept("o1")
    wrong = fill("f1", 1).model_copy(update={"side": "SELL"})
    with pytest.raises(ValueError):
        manager.apply_fill(wrong)
    assert manager.snapshot("o1").filled_quantity == 0


def test_pending_rejection_is_terminal() -> None:
    manager = OrderManager()
    manager.submit(order())
    assert manager.reject("o1", "risk").reason == "risk"
    with pytest.raises(ValueError):
        manager.accept("o1")


def test_concurrent_replay_is_applied_once() -> None:
    from concurrent.futures import ThreadPoolExecutor

    manager = OrderManager()
    manager.submit(order())
    manager.accept("o1")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(manager.apply_fill, [fill("f1", 1)] * 40))
    assert manager.snapshot("o1").filled_quantity == 1


def test_amount_order_requires_terminal_exact_fill_and_replays_once() -> None:
    manager = OrderManager()
    submitted = manager.submit(
        Order(
            timestamp=NOW,
            order_id="o1",
            symbol="CFFEX.IF2401",
            side="BUY",
            offset="OPEN",
            cash_budget=100,
        )
    )
    assert submitted.quantity is None
    assert submitted.cash_budget == 100
    manager.accept("o1")
    report = fill("f1", 1).model_copy(update={"exact_quantity": "1", "terminal": True})
    for terminal in (None, False):
        with pytest.raises(ValueError):
            manager.apply_fill(report.model_copy(update={"terminal": terminal}))
        assert manager.snapshot("o1").filled_quantity == 0
    assert manager.apply_fill(report).status == "FILLED"
    assert manager.apply_fill(report).exact_filled_quantity == "1"
    with pytest.raises(ValueError):
        manager.apply_fill(report.model_copy(update={"fill_id": "f2"}))


def test_exact_quantity_controls_fill_equality_and_identity() -> None:
    manager = OrderManager()
    quantity = "1186913.965087281796"
    manager.submit(
        Order(
            timestamp=NOW,
            order_id="o1",
            symbol="CFFEX.IF2401",
            side="BUY",
            offset="OPEN",
            quantity=float(quantity),
            exact_quantity=quantity,
        )
    )
    manager.accept("o1")
    report = fill("f1", float(quantity)).model_copy(
        update={"exact_quantity": "1186913.965087281795"}
    )
    assert manager.apply_fill(report).status == "PARTIAL"
    with pytest.raises(ValueError):
        manager.apply_fill(report.model_copy(update={"exact_quantity": quantity}))
    with pytest.raises(ValueError):
        manager.apply_fill(report.model_copy(update={"fill_id": "f2", "exact_quantity": quantity}))


@pytest.mark.parametrize("field,value", [("cash_budget", 100), ("funding_order_ids", ("sell",))])
def test_amount_orders_can_end_unfilled(field: str, value: object) -> None:
    manager = OrderManager()
    data: dict[str, object] = {
        "timestamp": NOW,
        "order_id": "o1",
        "symbol": "CFFEX.IF2401",
        "side": "BUY",
        "offset": "OPEN",
    }
    data[field] = value
    state = manager.submit(Order.model_validate(data))
    assert getattr(state, field) == value
    assert manager.cancel("o1").status == "CANCELLED"


def test_exact_partial_fills_complete_at_exact_sum() -> None:
    manager = OrderManager()
    manager.submit(order().model_copy(update={"quantity": 0.3, "exact_quantity": "0.3"}))
    manager.accept("o1")
    first = fill("f1", 0.1).model_copy(update={"exact_quantity": "0.1"})
    second = fill("f2", 0.2).model_copy(update={"exact_quantity": "0.2"})
    assert manager.apply_fill(first).status == "PARTIAL"
    state = manager.apply_fill(second)
    assert state.status == "FILLED"
    assert state.exact_filled_quantity == "0.3"


def test_fixed_quantity_boundary_rejects_amount_without_arithmetic() -> None:
    from joseph_mini.trading.hard_risk import SimpleMarginChecker
    from joseph_mini.trading.models import PhysicalAccount

    amount = order().model_copy(update={"quantity": None, "cash_budget": 100, "price": 100})
    with pytest.raises(ValueError, match="quantity"):
        SimpleMarginChecker().check_margin(amount, PhysicalAccount(balance=1000), 1, 0.1, [])


@pytest.mark.parametrize("exact", ["", "0", "-1", "01", "1.0", "1e0", "NaN", "2"])
@pytest.mark.parametrize("kind", ["order", "fill"])
def test_invalid_exact_values_are_rejected(exact: str, kind: str) -> None:
    data = (order() if kind == "order" else fill("f1", 1)).model_dump()
    if kind == "order":
        data["quantity"] = 1
    data["exact_quantity"] = exact
    with pytest.raises(ValueError):
        (Order if kind == "order" else Fill).model_validate(data)


@pytest.mark.parametrize("field,value", [("cash_budget", 100), ("funding_order_ids", ("sell",))])
@pytest.mark.parametrize("end", ["cancel", "reject"])
def test_amount_terminal_without_fill(field: str, value: object, end: str) -> None:
    data = order().model_dump()
    data.update(quantity=None, **{field: value})
    manager = OrderManager()
    manager.submit(Order.model_validate(data))
    state = manager.cancel("o1") if end == "cancel" else manager.reject("o1", "risk")
    assert state.status == ("CANCELLED" if end == "cancel" else "REJECTED")
    with pytest.raises(ValueError):
        manager.apply_fill(
            fill("f1", 1).model_copy(update={"exact_quantity": "1", "terminal": True})
        )
    assert manager.snapshot("o1") == state
    assert not manager.has_fill("f1")


def test_legacy_float_overfill_does_not_mutate() -> None:
    manager = OrderManager()
    manager.submit(order())
    manager.accept("o1")
    before = manager.apply_fill(fill("f1", 1))
    with pytest.raises(ValueError):
        manager.apply_fill(fill("f2", 3))
    assert manager.snapshot("o1") == before
    assert not manager.has_fill("f2")
    assert manager.apply_fill(fill("f2", 2)).status == "FILLED"
    assert manager.apply_fill(fill("f2", 2)).status == "FILLED"
