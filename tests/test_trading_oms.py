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


def test_accumulation_roundoff_is_distinct_from_an_actual_overfill():
    from math import nextafter

    manager = OrderManager()
    manager.submit(order().model_copy(update={"quantity": 0.1}))
    manager.accept("o1")
    for index in range(3):
        partial = manager.apply_fill(fill(str(index), 0.025))
        assert partial.status == "PARTIAL"
    # Both final reports would naively add up to the next float above 0.1.
    remaining = 0.1
    for _ in range(3):
        remaining -= 0.025
    too_much = nextafter(remaining, 1.0)
    assert partial.filled_quantity + too_much == partial.filled_quantity + remaining > 0.1
    with pytest.raises(ValueError, match="exceeds remaining"):
        manager.apply_fill(fill("over", too_much))
    assert manager.snapshot("o1") == partial and not manager.has_fill("over")
    final = manager.apply_fill(fill("last", remaining))
    assert final.status == "FILLED" and final.filled_quantity == 0.1
    assert manager.apply_fill(fill("last", remaining)) == final


def test_small_first_fill_is_neither_rounded_up_nor_allowed_to_overfill():
    from math import nextafter

    manager = OrderManager()
    quantity = 1e-15
    manager.submit(order().model_copy(update={"quantity": quantity}))
    manager.accept("o1")
    with pytest.raises(ValueError, match="exceeds remaining"):
        manager.apply_fill(fill("over", nextafter(quantity, 1.0)))
    first = nextafter(quantity, 0.0)
    assert manager.apply_fill(fill("first", first)).status == "PARTIAL"
    assert manager.apply_fill(fill("last", quantity - first)).status == "FILLED"


def test_repeated_partials_distinguish_completion_from_excess_on_forks():
    from copy import deepcopy

    manager = OrderManager()
    manager.submit(order().model_copy(update={"quantity": 1.0}))
    manager.accept("o1")
    for index in range(9):
        assert manager.apply_fill(fill(str(index), 0.1)).status == "PARTIAL"
    for branch in (manager._fork(), deepcopy(manager), manager):
        with pytest.raises(ValueError, match="exceeds remaining"):
            branch.apply_fill(fill("over", 0.1000000000000001))
        assert not branch.has_fill("over")
        complete = branch.apply_fill(fill("last", 0.1))
        assert complete.status == "FILLED" and complete.filled_quantity == 1.0


def test_naive_sum_can_hide_one_step_shortfall():
    manager = OrderManager()
    manager.submit(order().model_copy(update={"quantity": 0.1}))
    manager.accept("o1")
    for index in range(3):
        manager.apply_fill(fill(str(index), 0.025))
    partial = manager.apply_fill(fill("last", 0.024999999999999988))
    assert partial.status == "PARTIAL" and partial.filled_quantity == 0.09999999999999999
