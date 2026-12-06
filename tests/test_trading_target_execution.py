from datetime import date, datetime

import pytest

from joseph_mini.trading.models import Fill
from joseph_mini.trading.position import PositionManager
from joseph_mini.trading.target_execution import plan_target_execution, plan_target_legs

OLD = "CFFEX.IF2503"
NEW = "CFFEX.IF2506"


def apply(manager, symbol, side, offset, quantity):
    manager.update(
        Fill(
            timestamp=datetime(2025, 1, 2, 10),
            symbol=symbol,
            side=side,
            offset=offset,
            fill_id="f",
            order_id="o",
            fill_price=100,
            fill_quantity=quantity,
            trading_date=date(2025, 1, 2),
        ),
        multiplier=1,
    )


def actions(plan):
    return [(leg.symbol, leg.side, leg.offset, leg.quantity) for leg in plan]


def test_reversal_retries_remaining_actual_close_before_open():
    positions = PositionManager()
    apply(positions, OLD, "BUY", "OPEN", 3)
    assert actions(
        plan_target_execution(
            symbol=OLD,
            target_quantity=-2,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(OLD, "SELL", "CLOSE", 3)]
    apply(positions, OLD, "SELL", "CLOSE", 1)
    assert actions(
        plan_target_execution(
            symbol=OLD,
            target_quantity=-2,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(OLD, "SELL", "CLOSE", 2)]
    apply(positions, OLD, "SELL", "CLOSE", 2)
    assert actions(
        plan_target_execution(
            symbol=OLD,
            target_quantity=-2,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(OLD, "SELL", "OPEN", 2)]


def test_roll_requires_all_old_and_opposing_legs_to_close():
    positions = PositionManager()
    apply(positions, OLD, "BUY", "OPEN", 2)
    apply(positions, NEW, "SELL", "OPEN", 1)
    plan = plan_target_execution(
        symbol=NEW,
        target_quantity=3,
        managed_symbols={OLD, NEW},
        positions=positions.get_all_positions(),
    )
    assert set(actions(plan)) == {(OLD, "SELL", "CLOSE", 2), (NEW, "BUY", "CLOSE", 1)}
    apply(positions, OLD, "SELL", "CLOSE", 2)
    assert actions(
        plan_target_execution(
            symbol=NEW,
            target_quantity=3,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(NEW, "BUY", "CLOSE", 1)]
    apply(positions, NEW, "BUY", "CLOSE", 1)
    assert actions(
        plan_target_execution(
            symbol=NEW,
            target_quantity=3,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(NEW, "BUY", "OPEN", 3)]


def test_target_and_actual_inventory_drive_increase_reduce_and_flat():
    positions = PositionManager()
    assert actions(
        plan_target_execution(
            symbol=OLD,
            target_quantity=2,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(OLD, "BUY", "OPEN", 2)]
    apply(positions, OLD, "BUY", "OPEN", 1)
    assert actions(
        plan_target_execution(
            symbol=OLD,
            target_quantity=2,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(OLD, "BUY", "OPEN", 1)]
    assert actions(
        plan_target_execution(
            symbol=OLD,
            target_quantity=0,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(OLD, "SELL", "CLOSE", 1)]
    assert (
        actions(
            plan_target_execution(
                symbol=OLD,
                target_quantity=1,
                managed_symbols={OLD, NEW},
                positions=positions.get_all_positions(),
            )
        )
        == []
    )


@pytest.mark.parametrize("quantity", [float("nan"), float("inf"), -float("inf")])
def test_invalid_target_is_rejected(quantity):
    with pytest.raises(ValueError):
        plan_target_execution(
            symbol=OLD, target_quantity=quantity, positions=[], managed_symbols={OLD}
        )


def test_missing_symbol_is_rejected():
    with pytest.raises(ValueError):
        plan_target_execution(symbol="", target_quantity=0, positions=[], managed_symbols={OLD})


def test_same_direction_reduction_closes_only_excess():
    positions = PositionManager()
    apply(positions, OLD, "SELL", "OPEN", 4)
    assert actions(
        plan_target_execution(
            symbol=OLD,
            target_quantity=-1.5,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(OLD, "BUY", "CLOSE", 2.5)]


def test_retained_target_inventory_does_not_open_while_old_position_exists():
    positions = PositionManager()
    apply(positions, OLD, "BUY", "OPEN", 1)
    apply(positions, NEW, "BUY", "OPEN", 1)
    assert actions(
        plan_target_execution(
            symbol=NEW,
            target_quantity=3,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [(OLD, "SELL", "CLOSE", 1)]


def test_managed_scope_excludes_unrelated_positions_without_blocking_open():
    positions = PositionManager()
    apply(positions, "CFFEX.IH2506", "BUY", "OPEN", 4)
    assert actions(
        plan_target_execution(
            symbol=NEW,
            target_quantity=2,
            positions=positions.get_all_positions(),
            managed_symbols={OLD, NEW},
        )
    ) == [(NEW, "BUY", "OPEN", 2)]


def test_scope_is_required_and_must_include_target():
    with pytest.raises(TypeError):
        plan_target_execution(symbol=NEW, target_quantity=1, positions=[])
    with pytest.raises(ValueError):
        plan_target_execution(symbol=NEW, target_quantity=1, positions=[], managed_symbols={OLD})


@pytest.mark.parametrize("quantity, expected", [(0.5e-9, False), (1e-9, True), (2e-9, True)])
@pytest.mark.parametrize("case", ["open", "excess", "close"])
def test_quantity_threshold(quantity, expected, case):
    positions = PositionManager()
    if case == "excess":
        apply(positions, OLD, "BUY", "OPEN", quantity)
        target = 0
    elif case == "close":
        apply(positions, OLD, "BUY", "OPEN", quantity)
        target = -2
    else:
        target = quantity
    plan = plan_target_execution(
        symbol=OLD,
        target_quantity=target,
        positions=positions.get_all_positions(),
        managed_symbols={OLD},
    )
    if case == "close" and not expected:
        assert actions(plan) == [(OLD, "SELL", "OPEN", 2)]
    elif expected:
        assert len(plan) == 1
        assert plan[0].quantity == quantity
        assert plan[0].offset == ("OPEN" if case == "open" else "CLOSE")
    else:
        assert not plan


def test_small_same_direction_delta_does_not_generate_order():
    positions = PositionManager()
    apply(positions, OLD, "BUY", "OPEN", 0.3)
    assert not plan_target_execution(
        symbol=OLD,
        target_quantity=0.1 + 0.2,
        positions=positions.get_all_positions(),
        managed_symbols={OLD},
    )


@pytest.mark.parametrize("delta, expected", [(0.5e-9, False), (1e-9, True), (2e-9, True)])
@pytest.mark.parametrize("direction", ["increase", "reduce"])
def test_same_direction_delta_threshold(delta, expected, direction):
    positions = PositionManager()
    if direction == "increase":
        target = 2 * delta
        current = delta
    else:
        target = delta
        current = 2 * delta
    apply(positions, OLD, "BUY", "OPEN", current)
    plan = plan_target_execution(
        symbol=OLD,
        target_quantity=target,
        positions=positions.get_all_positions(),
        managed_symbols={OLD},
    )
    if expected:
        assert actions(plan) == [
            (
                OLD,
                "BUY" if direction == "increase" else "SELL",
                "OPEN" if direction == "increase" else "CLOSE",
                delta,
            )
        ]
    else:
        assert not plan


def test_all_legs_close_everything_before_the_open():
    positions = PositionManager()
    apply(positions, OLD, "BUY", "OPEN", 2)
    apply(positions, NEW, "SELL", "OPEN", 1)
    assert actions(
        plan_target_legs(
            symbol=NEW,
            target_quantity=3,
            managed_symbols={OLD, NEW},
            positions=positions.get_all_positions(),
        )
    ) == [
        (OLD, "SELL", "CLOSE", 2),
        (NEW, "BUY", "CLOSE", 1),
        (NEW, "BUY", "OPEN", 3),
    ]


def test_all_legs_reverse_in_two_steps_and_reduce_in_one():
    positions = PositionManager()
    apply(positions, OLD, "BUY", "OPEN", 3)
    held = positions.get_all_positions()
    assert actions(
        plan_target_legs(symbol=OLD, target_quantity=-2, managed_symbols={OLD}, positions=held)
    ) == [(OLD, "SELL", "CLOSE", 3), (OLD, "SELL", "OPEN", 2)]
    assert actions(
        plan_target_legs(symbol=OLD, target_quantity=1, managed_symbols={OLD}, positions=held)
    ) == [(OLD, "SELL", "CLOSE", 2)]
    assert not plan_target_legs(
        symbol=OLD, target_quantity=3, managed_symbols={OLD}, positions=held
    )
    assert actions(
        plan_target_legs(symbol=NEW, target_quantity=5, managed_symbols={OLD, NEW}, positions=held)
    ) == [(OLD, "SELL", "CLOSE", 3), (NEW, "BUY", "OPEN", 5)]
    # Planning leaves the caller's positions as they are.
    assert actions(
        plan_target_execution(
            symbol=NEW, target_quantity=5, managed_symbols={OLD, NEW}, positions=held
        )
    ) == [(OLD, "SELL", "CLOSE", 3)]
