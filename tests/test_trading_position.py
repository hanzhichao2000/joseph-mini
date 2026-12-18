from datetime import date, datetime

import pytest

from joseph_mini.trading.models import Fill
from joseph_mini.trading.position import PositionManager


def fill(side, offset, price, quantity, trading_date=date(2025, 1, 2)):
    return Fill(
        timestamp=datetime(2025, 1, 2, 10),
        symbol="CFFEX.IF2503",
        side=side,
        offset=offset,
        fill_id="f",
        order_id="o",
        fill_price=price,
        fill_quantity=quantity,
        trading_date=trading_date,
    )


def test_weighted_long_open_partial_close_and_realized_pnl():
    manager = PositionManager()
    manager.update(fill("BUY", "OPEN", 100, 2), 10, commission=1)
    position = manager.update(fill("BUY", "OPEN", 130, 1), 10)
    assert (position.quantity, position.avg_price, position.margin) == (3, 110, 396)
    position = manager.update(fill("SELL", "CLOSE", 120, 1), 10, commission=2)
    assert (position.quantity, position.td_quantity, position.unrealized_pnl) == (2, 2, 200)
    assert manager.get_daily_realized_pnl() == 100
    assert manager.get_daily_commission() == 3


def test_hedged_short_close_and_rollover_inventory():
    manager = PositionManager()
    manager.update(fill("SELL", "OPEN", 100, 2), 10)
    manager.rollover()
    manager.update(fill("SELL", "OPEN", 130, 1), 10)
    manager.update(fill("BUY", "OPEN", 80, 1), 10)
    assert manager.get_position("CFFEX.IF2503") is None
    short = manager.update(fill("BUY", "CLOSE_YESTERDAY", 90, 1), 10)
    assert (short.quantity, short.td_quantity, short.yd_quantity) == (2, 1, 1)
    assert manager.get_daily_realized_pnl() == 200
    short = manager.update(fill("BUY", "CLOSE", 100, 1), 10)
    assert (short.td_quantity, short.yd_quantity) == (0, 1)
    manager.update(fill("BUY", "CLOSE_YESTERDAY", 100, 1), 10)
    assert manager.get_position("CFFEX.IF2503").direction == "LONG"


def test_rejected_close_and_missing_open_date_do_not_mutate():
    manager = PositionManager()
    with pytest.raises(ValueError):
        manager.update(fill("BUY", "OPEN", 100, 1, None), 10, commission=1)
    position = manager.update(fill("BUY", "OPEN", 100, 1), 10)
    with pytest.raises(ValueError):
        manager.update(fill("SELL", "CLOSE_YESTERDAY", 110, 1), 10, commission=2)
    with pytest.raises(ValueError):
        manager.update(fill("SELL", "CLOSE_TODAY", 110, 2), 10, commission=2)
    assert (position.quantity, position.td_quantity, position.yd_quantity) == (1, 1, 0)
    assert manager.get_daily_realized_pnl() == manager.get_daily_commission() == 0
    manager.update(fill("SELL", "CLOSE_TODAY", 110, 1), 10)
    assert manager.get_position("CFFEX.IF2503") is None
    assert manager.get_daily_realized_pnl() == 100
    manager.reset_daily_pnl()
    assert manager.get_daily_realized_pnl() == 0
    with pytest.raises(ValueError):
        manager.update(fill("SELL", "CLOSE", 110, 1), 10)


def test_failed_new_position_construction_leaves_no_symbol_entry():
    manager = PositionManager()
    with pytest.raises(ValueError):
        manager.update(fill("BUY", "OPEN", 100, 1), -1, commission=5)
    assert manager._positions == {}
    assert manager.get_daily_commission() == 0


def test_validate_fill_batch_checks_inventory_in_order_without_mutation():
    manager = PositionManager()
    position = manager.update(fill("BUY", "OPEN", 100, 2), 10, commission=1)
    manager.rollover()
    manager.update(fill("BUY", "OPEN", 110, 1), 10)
    before = position.model_dump()
    manager.validate_fill_batch(
        [fill("SELL", "CLOSE_TODAY", 120, 1), fill("SELL", "CLOSE_YESTERDAY", 120, 2)],
        target_leg="LONG",
    )
    with pytest.raises(ValueError, match="Insufficient"):
        manager.validate_fill_batch(
            [fill("SELL", "CLOSE", 120, 2), fill("SELL", "CLOSE_YESTERDAY", 120, 2)],
            target_leg="LONG",
        )
    assert position.model_dump() == before
    assert manager.get_daily_realized_pnl() == 0
    assert manager.get_daily_commission() == 1


def test_close_float_rounding_shortfall_clears_position():
    manager = PositionManager()
    manager.update(fill("BUY", "OPEN", 100, 1.1717834544176235), 10)
    manager.rollover()
    close = fill("SELL", "CLOSE", 110, 1.1717834544176238)

    manager.validate_fill_batch([close], target_leg="LONG")
    position = manager.update(close, 10)

    assert (position.quantity, position.td_quantity, position.yd_quantity) == (0.0, 0.0, 0.0)
    assert manager.get_position("CFFEX.IF2503") is None
    assert manager.get_all_positions() == []


def test_close_material_shortfall_rejected_without_mutation():
    manager = PositionManager()
    position = manager.update(fill("BUY", "OPEN", 100, 1.1717834544176235), 10)
    manager.rollover()
    close = fill("SELL", "CLOSE", 110, 1.1717834544176235 + 1e-6)
    message = (
        "Insufficient position to close: requested 1.1717844544176235, "
        "available today 0.0, yesterday 1.1717834544176235"
    )

    with pytest.raises(ValueError) as batch_error:
        manager.validate_fill_batch([close], target_leg="LONG")
    assert str(batch_error.value) == message
    with pytest.raises(ValueError) as update_error:
        manager.update(close, 10)
    assert str(update_error.value) == message
    assert (position.quantity, position.td_quantity, position.yd_quantity) == (
        1.1717834544176235,
        0.0,
        1.1717834544176235,
    )


def test_validate_fill_batch_target_and_open_rules():
    manager = PositionManager()
    manager.update(fill("BUY", "OPEN", 100, 1), 10)
    with pytest.raises(ValueError, match="target leg"):
        manager.validate_fill_batch([fill("SELL", "CLOSE", 100, 1)], target_leg="NET")
    with pytest.raises(ValueError, match="trading_date"):
        manager.validate_fill_batch([fill("BUY", "OPEN", 100, 1, None)], target_leg=None)
    with pytest.raises(ValueError, match="no SHORT leg"):
        manager.validate_fill_batch(
            [fill("SELL", "OPEN", 100, 1), fill("BUY", "CLOSE", 100, 1)], target_leg=None
        )


@pytest.mark.parametrize("existing", [0.5, 1e-13])
def test_fractional_open_preserves_prior_day_and_earlier_today_lots(existing):
    from math import fsum

    manager = PositionManager()
    manager.update(fill("BUY", "OPEN", 100, 1, date(2025, 1, 1)), 10)
    manager.rollover()
    earlier = fill("BUY", "OPEN", 100, existing).model_copy(update={"order_id": "earlier"})
    manager.update(earlier, 10)
    reports = [0.025, 0.025, 0.025, 0.02500000000000001]
    for quantity in reports:
        position = manager.update(fill("BUY", "OPEN", 100, quantity), 10)
    assert position.yd_quantity == 1
    assert position.td_quantity == fsum([existing, *reports])
    assert position.quantity == 1 + position.td_quantity


@pytest.mark.parametrize("offset", ["CLOSE", "CLOSE_TODAY", "CLOSE_YESTERDAY"])
@pytest.mark.parametrize("quantity,count", [(0.1, 4), (1.0, 10), (1.0, 7)])
def test_fractional_close_leaves_no_phantom_lots(offset, quantity, count):
    manager = PositionManager()
    manager.update(fill("BUY", "OPEN", 100, quantity), 10)
    if offset == "CLOSE_YESTERDAY":
        manager.rollover()
    for _ in range(count):
        manager.update(fill("SELL", offset, 100, quantity / count), 10)
    assert manager.get_all_positions() == []


def test_partial_close_keeps_real_small_lots_and_interleaved_open():
    manager = PositionManager()
    manager.update(fill("BUY", "OPEN", 100, 1), 10)
    manager.rollover()
    manager.update(fill("BUY", "OPEN", 100, 0.1), 10)
    manager.update(fill("SELL", "CLOSE", 100, 0.05), 10)
    manager.update(fill("BUY", "OPEN", 100, 1e-13), 10)
    result = manager.update(fill("SELL", "CLOSE", 100, 0.05), 10)
    # The pre-close balance is 0.050000000000100006. Subtract the decimal
    # report quantity without dropping the small intervening open.
    assert result.td_quantity == 1.00006e-13
    assert result.yd_quantity == 1


@pytest.mark.parametrize("full", [True, False])
def test_mixed_close_only_consumes_both_lots_at_the_full_quantity(full):
    from math import nextafter

    manager = PositionManager()
    manager.update(fill("BUY", "OPEN", 100, 0.5), 10)
    manager.rollover()
    manager.update(fill("BUY", "OPEN", 100, 0.2), 10)
    quantity = 0.7 if full else nextafter(0.7, 0)
    for _ in range(2):
        result = manager.update(fill("SELL", "CLOSE", 100, quantity / 2), 10)
    assert result.td_quantity == 0
    if full:
        assert result.quantity == 0 and not manager.get_all_positions()
    else:
        assert result.yd_quantity == 0.5 - (quantity - 0.2) > 0


@pytest.mark.parametrize("opening,closing", [("BUY", "SELL"), ("SELL", "BUY")])
@pytest.mark.parametrize("parts", [[0.9], [0.1] * 9])
def test_mixed_close_preserves_decimal_today_quantity_at_fee_boundary(opening, closing, parts):
    manager = PositionManager()
    manager.update(fill(opening, "OPEN", 100, 1.05), 10)
    manager.rollover()
    manager.update(fill(opening, "OPEN", 100, 0.95), 10)
    for quantity in parts:
        position = manager.update(fill(closing, "CLOSE", 100, quantity), 10)
    assert (position.td_quantity, position.yd_quantity) == (0.05, 1.05)
    position = manager.update(fill(closing, "CLOSE", 100, 0.1), 10)
    assert (position.td_quantity, position.yd_quantity) == (0, 1)
