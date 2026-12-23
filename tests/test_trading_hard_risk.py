from datetime import date, datetime

import pytest

from joseph_mini.experimental.hard_risk import SimpleMarginChecker
from joseph_mini.trading.models import Order, PhysicalAccount, Position


def order(**changes):
    values = {
        "timestamp": datetime(2025, 1, 2),
        "symbol": "CFFEX.IF2506",
        "side": "BUY",
        "offset": "OPEN",
        "order_id": "o",
        "quantity": 2,
        "price": 100,
    }
    return Order(**(values | changes))


def position(direction, margin):
    return Position(
        symbol="CFFEX.IF2506",
        direction=direction,
        quantity=1,
        td_quantity=1,
        avg_price=100,
        open_trading_date=date(2025, 1, 2),
        margin=margin,
    )


def test_gross_open_margin_boundary_and_shortfall():
    checker = SimpleMarginChecker()
    accepted = checker.check_margin(order(), PhysicalAccount(balance=120), 10, 0.06)
    rejected = checker.check_margin(order(), PhysicalAccount(balance=119), 10, 0.06)
    assert accepted.approved and accepted.required_margin == 120
    assert not rejected.approved and rejected.shortfall == 1


def test_close_approved_without_price_even_in_deficit():
    result = SimpleMarginChecker().check_margin(
        order(offset="CLOSE_TODAY", price=None), PhysicalAccount(balance=-1), 10, 0.06
    )
    assert result.approved and result.required_margin == 0


def test_market_open_without_price_rejected_by_exception():
    with pytest.raises(ValueError, match="without price"):
        SimpleMarginChecker().check_margin(
            order(price=None), PhysicalAccount(balance=1000), 10, 0.1
        )


def test_group_margin_increment_reservations_and_deficit():
    checker = SimpleMarginChecker(
        margin_basis="cffex_index_larger_side", reserved_open_short_margin=10
    )
    positions = [position("LONG", 100), position("SHORT", 40)]
    result = checker.check_margin(
        order(side="SELL", quantity=1),
        PhysicalAccount(balance=150, frozen_margin=100),
        10,
        0.06,
        positions,
    )
    assert result.approved and result.required_margin == 10
    deficit = checker.check_margin(
        order(side="SELL", quantity=1),
        PhysicalAccount(balance=99, frozen_margin=100),
        10,
        0.01,
        positions,
    )
    assert not deficit.approved and deficit.reason == "group account deficit"


def test_group_requires_matching_account_and_positions():
    checker = SimpleMarginChecker(margin_basis="cffex_index_larger_side")
    with pytest.raises(ValueError, match="explicit positions"):
        checker.check_margin(order(), PhysicalAccount(balance=100), 10, 0.1)
    with pytest.raises(ValueError, match="does not match"):
        checker.check_margin(order(), PhysicalAccount(balance=100, frozen_margin=10), 10, 0.1, [])


def test_risk_ratio_includes_unrealized_and_handles_nonpositive_equity():
    checker = SimpleMarginChecker()
    pos = position("LONG", 10)
    pos.unrealized_pnl = -50
    assert (
        checker.calculate_risk_ratio(PhysicalAccount(balance=100, frozen_margin=10), [pos]) == 0.2
    )
    assert checker.calculate_risk_ratio(PhysicalAccount(balance=0, frozen_margin=10)) == float(
        "inf"
    )
    assert checker.calculate_risk_ratio(PhysicalAccount(balance=0)) == 0
