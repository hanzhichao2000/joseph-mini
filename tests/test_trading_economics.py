from datetime import date, datetime

import pytest

from joseph_mini.trading.economics import (
    CostConfig,
    ProductCommissionConfig,
    account_collateral_margin,
    calculate_commission,
    cffex_index_opening_margin,
)
from joseph_mini.trading.models import Fill, Position


def fill(offset: str) -> Fill:
    return Fill.model_validate(
        {
            "fill_id": "f",
            "order_id": "o",
            "timestamp": datetime(2025, 1, 1),
            "symbol": "CFFEX.IF2503",
            "side": "BUY",
            "offset": offset,
            "fill_price": 100,
            "fill_quantity": 2,
        }
    )


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        ("OPEN", 26),
        ("CLOSE", 42),
        ("CLOSE_YESTERDAY", 42),
        ("CLOSE_TODAY", 66),
    ],
)
def test_offset_specific_rate_and_fixed_fees(offset: str, expected: float) -> None:
    config = ProductCommissionConfig(
        rate=0.01,
        fixed_per_lot=3,
        close_rate=0.02,
        close_fixed_per_lot=1,
        close_today_rate=0.03,
        close_today_fixed_per_lot=3,
    )
    assert calculate_commission(fill(offset), 10, config) == pytest.approx(expected)


def test_manual_and_registry_close_today_fixed_fallback() -> None:
    manual = ProductCommissionConfig(fixed_per_lot=3, close_today_penalty=2)
    registry = ProductCommissionConfig(
        fixed_per_lot=3, close_today_penalty=2, registry_derived=True
    )
    assert calculate_commission(fill("CLOSE_TODAY"), 10, manual) == 12
    assert calculate_commission(fill("CLOSE_TODAY"), 10, registry) == 0


def test_manual_close_today_fixed_fallback_preserves_core_multiplication_order() -> None:
    trade = fill("CLOSE_TODAY").model_copy(update={"fill_quantity": 3.0})
    config = ProductCommissionConfig(fixed_per_lot=0.1, close_today_penalty=0.3)

    assert calculate_commission(trade, 10, config) == 0.09000000000000001


def test_cost_config_close_today_penalty_fallback() -> None:
    assert (
        CostConfig(commission_open=0.02, commission_close_today=0.06).get_close_today_penalty() == 3
    )
    assert CostConfig().get_close_today_penalty() == 1


def test_account_margin_and_incremental_opening_margin() -> None:
    positions = [
        Position(
            symbol="CFFEX.IF2503",
            direction="LONG",
            quantity=1,
            td_quantity=1,
            avg_price=100,
            open_trading_date=date(2025, 1, 1),
            margin=100,
        ),
        Position(
            symbol="CFFEX.IH2503",
            direction="SHORT",
            quantity=1,
            td_quantity=1,
            avg_price=100,
            open_trading_date=date(2025, 1, 1),
            margin=70,
        ),
    ]
    assert account_collateral_margin(positions) == 170
    assert account_collateral_margin(positions, margin_basis="cffex_index_larger_side") == 100
    assert (
        cffex_index_opening_margin(
            positions, symbol="CFFEX.IF2503", direction="SHORT", gross_open_margin=50
        )
        == 20
    )
    with pytest.raises(ValueError):
        cffex_index_opening_margin(
            positions, symbol="SHFE.rb2503", direction="SHORT", gross_open_margin=50
        )


def test_group_margin_rejects_invalid_positions() -> None:
    position = Position(
        symbol="CFFEX.IF2503",
        direction="LONG",
        quantity=0,
        avg_price=100,
        open_trading_date=date(2025, 1, 1),
        margin=1,
    )
    with pytest.raises(ValueError):
        account_collateral_margin([position], margin_basis="cffex_index_larger_side")
