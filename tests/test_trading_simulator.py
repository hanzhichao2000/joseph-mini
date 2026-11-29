from datetime import date, datetime

import pytest
from joseph_api.enums import Exchange

from joseph_mini.trading.models import BarData, Order
from joseph_mini.trading.simulator import (
    ClosePriceFillSimulator,
    FillSimulator,
    NextBarOpenFillSimulator,
    VWAPFillSimulator,
)


def bar(**changes):
    values = {
        "timestamp": datetime(2025, 1, 2, 9, 35),
        "symbol": "CFFEX.IF2506",
        "exchange": Exchange.CFFEX,
        "open_time": datetime(2025, 1, 2, 9, 30),
        "trading_date": date(2025, 1, 2),
        "open": 100,
        "high": 110,
        "low": 90,
        "close": 105,
        "volume": 10,
    }
    return BarData(**(values | changes))


def order(side="BUY"):
    return Order(
        timestamp=datetime(2025, 1, 2, 9, 35),
        symbol="CFFEX.IF2506",
        side=side,
        offset="OPEN",
        order_id="o",
        quantity=8,
    )


@pytest.mark.parametrize(
    "simulator,price,reference",
    [
        (ClosePriceFillSimulator(), 105, 105),
        (NextBarOpenFillSimulator(), 100, 100),
        (VWAPFillSimulator(), 305 / 3, 100),
    ],
)
@pytest.mark.parametrize("as_model", [False, True])
def test_fill_prices_and_identity(simulator, price, reference, as_model):
    current = bar()
    next_bar = bar(timestamp=datetime(2025, 1, 2, 9, 40))
    if as_model:
        current, next_bar = current.to_pydantic(), next_bar.to_pydantic()
    assert isinstance(simulator, FillSimulator)
    (fill,) = simulator.simulate(order(), current, next_bar)
    assert fill.fill_price == pytest.approx(price)
    assert fill.reference_bar_open == reference
    assert fill.timestamp == (
        current.timestamp if isinstance(simulator, ClosePriceFillSimulator) else next_bar.timestamp
    )
    assert (
        fill.fill_id,
        fill.order_id,
        fill.symbol,
        fill.side,
        fill.offset,
        fill.trading_date,
        fill.fill_quantity,
    ) == ("o_FILL", "o", "CFFEX.IF2506", "BUY", "OPEN", date(2025, 1, 2), 8)


@pytest.mark.parametrize(
    "cls", [ClosePriceFillSimulator, NextBarOpenFillSimulator, VWAPFillSimulator]
)
def test_slippage_volume_and_price_limits(cls):
    sim = cls(slippage=0.1, volume_limit_ratio=0.5)
    b = bar()
    assert sim.simulate(order(), b, b)[0].fill_quantity == 5
    assert sim.simulate(order("SELL"), b, b)[0].fill_price == pytest.approx(
        cls().simulate(order(), b, b)[0].fill_price * 0.9
    )
    assert sim.simulate(order(), bar(limit_up=100), bar(limit_up=100)) == []
    assert sim.simulate(order("SELL"), bar(limit_down=100), bar(limit_down=100)) == []
    assert sim.simulate(order(), bar(volume=0), bar(volume=0)) == []


@pytest.mark.parametrize("cls", [NextBarOpenFillSimulator, VWAPFillSimulator])
def test_next_bar_required(cls):
    assert cls().simulate(order(), bar()) == []


def test_vwap_default_caps_volume_but_other_defaults_do_not():
    b = bar(volume=3)
    assert VWAPFillSimulator().simulate(order(), b, b)[0].fill_quantity == 3
    assert ClosePriceFillSimulator().simulate(order(), b)[0].fill_quantity == 8
    assert NextBarOpenFillSimulator().simulate(order(), b, b)[0].fill_quantity == 8
    assert VWAPFillSimulator(volume_limit_ratio=None).simulate(order(), b, b)[0].fill_quantity == 8
