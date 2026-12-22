import math
from decimal import Decimal

import pytest

from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.trading.sizing import FractionalContracts, SizingTarget


@pytest.mark.parametrize(
    ("budget", "weight", "price", "multiplier", "float_floor"),
    [
        pytest.param(3000.0, 0.29, 1.0, 10.0, 86, id="decimal-87-float-floor-86"),
        pytest.param(1500.0, 0.58, 1.0, 10.0, 86, id="decimal-87-float-floor-86-half-budget"),
        pytest.param(3000.0, 0.57, 1.0, 10.0, 170, id="decimal-171-float-floor-170"),
    ],
)
def test_lot_boundary_matches_fractional_contracts(budget, weight, price, multiplier, float_floor):
    contract = "SHFE.rb2205"
    sizing = EpisodeSizing(account_capital=budget)
    sizing.share(1)
    quantity = sizing.target("SHFE.rb", contract, weight, price, multiplier)
    direct = FractionalContracts().size(
        [SizingTarget(contract, weight)],
        budget=budget,
        prices={contract: price},
        lot_sizes={contract: 1},
        multipliers={contract: multiplier},
        fee=lambda symbol, quantity: 0.0,
    )[0]
    exact = (
        Decimal(str(budget))
        * Decimal(str(weight))
        / (Decimal(str(price)) * Decimal(str(multiplier)))
    )
    assert exact == exact.to_integral_value()
    assert math.floor(budget * weight / (price * multiplier)) == float_floor
    assert float_floor == int(exact) - 1
    assert quantity == direct == float(exact)


def test_realized_notional_self_consistency():
    sizing = EpisodeSizing(account_capital=100_000.0)
    sizing.share(1)
    legs = [
        ("A", 0.12, 12.0, 10.0),
        ("B", -0.17, 20.0, 5.0),
        ("C", 0.09, 15.0, 10.0),
        ("D", -0.21, 25.0, 10.0),
        ("E", 0.14, 40.0, 5.0),
    ]
    lots = []
    for product, weight, price, multiplier in legs:
        quantity = sizing.target(product, f"{product}1", weight, price, multiplier)
        lots.append(int(math.copysign(math.floor(abs(quantity)), quantity)))
    notionals = [lots[i] * price * multiplier for i, (_, _, price, multiplier) in enumerate(legs)]
    gross = sum(
        abs(lots[i]) * price * multiplier for i, (_, _, price, multiplier) in enumerate(legs)
    )
    assert gross == sum(abs(notional) for notional in notionals)
    assert any(lot > 0 for lot in lots) and any(lot < 0 for lot in lots)


def test_next_close_uses_per_target_float_floor_at_lot_boundary():
    from datetime import date
    from types import SimpleNamespace

    from joseph_mini.daily_futures import post_close_resize_callback

    day = date(2025, 1, 2)
    symbol = "SHFE.rb2503"
    policy = EpisodeSizing(3000.0)
    policy.share(1)
    replay = SimpleNamespace(
        allocation=policy,
        opportunity_sizing={(day, 0): ("SHFE.rb", 0.29, 1.0, 10.0)},
        context={(day, 0): {}},
    )
    plan = SimpleNamespace(opportunities=[(symbol, 0, set(), {})])
    assert policy.sized_at_equity(symbol, 0.29, 1.0, 10.0) == 87
    resize = post_close_resize_callback(replay, plan, day)
    assert resize(0, symbol, 0, False, False, 3000.0) == 86
