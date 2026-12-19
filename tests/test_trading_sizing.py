from decimal import Decimal

import pytest

from joseph_mini.trading.sizing import FractionalContracts, SizingTarget, WholeLots

ETF = "SSE.510050"

LOT = 100


def lots_fee(rate):
    def fee(symbol, quantity):
        price = {"A": 10, "B": 10, "C": 20}[symbol] if symbol in "ABC" else 10
        return abs(quantity) * price * rate

    return fee


def test_whole_lots_shares_one_budget_without_rank_bias():
    targets = (SizingTarget("A", 0.5), SizingTarget("B", 0.5))
    sized = WholeLots().size(
        targets,
        budget=100_000,
        prices={"A": 10, "B": 10},
        lot_sizes={"A": LOT, "B": LOT},
        multipliers={"A": 1, "B": 1},
        fee=lots_fee(0.0005),
    )
    assert sized == (4900, 4900)
    reversed_order = WholeLots().size(
        targets[::-1],
        budget=100_000,
        prices={"A": 10, "B": 10},
        lot_sizes={"A": LOT, "B": LOT},
        multipliers={"A": 1, "B": 1},
        fee=lots_fee(0.0005),
    )
    assert reversed_order == (4900, 4900)
    assert 100_000 - 2 * 4900 * 10 * 1.0005 == pytest.approx(1951)


def test_whole_lots_charges_the_net_trade_on_both_sides_and_keeps_exits():
    sized = WholeLots().size(
        (SizingTarget("C", 0.5), SizingTarget("B", 0.5), SizingTarget("A", 0.0, 5000)),
        budget=99_950.5,
        prices={"A": 10, "B": 10, "C": 20},
        lot_sizes={"A": LOT, "B": LOT, "C": LOT},
        multipliers={"A": 1, "B": 1, "C": 1},
        fee=lots_fee(0.0005),
    )
    assert sized[2] == 0
    cash = 99_950.5 - sized[0] * 20 - sized[1] * 10
    fees = (sized[0] * 20 + abs(sized[1] - 4900) * 10 + 5000 * 10) * 0.0005
    assert cash - fees >= 0
    beyond = WholeLots().size(
        (SizingTarget("C", 0.5), SizingTarget("B", 0.5), SizingTarget("A", 0.0, 5000)),
        budget=99_950.5,
        prices={"A": 10, "B": 10, "C": 20},
        lot_sizes={"A": LOT, "B": LOT, "C": LOT},
        multipliers={"A": 1, "B": 1, "C": 1},
        fee=lambda symbol, quantity: 0.0,
    )
    assert beyond[0] == 2400 or beyond[1] == 4900


@pytest.mark.parametrize("unit,expected", [(1, 99), (10, 90), (100, 0)])
def test_whole_lots_reads_the_declared_unit_and_never_defaults_it(unit, expected):
    sized = WholeLots().size(
        (SizingTarget(ETF, 1.0),),
        budget=1000,
        prices={ETF: 10},
        lot_sizes={ETF: unit},
        multipliers={ETF: 1},
        fee=lambda symbol, quantity: abs(quantity) * 10 * 0.01,
    )
    assert sized == (float(expected),)
    with pytest.raises(ValueError, match="trading unit"):
        WholeLots().size(
            (SizingTarget(ETF, 1.0),),
            budget=1000,
            prices={ETF: 10},
            lot_sizes={},
            multipliers={ETF: 1},
            fee=lambda symbol, quantity: 0.0,
        )


@pytest.mark.parametrize("unit", [0, -1, True, 2.0])
def test_whole_lots_rejects_invalid_units(unit):
    with pytest.raises(ValueError, match="trading unit"):
        WholeLots().size(
            (SizingTarget(ETF, 1.0),),
            budget=1000,
            prices={ETF: 10},
            lot_sizes={ETF: unit},
            multipliers={ETF: 1},
            fee=lambda symbol, quantity: 0.0,
        )


def test_whole_lots_rejects_shorts_duplicates_and_missing_terms():
    with pytest.raises(ValueError, match="long targets only"):
        WholeLots().size(
            (SizingTarget(ETF, -0.5),),
            budget=1000,
            prices={ETF: 10},
            lot_sizes={ETF: 1},
            multipliers={ETF: 1},
            fee=lambda symbol, quantity: 0.0,
        )
    with pytest.raises(ValueError, match="once"):
        WholeLots().size(
            (SizingTarget(ETF, 0.5), SizingTarget(ETF, 0.5)),
            budget=1000,
            prices={ETF: 10},
            lot_sizes={ETF: 1},
            multipliers={ETF: 1},
            fee=lambda symbol, quantity: 0.0,
        )
    with pytest.raises(ValueError, match="missing price evidence"):
        WholeLots().size(
            (SizingTarget(ETF, 0.5),),
            budget=1000,
            prices={},
            lot_sizes={ETF: 1},
            multipliers={ETF: 1},
            fee=lambda symbol, quantity: 0.0,
        )
    with pytest.raises(ValueError, match="budget"):
        WholeLots().size(
            (SizingTarget(ETF, 0.5),),
            budget=float("nan"),
            prices={ETF: 10},
            lot_sizes={ETF: 1},
            multipliers={ETF: 1},
            fee=lambda symbol, quantity: 0.0,
        )


def test_whole_lots_decimal_budget_keeps_the_exact_last_unit():
    sized = WholeLots().size(
        (SizingTarget(ETF, 1.0),),
        budget=0.3,
        prices={ETF: 0.1},
        lot_sizes={ETF: 1},
        multipliers={ETF: 1},
        fee=lambda symbol, quantity: 0.0,
    )
    assert sized == (3.0,)
    sized = WholeLots().size(
        (SizingTarget(ETF, 1.0),),
        budget=113,
        prices={ETF: 1.13},
        lot_sizes={ETF: 1},
        multipliers={ETF: 1},
        fee=lambda symbol, quantity: 0.0,
    )
    assert sized == (100.0,)
    assert Decimal(str(113)) / Decimal(str(1.13)) == 100


def test_whole_lots_partial_weight_floors_lots_before_multiplying_by_the_unit():
    sized = WholeLots().size(
        (SizingTarget("A", 0.3), SizingTarget("B", 0.0)),
        budget=100_000,
        prices={"A": 10, "B": 10},
        lot_sizes={"A": LOT, "B": LOT},
        multipliers={"A": 1, "B": 1},
        fee=lambda symbol, quantity: 0.0,
    )
    assert sized == (3000, 0)


def test_whole_lots_prices_each_member_in_its_own_lot_and_multiplier():
    sized = WholeLots().size(
        (SizingTarget("ETF", 0.3), SizingTarget("BOND", 0.3), SizingTarget("INDEX", 0.4)),
        budget=100_000,
        prices={"ETF": 10, "BOND": 4, "INDEX": 3500},
        lot_sizes={"ETF": 100, "BOND": 10, "INDEX": 1},
        multipliers={"ETF": 1, "BOND": 1, "INDEX": 3},
        fee=lambda symbol, quantity: (
            abs(quantity) * {"ETF": 10, "BOND": 4, "INDEX": 10500}[symbol] * 0.0005
        ),
    )
    assert sized == (3000, 7500, 3)
    assert 3000 * 10 + 7500 * 4 + 3 * 3500 * 3 == 91_500


@pytest.mark.parametrize("price,expected,cash", [(10, 4997, 10.03), (20, 2498, 30.04)])
def test_whole_lots_matches_the_funded_whole_share_reference(price, expected, cash):
    sized = WholeLots().size(
        (SizingTarget("A", 0.5), SizingTarget("B", 0.5)),
        budget=100_000,
        prices={"A": price, "B": price},
        lot_sizes={"A": 1, "B": 1},
        multipliers={"A": 1, "B": 1},
        fee=lambda symbol, quantity: abs(quantity) * price * 0.0005,
    )
    assert sized == (float(expected), float(expected))
    assert 100_000 - sum(q * price * 1.0005 for q in sized) == pytest.approx(cash)


def test_fractional_contracts_keep_the_allocation_formula():
    sized = FractionalContracts().size(
        (SizingTarget("CFFEX.IF2503", 0.5, 0.3), SizingTarget("CFFEX.IC2503", 0.0)),
        budget=1000,
        prices={"CFFEX.IF2503": 100, "CFFEX.IC2503": 100},
        lot_sizes={"CFFEX.IF2503": 1, "CFFEX.IC2503": 1},
        multipliers={"CFFEX.IF2503": 10, "CFFEX.IC2503": 10},
        fee=lambda symbol, quantity: 0.0,
    )
    assert sized == (0.5, 0.0)
