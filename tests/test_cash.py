import pytest

from joseph_mini.cash import settle


def test_distribution_and_split_precede_rotation():
    day = settle(0, "A", 2, "B", {"A": 25, "B": 10}, {"A": 1}, {"A": 2}, 100, 50)
    assert (day.dividend, day.sold, day.sale) == (2, 4, 100)
    assert (day.bought, day.purchase, day.symbol, day.shares) == (9, 90, "B", 9)
    assert (day.fee, day.slippage, day.cash, day.nav) == (1.9, 0.95, 9.15, 99.15)


def test_hold_does_not_reinvest_or_charge_costs():
    day = settle(50, "A", 2, "A", {"A": 20}, {"A": 1}, {"A": 2.0}, 5)
    assert (day.shares, day.cash, day.nav) == (4, 52, 132)
    assert (day.bought, day.sold, day.fee) == (0, 0, 0)
    close = settle(day.cash, "A", day.shares, "", {"A": 20}, {"A": 0}, {"A": 1}, 5)
    assert close.symbol == "" and close.nav == close.cash == 131.96


@pytest.mark.parametrize("cash, quantity", [(10, 0), (10.01, 1), (20.02, 2)])
def test_buy_includes_costs(cash, quantity):
    day = settle(cash, "", 0, "A", {"A": 10}, {}, {}, 10)
    assert day.symbol == ("A" if quantity else "")
    assert day.shares == quantity and day.cash >= 0


@pytest.mark.parametrize("price, ratio", [(0, 1), (float("nan"), 1), (10, 1.5)])
def test_invalid_inputs(price, ratio):
    with pytest.raises(ValueError):
        settle(0, "A", 1, "", {"A": price}, {"A": 0}, {"A": ratio}, 0)


def test_missing_action_or_price_fails_closed():
    with pytest.raises(ValueError, match="A"):
        settle(0, "A", 1, "", {"A": 10}, {}, {}, 0)
    with pytest.raises(ValueError, match="B"):
        settle(0, "A", 1, "B", {"A": 10}, {"A": 0}, {"A": 1}, 0)


def test_batch_deferred_income_survives_switch_without_funding_it():
    from datetime import date

    from joseph_mini.cash_batch import CashSession, run_cash_batch

    dates = [date(2025, 1, i) for i in range(1, 5)]
    sessions = [
        CashSession(dates[1], {"A": 10}, {}, {}),
        CashSession(dates[2], {"A": 9, "B": 10}, {"A": 1}, {"A": 1}, {"A": dates[3]}),
        CashSession(dates[3], {"B": 10}, {"B": 0}, {"B": 1}),
    ]

    def run(rows):
        return run_cash_batch(
            rows,
            lambda prior, day: {dates[0]: "A", dates[1]: "B"}.get(prior),
            previous_day=dates[0],
            capital=100,
            fee_bp=0,
        )

    buy, switch, hold = run(sessions)
    assert buy.signal == dates[0] and buy.settlement.shares == 10
    assert switch.settlement.bought == 9 and switch.receivable == 10
    assert switch.settlement.cash == 0
    assert hold.signal is None and hold.receivable == 0
    assert hold.settlement.dividend == 10
    assert hold.settlement.cash == 10 and hold.settlement.nav == 100
    with pytest.raises(ValueError, match="increasing"):
        run(sessions + sessions)


def test_deferred_payment_funds_exactly_one_share():
    from datetime import date

    from joseph_mini.cash_batch import CashSession, run_cash_batch

    start, buy, sell, pay = (date(2025, 1, i) for i in range(1, 5))
    ledger = run_cash_batch(
        [
            CashSession(buy, {"A": 1}, {}, {}),
            CashSession(sell, {"A": 0.10}, {"A": 0.01}, {"A": 1}, {"A": pay}),
            CashSession(pay, {"B": 0.33}, {}, {}),
        ],
        lambda prior, day: {buy: "A", sell: "", pay: "B"}[day],
        previous_day=start,
        capital=3,
        fee_bp=0,
    )
    assert ledger[-1].settlement.bought == 1
    assert ledger[-1].settlement.cash == 0
