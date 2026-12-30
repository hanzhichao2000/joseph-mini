from dataclasses import FrozenInstanceError
from datetime import date, datetime
from types import SimpleNamespace

import pytest
from cost_stub import Costs

from joseph_mini.trading.batch_account import MiniBatchAccountView
from joseph_mini.trading.day_context import MiniDayContext
from joseph_mini.trading.ledger import EntryType, LedgerStore
from joseph_mini.trading.models import Position
from joseph_mini.trading.position import MarginRates

AT = datetime(2025, 1, 2, 10)
A, B = "CFFEX.IF2502", "CFFEX.IH2502"


def setup_view(basis="gross", short=False):
    legs = [
        Position(
            symbol=A,
            direction="LONG",
            quantity=1,
            td_quantity=1,
            avg_price=105,
            open_trading_date=AT.date(),
            margin=90,
        ),
        Position(
            symbol=B,
            direction="SHORT" if short else "LONG",
            quantity=1,
            yd_quantity=1,
            avg_price=105,
            open_trading_date=date(2025, 1, 1),
            margin=90,
        ),
    ]
    context = MiniDayContext(
        AT.date(),
        LedgerStore(258.5, init_timestamp=AT),
        SimpleNamespace(get_all_positions=lambda: legs),
        None,
        {A: 10, B: 10},
        {A: MarginRates(0.1, 0.2), B: MarginRates(0.1, 0.1)},
        Costs(multiplier=10),
        False,
        False,
        True,
        margin_basis=basis,
    )
    context.latest_bars.update({s: SimpleNamespace(timestamp=AT, close=100) for s in (A, B)})
    return MiniBatchAccountView(context, account_id="account"), context


@pytest.mark.parametrize(
    "basis,short,expected",
    [
        ("gross", True, 8.5),
        ("cffex_index_larger_side", True, 108.5),
        ("gross", False, -41.5),
    ],
)
def test_independent_projection_vectors(basis, short, expected):
    view, _ = setup_view(basis, short)
    projection = view.risk_projection(AT)
    loss = sum(min(leg.unrealized_pnl, 0) for leg in projection.legs)
    longs = sum(leg.current_margin for leg in projection.legs if leg.direction == "LONG")
    shorts = sum(leg.current_margin for leg in projection.legs if leg.direction == "SHORT")
    margin = longs + shorts if basis == "gross" else max(longs, shorts)
    assert projection.cash_balance + loss - margin == pytest.approx(expected)
    assert all(leg.booked_margin == 90 and leg.current_margin == 100 for leg in projection.legs)
    assert projection.economics[A].margin_rate_long == 0.1
    assert projection.economics[A].margin_rate_short == 0.2
    assert projection.report_watermark is None
    with pytest.raises(FrozenInstanceError):
        projection.cash_balance = 0
    with pytest.raises(TypeError):
        projection.economics[A] = None


def test_missing_identity_marks_and_unsupported_economics_fail():
    view, context = setup_view()
    with pytest.raises(ValueError, match="identity"):
        MiniBatchAccountView(context).risk_projection(AT)
    del context.latest_bars[A]
    with pytest.raises(ValueError, match="mark"):
        view.risk_projection(AT)
    context.latest_bars[A] = SimpleNamespace(timestamp=AT, close=100)
    context.fill_rates[A] = MarginRates(float("nan"), 0.2)
    with pytest.raises(ValueError, match="economics"):
        view.risk_projection(AT)


def test_external_owner_receives_host_projection_without_callback():
    class ExternalOwner:
        def bind_batch_account(self, view):
            self.projection = view.risk_projection(AT)

    view, _ = setup_view()
    owner = ExternalOwner()
    owner.bind_batch_account(view)
    assert owner.projection.account_id == "account"
    assert owner.projection.report_watermark is None
    assert {leg.margin_group for leg in owner.projection.legs} == {A, B}


def test_revision_tracks_ledger_and_valuation_without_terminal_contract():
    view, context = setup_view()
    context.multipliers["CFFEX.IM2502"] = 10
    first = view.risk_projection(AT)
    context.ledger.append(EntryType.CORRECTION, -1, timestamp=AT)
    second = view.risk_projection(AT)
    assert second.ledger_revision != first.ledger_revision
    assert second.valuation_revision == first.valuation_revision
    context.latest_bars[A] = SimpleNamespace(timestamp=AT, close=101)
    third = view.risk_projection(AT)
    assert third.ledger_revision == second.ledger_revision
    assert third.valuation_revision != second.valuation_revision
    assert "CFFEX.IM2502" not in third.economics


def test_requested_mark_time_and_asymmetric_short_margin_are_preserved():
    view, context = setup_view()
    context.positions.get_all_positions()[0].direction = "SHORT"
    result = view.risk_projection(AT, symbols=(A, B))
    first = next(leg for leg in result.legs if leg.symbol == A)
    assert first.current_margin == 200
    assert first.mark_time == AT
    assert result.marks[A].source_time == AT
    with pytest.raises(TypeError):
        result.marks[A] = None
    del context.latest_bars[B]
    with pytest.raises(ValueError, match="mark"):
        view.risk_projection(AT, symbols=(B,))


def test_checked_projection_uses_decimal_mark_difference_before_float_rounding():
    import threading
    from datetime import UTC, timedelta
    from fractions import Fraction

    from joseph_mini.trading.batch_account import _ProjectionProgress

    view, context = setup_view()
    at = AT.replace(tzinfo=UTC)
    context.ledger = LedgerStore(500.4, init_timestamp=at)
    context.ledger.enable_checked_precision()
    context.positions.checked_price = lambda position: Fraction(str(position.avg_price))
    context.ledger.append(EntryType.COMMISSION, -0.16, timestamp=at)
    for position in context.positions.get_all_positions():
        position.avg_price = 100
    context.latest_bars.update({s: SimpleNamespace(timestamp=at, close=99.99) for s in (A, B)})
    context.cost_inputs.cost = lambda symbol, trading_day, cutoff: SimpleNamespace(
        symbol=symbol,
        trading_date=trading_day,
        multiplier=10,
        rate=0,
        fixed_per_lot=0.08,
        known_at=at - timedelta(seconds=1),
    )
    view._progress = _ProjectionProgress(
        session_id="session",
        thread_id=threading.get_ident(),
        checked_tick=True,
        booked_fill_ids=(),
        watermark=(),
        fee_revision="revision",
        fee_window_start=at - timedelta(seconds=1),
        fee_window_end=at + timedelta(seconds=1),
    )
    projection = view.risk_projection(at)
    assert projection.cash_balance == 500.24
    assert projection.cash_balance_exact == "12506/25"
    assert [leg.unrealized_pnl for leg in projection.legs] == [-0.1, -0.1]
    assert [leg.unrealized_pnl_exact for leg in projection.legs] == ["-1/10", "-1/10"]
    assert [leg.current_margin for leg in projection.legs] == [99.99, 99.99]

    context.ledger.append(EntryType.CORRECTION, Fraction(1, 10**18), timestamp=at)
    updated = view.risk_projection(at)
    assert updated.cash_balance == projection.cash_balance
    assert updated.cash_balance_exact != projection.cash_balance_exact
    assert updated.ledger_revision != projection.ledger_revision
    assert updated.valuation_revision != projection.valuation_revision

    context.positions.checked_price = lambda position: Fraction(100)
    before_cost_change = view.risk_projection(at)
    context.positions.checked_price = lambda position: Fraction(100) - Fraction(1, 10**20)
    after_cost_change = view.risk_projection(at)
    assert after_cost_change.legs[0].unrealized_pnl == before_cost_change.legs[0].unrealized_pnl
    assert (
        after_cost_change.legs[0].unrealized_pnl_exact
        != before_cost_change.legs[0].unrealized_pnl_exact
    )
    assert after_cost_change.valuation_revision != before_cost_change.valuation_revision

    context.positions.checked_price = None
    with pytest.raises(ValueError, match="checked position precision"):
        view.risk_projection(at)


@pytest.mark.parametrize("settle_a", [100, 100.01])
@pytest.mark.parametrize(
    "case", ["short_cent", "short_float", "exact", "extra_float", "extra_cent"]
)
def test_checked_cross_day_exact_evidence_preserves_the_funding_boundary(settle_a, case):
    import math
    import threading
    from datetime import UTC, timedelta
    from fractions import Fraction

    from test_trading_accounting import make_fill

    from joseph_mini.trading.accounting import FuturesFillAccounting
    from joseph_mini.trading.batch_account import _ProjectionProgress
    from joseph_mini.trading.ledger import checked_floor_float
    from joseph_mini.trading.position import PositionManager
    from joseph_mini.trading.settlement import settle_day

    t0 = AT.replace(tzinfo=UTC)
    t1 = t0 + timedelta(days=1)
    balance = {
        "short_cent": 554.31,
        "short_float": math.nextafter(554.32, -math.inf),
        "exact": 554.32,
        "extra_float": math.nextafter(554.32, math.inf),
        "extra_cent": 554.33,
    }[case]
    ledger = LedgerStore(balance, init_timestamp=t0)
    ledger.enable_checked_precision()
    positions = PositionManager()
    positions.enable_checked_precision()
    accounting = FuturesFillAccounting(ledger=ledger, position_manager=positions)

    def book(fill_id, symbol, side, offset, price, quantity, fee, at):
        fill = make_fill(fill_id, side, offset, price, quantity, fee).model_copy(
            update={"symbol": symbol, "timestamp": at, "trading_date": at.date()}
        )
        accounting.apply(fill, multiplier=10, margin_rate=0.1)

    book("ao-1", A, "BUY", "OPEN", 100, 2, 0.08, t0)
    book("bo", B, "BUY", "OPEN", 100, 2, 0.08, t0)
    settle_day(
        positions, ledger, {A: settle_a, B: 100}, {A: 10, B: 10}, t0, margin_rates={A: 0.1, B: 0.1}
    )
    book("ao-2", A, "BUY", "OPEN", 100, 1, 0.04, t1)
    book("close-yd", A, "SELL", "CLOSE_YESTERDAY", 102, 1, 2, t1)
    book("close-td", A, "SELL", "CLOSE_TODAY", 103, 1, 2, t1)

    class Costs:
        def cost(self, symbol, trading_day, at):
            return SimpleNamespace(
                symbol=symbol,
                trading_date=trading_day,
                multiplier=10,
                rate=0,
                fixed_per_lot=0.04,
                known_at=t0,
            )

    context = MiniDayContext(
        t1.date(),
        ledger,
        positions,
        accounting,
        {A: 10, B: 10},
        {A: 0.1, B: 0.1},
        Costs(),
        False,
        False,
        True,
        margin_basis="gross",
    )
    context.latest_bars.update(
        {symbol: SimpleNamespace(timestamp=t1, close=100) for symbol in (A, B)}
    )
    view = MiniBatchAccountView(context, account_id="account")
    view._progress = _ProjectionProgress(
        session_id="session",
        thread_id=threading.get_ident(),
        checked_tick=True,
        booked_fill_ids=(),
        watermark=(),
        fee_revision="revision",
        fee_window_start=t0,
        fee_window_end=t1 + timedelta(seconds=1),
    )
    projection = view.risk_projection(t1)
    exact_cash = Fraction(projection.cash_balance_exact)
    exact_loss = sum(
        (min(Fraction(0), Fraction(leg.unrealized_pnl_exact)) for leg in projection.legs),
        Fraction(0),
    )
    available = exact_cash + exact_loss - 600 - Fraction("0.12")
    assert available == Fraction(str(balance)) - Fraction("554.32")
    assert checked_floor_float(exact_cash) == projection.cash_balance
    assert all(
        checked_floor_float(Fraction(leg.unrealized_pnl_exact)) == leg.unrealized_pnl
        for leg in projection.legs
    )
    assert (available < 0, available == 0, available > 0) == (
        case.startswith("short"),
        case == "exact",
        case.startswith("extra"),
    )
    if settle_a == 100.01 and case == "exact":
        assert projection.cash_balance_exact == "45014/75"
        assert [leg.unrealized_pnl_exact for leg in projection.legs] == ["-1/15", "0/1"]
