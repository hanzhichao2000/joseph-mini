from datetime import date, datetime

import pytest
from test_gateway_pricing import engine_bar, funded_engine

A, B = "SSE.510050", "SSE.512100"


class FourLots:
    def size(self, targets, **kwargs):
        return tuple(4.0 for _ in targets)


def day(host, n, price, targets, symbols, *, decision_only_marks=()):
    bars = {s: engine_bar(n, "15:00", s, price) for s in symbols}
    marks = {s: engine_bar(n, "15:00", s, price) for s in decision_only_marks}
    return host.replay_batch_day(
        trading_date=date(2025, 1, n),
        settlement_timestamp=datetime(2025, 1, n, 15),
        settlement_price={A: price, B: price},
        margin_rates={A: 0, B: 0},
        opportunities=[(s, 0.4, {s}, {**marks, s: bars[s]}) for s in targets],
        contract_bars=[bars],
        next_open=False,
        next_close=True,
        funded=True,
        decision_bars_to_feed=not decision_only_marks,
        sizer=FourLots(),
        lot_size=1,
    )


def test_later_order_without_same_time_opportunity_remains_reserved():
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    first = day(host, 3, 15, [], [A])
    assert [(o.symbol, o.status) for o in first.orders] == [(A, "CANCELLED")]
    assert first.cash == 90
    assert host.order_owner.reserved_cash() == 40
    assert host.unfinished_contracts == {B}
    second = day(host, 4, 10, [], [B])
    assert [(o.symbol, o.status, o.filled_quantity) for o in second.orders] == [(B, "FILLED", 4)]
    assert second.cash == 50
    assert host.order_owner.reserved_cash() == 0


def test_other_batch_reservation_and_original_budget_are_preserved():
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A], [A])
    day(host, 3, 10, [B], [B], decision_only_marks=[A])
    owner = host.order_owner
    assert owner.reserved_cash() == 80
    assert sorted(owner._cash_batches.values()) == [50, 90]
    result = day(host, 4, 15, [], [B])
    assert [(o.symbol, o.status, o.filled_quantity) for o in result.orders] == [(B, "CANCELLED", 0)]
    assert result.cash == 90
    assert owner.reserved_cash() == 40
    assert host.unfinished_contracts == {A}
    assert day(host, 5, 10, [], [A]).cash == 50


def test_decision_mark_is_not_a_gateway_opportunity():
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    c = "SSE.510300"
    bars = {s: engine_bar(3, "15:00", s, 15) for s in (A, B, c)}

    class Zero:
        def size(self, targets, **kwargs):
            return tuple(0.0 for _ in targets)

    result = host.replay_batch_day(
        trading_date=date(2025, 1, 3),
        settlement_timestamp=datetime(2025, 1, 3, 15),
        settlement_price=dict.fromkeys((A, B, c), 15),
        margin_rates=dict.fromkeys((A, B, c), 0),
        opportunities=[(c, 0.0, {c}, bars)],
        contract_bars=[{A: bars[A], c: bars[c]}],
        next_open=False,
        next_close=True,
        funded=True,
        decision_bars_to_feed=False,
        sizer=Zero(),
        lot_size=1,
    )
    assert [(o.symbol, o.status) for o in result.orders] == [(A, "CANCELLED")]
    assert result.cash == 90
    assert host.order_owner.reserved_cash() == 40
    assert host.unfinished_contracts == {B}


def test_unconfirmed_cancellation_does_not_release_lower_priority_hold():
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    owner = host.order_owner
    second_id = next(key for key, (order, _, _) in owner._held_orders.items() if order.symbol == B)
    owner.cancel_order(second_id, reason="manual request", at=datetime(2025, 1, 3, 14))
    assert owner.reserved_cash() == 80
    result = day(host, 3, 15, [], [A, B])
    assert {(o.symbol, o.status) for o in result.orders} == {(A, "CANCELLED"), (B, "CANCELLED")}
    assert result.cash == 90
    assert owner.reserved_cash() == 0


def test_later_conditional_order_hold_is_not_counted_as_competing_cash():
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    owner = host.order_owner
    second_id = next(key for key, (order, _, _) in owner._held_orders.items() if order.symbol == B)
    owner._conditional_purchase_ids.add(second_id)
    result = day(host, 3, 15, [], [A, B])
    assert {(o.symbol, o.status) for o in result.orders} == {(A, "CANCELLED"), (B, "FILLED")}
    assert result.cash == 30
    assert owner.reserved_cash() == 0


def test_missing_cancel_confirmation_rolls_back_the_execution_day(monkeypatch):
    from joseph_api.execution import ExecutionReportKind

    from joseph_mini.trading.reference_owner import OrderOwnerError

    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    before_entries = tuple(host._ledger.entries())
    before_reservations = host.order_owner.reserved_cash()
    before_batches = host.order_owner._cash_batches.copy()
    before_orders = host.order_owner._cash_order_batches.copy()
    session = host._session_counter._session
    reports = session.reports

    def drop_second_cancel():
        for report in reports():
            if report.order_id.endswith("1-0") and report.kind is ExecutionReportKind.CANCEL:
                continue
            yield report

    monkeypatch.setattr(session, "reports", drop_second_cancel)
    with pytest.raises(OrderOwnerError, match="next_close execution is unconfirmed"):
        day(host, 3, 15, [], [A, B])
    assert tuple(host._ledger.entries()) == before_entries
    assert host.order_owner.reserved_cash() == before_reservations == 80
    assert host.order_owner._cash_batches == before_batches
    assert host.order_owner._cash_order_batches == before_orders
    assert host._positions.get_all_positions() == []
    assert host._date == date(2025, 1, 2)
    with pytest.raises(ValueError, match="open a new engine"):
        day(host, 4, 10, [], [A, B])
