from datetime import date, datetime

import pytest
from joseph_api.execution import ExecutionReportKind
from test_gateway_pricing import ETF, engine_bar, funded_day, funded_engine
from test_next_close_priority_boundaries import A, B, FourLots, day

from joseph_mini.oms import OrderOwnerError
from joseph_mini.trading.reference_owner import PartialTargetError


def execute(host, n, prices, volumes=None, reverse=False):
    volumes = volumes or {}
    symbols = [B, A] if reverse else [A, B]
    bars = {
        s: engine_bar(n, "15:00", s, prices[s]).model_copy(update={"volume": volumes.get(s, 1000)})
        for s in symbols
    }
    return host.replay_batch_day(
        trading_date=date(2025, 1, n),
        settlement_timestamp=datetime(2025, 1, n, 15),
        settlement_price=prices,
        margin_rates={s: 0 for s in symbols},
        opportunities=[],
        contract_bars=[bars],
        next_open=False,
        next_close=True,
        funded=True,
        sizer=FourLots(),
        lot_size=1,
    )


def orders(result):
    return [(o.symbol, o.side, o.status, o.filled_quantity) for o in result.orders]


def holdings(result):
    return sorted((p.symbol, p.quantity) for p in result.positions)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("terminal", ["cancel", "reject"])
@pytest.mark.parametrize("repeat", [1, 2])
def test_partial_buy_confirms_its_fill_and_lets_the_sibling_purchase(
    monkeypatch, reverse, terminal, repeat
):
    # Two four-lot targets share one budget. The gateway fills two lots of the
    # first and ends the balance with a cancel or a reject for participation,
    # delivered once or twice; the released remainder lets the sibling buy fill
    # and the residual holding stays booked.
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    assert host.order_owner.reserved_cash() == 80
    session = host._session_counter._session
    original = session.reports

    def reports():
        for report in original():
            if report.kind is ExecutionReportKind.CANCEL:
                if terminal == "reject":
                    report = report.model_copy(
                        update={
                            "kind": ExecutionReportKind.REJECT,
                            "reason": "rejected by the venue",
                        }
                    )
                for _ in range(repeat):
                    yield report
                continue
            yield report

    monkeypatch.setattr(session, "reports", reports)
    result = execute(host, 3, {A: 10, B: 10}, {A: 2}, reverse=reverse)
    status = "CANCELLED" if terminal == "cancel" else "REJECTED"
    assert orders(result) == [(A, "BUY", status, 2), (B, "BUY", "FILLED", 4)]
    assert sorted((f.symbol, f.fill_quantity) for f in result.fills) == [(A, 2), (B, 4)]
    assert holdings(result) == [(A, 2), (B, 4)]
    assert result.cash == 30
    assert host.order_owner.reserved_cash() == 0
    assert host.order_owner._cash_holds == {}
    assert host.unfinished_contracts == set()


@pytest.mark.parametrize("second", ["reject-after-cancel", "reject-other-reason"])
def test_terminal_report_with_the_same_identity_but_new_content_fails_closed(monkeypatch, second):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    entries = tuple(host._ledger.entries())
    session = host._session_counter._session
    original = session.reports

    def reports():
        for report in original():
            if report.kind is ExecutionReportKind.CANCEL and report.order_id.endswith("0-0"):
                # Same report identity, different content: a terminal report that
                # disagrees with the recorded terminal state is not a repeat.
                reject = report.model_copy(
                    update={"kind": ExecutionReportKind.REJECT, "reason": "rejected by the venue"}
                )
                if second == "reject-after-cancel":
                    yield report
                    yield reject
                else:
                    yield reject
                    yield reject.model_copy(update={"reason": "a different reason"})
                continue
            yield report

    monkeypatch.setattr(session, "reports", reports)
    with pytest.raises(OrderOwnerError, match="conflicting terminal report"):
        execute(host, 3, {A: 10, B: 10}, {A: 2})
    assert tuple(host._ledger.entries()) == entries
    assert host._positions.get_all_positions() == []
    assert host.order_owner.reserved_cash() == 80


@pytest.mark.parametrize("after_fill", ["cancel", "reject"])
def test_terminal_report_racing_a_full_fill(monkeypatch, after_fill):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A], [A])
    entries = tuple(host._ledger.entries())
    session = host._session_counter._session
    original = session.reports

    def reports():
        for report in original():
            yield report
            if report.kind is ExecutionReportKind.FILL:
                # A terminal report racing a full fill: a late cancel is a settled
                # race, a reject contradicts the units already booked.
                yield report.model_copy(
                    update={
                        "kind": ExecutionReportKind.CANCEL
                        if after_fill == "cancel"
                        else ExecutionReportKind.REJECT,
                        "reason": "late terminal report",
                    }
                )

    monkeypatch.setattr(session, "reports", reports)
    if after_fill == "cancel":
        result = execute(host, 3, {A: 10, B: 10})
        assert orders(result) == [(A, "BUY", "FILLED", 4)]
        assert result.cash == 50 and host.order_owner.reserved_cash() == 0
    else:
        with pytest.raises(OrderOwnerError, match="conflicting terminal report"):
            execute(host, 3, {A: 10, B: 10})
        assert tuple(host._ledger.entries()) == entries
        assert host._positions.get_all_positions() == []
        assert host.order_owner.reserved_cash() == 40


def test_partial_buy_is_reissued_from_actual_holdings_at_the_next_decision():
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    execute(host, 3, {A: 10, B: 10}, {A: 2})
    # The same four-lot targets plan from the two lots actually held: only the
    # two-lot shortfall is submitted, as a new order at the new decision.
    decision = day(host, 4, 10, [A, B], [A, B], decision_only_marks=(A, B))
    assert decision.orders == () and decision.fills == ()
    working = host.order_owner.working_orders()
    assert [(o.symbol, o.side, o.quantity, o.status) for o in working] == [
        (A, "BUY", 2, "ACCEPTED")
    ]
    assert working[0].order_id == "target-2025-01-04-0-0"
    assert host.order_owner.reserved_cash() == 20
    result = execute(host, 5, {A: 10, B: 10})
    assert orders(result) == [(A, "BUY", "FILLED", 2)]
    assert holdings(result) == [(A, 4), (B, 4)]
    assert result.cash == 10
    assert host.order_owner.reserved_cash() == 0


def test_partial_sale_keeps_the_residual_and_reissues_the_exit():
    host = funded_engine(100)
    funded_day(host, 2, 10, 1.0)
    first = funded_day(host, 3, 10, 0.0, volume=4)
    assert orders(first) == [(ETF, "SELL", "CANCELLED", 4)]
    assert holdings(first) == [(ETF, 6)]
    assert first.cash == 40
    assert host.order_owner.reserved_cash() == 0
    # The exit is planned again from the six units still held.
    second = funded_day(host, 4, 12, 0.0, finalize=True)
    assert orders(second) == [(ETF, "SELL", "FILLED", 6)]
    assert holdings(second) == []
    assert second.cash == 112


@pytest.mark.parametrize("reverse", [False, True])
def test_live_partial_without_a_terminal_report_still_stops_the_sibling(monkeypatch, reverse):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    entries = tuple(host._ledger.entries())
    session = host._session_counter._session
    original = session.reports
    fills = []

    def reports():
        for report in original():
            if report.kind is ExecutionReportKind.FILL:
                fills.append((report.order_id, report.quantity))
            if report.kind is ExecutionReportKind.CANCEL and report.order_id.endswith("0-0"):
                continue
            yield report

    monkeypatch.setattr(session, "reports", reports)
    with pytest.raises(PartialTargetError):
        execute(host, 3, {A: 10, B: 10}, {A: 2}, reverse=reverse)
    # Without the cancel the first target's balance is still live, so the day
    # rolls back to its checkpoint and the reservations survive intact.
    assert tuple(host._ledger.entries()) == entries
    assert host._positions.get_all_positions() == []
    assert host.order_owner.reserved_cash() == 80
    if not reverse:
        assert len(fills) == 1 and fills[0][1] == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_sale_does_not_block_an_affordable_sibling_buy(monkeypatch, reverse):
    import test_next_close_permutation as cases

    captured = {}
    original_factory = cases.funded_engine

    def factory(*args, **kwargs):
        engine = original_factory(*args, **kwargs)
        captured["host"] = engine
        return engine

    monkeypatch.setattr(cases, "funded_engine", factory)
    outcome = cases.replay(20, reverse, sale_volume=2)
    # Two of five units sell and the balance is cancelled while the sibling buy,
    # affordable from its own batch budget, fills; every fee is charged once.
    assert outcome["cash"] == pytest.approx(200 - 50.05 - 100.1 + 19.98)
    assert sorted(
        (p.symbol, p.quantity) for p in captured["host"]._positions.get_all_positions()
    ) == [(A, 3), (B, 5)]
    assert sorted((f["side"], f["quantity"], f["price"]) for f in outcome["fills"]) == [
        ("BUY", 5, 20),
        ("SELL", 2, 10),
    ]
    assert sorted((o["side"], o["status"], o["filled"]) for o in outcome["orders"]) == [
        ("BUY", "FILLED", 5),
        ("SELL", "CANCELLED", 2),
    ]


@pytest.mark.parametrize(
    ("price", "sale_volume", "buy_status", "cash"),
    [
        (20, 1000, "FILLED", 99.8),
        (20, 0, "FILLED", 49.85),
        (20, 2, "FILLED", 69.83),
        (29.99, 1000, "CANCELLED", 199.9),
        (29.99, 0, "CANCELLED", 149.95),
        (29.99, 2, "CANCELLED", 169.93),
        (31, 1000, "CANCELLED", 199.9),
        (31, 0, "CANCELLED", 149.95),
        (31, 2, "CANCELLED", 169.93),
    ],
)
def test_same_batch_sale_proceeds_never_extend_the_batch_budget(
    price, sale_volume, buy_status, cash
):
    import test_next_close_permutation as cases

    # The buy is reviewed against the budget snapshotted when the batch was
    # submitted (149.95 after the first purchase). Same-batch sale proceeds,
    # whether none, partial or complete, do not raise that budget, so a buy
    # whose principal alone fits (29.99 x 5) still fails once its fee is counted.
    outcome = cases.replay(price, False, sale_volume=sale_volume)
    buy = next(o for o in outcome["orders"] if o["side"] == "BUY")
    assert (buy["status"], buy["filled"]) == (buy_status, 5.0 if buy_status == "FILLED" else 0.0)
    if buy_status == "CANCELLED":
        assert buy["reason"] == "insufficient cash at execution"
    assert outcome["cash"] == pytest.approx(cash)


def test_daily_close_clock_pins_decision_submission_and_next_session_fill(monkeypatch):
    from joseph_trading_gw_bar import BarGateway

    submitted = []
    submit = BarGateway.submit

    def record(self, command):
        submitted.append((command.symbol, command.quantity, command.as_of))
        return submit(self, command)

    monkeypatch.setattr(BarGateway, "submit", record)

    def engine():
        return funded_engine(90, fill_timing="next_close", commission_bp=0)

    # The decision sees only its own close: the submitted quantity and stamp do
    # not depend on the next session's price or volume.
    pins = []
    for execution_price, volume in ((10, 1000), (11, 1000), (10, 0)):
        host = engine()
        submitted.clear()
        decision = day(host, 2, 10, [A], [A])
        pins.append(list(submitted))
        assert decision.fills == () and holdings(decision) == []
        assert host.order_owner.reserved_cash() == 40
        submitted.clear()
        result = execute(host, 3, {A: execution_price, B: 10}, {A: volume})
        # No report, no fill: the execution day submits nothing of its own.
        assert submitted == []
        if volume == 0:
            assert orders(result) == [(A, "BUY", "CANCELLED", 0)]
            assert result.fills == () and result.cash == 90
            assert host.order_owner.reserved_cash() == 0
            submitted.clear()
            later = execute(host, 4, {A: 10, B: 10})
            assert submitted == [] and later.fills == () and later.orders == ()
        else:
            assert orders(result) == [(A, "BUY", "FILLED", 4)]
            assert [(f.fill_price, f.fill_quantity) for f in result.fills] == [(execution_price, 4)]
            assert result.cash == 90 - 4 * execution_price
    assert pins[0] == pins[1] == pins[2] == [(A, 4, datetime(2025, 1, 2, 15))]
