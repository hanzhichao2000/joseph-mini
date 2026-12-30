from datetime import date, datetime

import pytest
from joseph_api.execution import ExecutionReportKind
from test_gateway_pricing import engine_bar, funded_engine
from test_next_close_priority_boundaries import A, B, FourLots, day

from joseph_mini.trading.reference_owner import OrderOwnerError, PartialTargetError


def execute(host, *, price_a=10, volume_a=1000, reverse=False):
    bars = {
        A: engine_bar(3, "15:00", A, price_a).model_copy(update={"volume": volume_a}),
        B: engine_bar(3, "15:00", B, 10),
    }
    ordered = {s: bars[s] for s in ([B, A] if reverse else [A, B])}
    return host.replay_batch_day(
        trading_date=date(2025, 1, 3),
        settlement_timestamp=datetime(2025, 1, 3, 15),
        settlement_price={A: price_a, B: 10},
        margin_rates={A: 0, B: 0},
        opportunities=[],
        contract_bars=[ordered],
        next_open=False,
        next_close=True,
        funded=True,
        sizer=FourLots(),
        lot_size=1,
    )


@pytest.mark.parametrize("missing", ["first", "last"])
@pytest.mark.parametrize("reverse", [False, True])
def test_lost_fill_fails_closed_even_for_last_order(monkeypatch, missing, reverse):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    entries = tuple(host._ledger.entries())
    held = host.order_owner._cash_holds.copy()
    batches = host.order_owner._cash_batches.copy()
    session = host._session_counter._session
    original = session.reports
    target = "0-0" if missing == "first" else "1-0"
    emitted, dropped = [], []

    def reports():
        for report in original():
            if report.kind is ExecutionReportKind.FILL:
                emitted.append(report.order_id)
                if report.order_id.endswith(target):
                    dropped.append(report.order_id)
                    continue
            yield report

    monkeypatch.setattr(session, "reports", reports)
    with pytest.raises(OrderOwnerError, match="next_close .*unconfirmed"):
        execute(host, price_a=15 if missing == "first" else 10, reverse=reverse)
    assert len(dropped) == 1
    if missing == "first":
        assert len(emitted) == 1  # no later purchase reaches fill synthesis
    else:
        assert len(emitted) == 2
    assert tuple(host._ledger.entries()) == entries
    assert host._positions.get_all_positions() == []
    assert host.order_owner._cash_holds == held
    assert host.order_owner._cash_batches == batches
    assert host._date == date(2025, 1, 2)
    with pytest.raises(ValueError, match="open a new engine"):
        day(host, 4, 10, [], [A, B])


@pytest.mark.parametrize("sale_volume", [2, 1000])
def test_lost_sale_fill_fails_even_when_buy_uses_independent_cash(monkeypatch, sale_volume):
    import test_next_close_permutation as cases

    original_factory = cases.funded_engine
    captured = {}

    def factory(*args, **kwargs):
        host = original_factory(*args, **kwargs)
        captured["host"] = host
        session = host._session_counter._session
        original_reports = session.reports

        def reports():
            for report in original_reports():
                if (
                    report.kind is ExecutionReportKind.FILL
                    and report.order_id == "target-2025-01-04-0-0"
                ):
                    captured["dropped"] = report.order_id
                    continue
                yield report

        session.reports = reports
        return host

    monkeypatch.setattr(cases, "funded_engine", factory)
    with pytest.raises(
        OrderOwnerError,
        match="gateway close allocation has no confirmed fill",
    ):
        cases.replay(20, False, sale_volume=sale_volume)
    host = captured["host"]
    assert captured["dropped"] == "target-2025-01-04-0-0"
    assert host._ledger.balance() == pytest.approx(149.95)
    assert [(p.symbol, p.quantity) for p in host._positions.get_all_positions()] == [(A, 5)]
    assert host._date == date(2025, 1, 4)


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_sale_without_its_cancel_never_publishes_a_success(monkeypatch, reverse):
    import test_next_close_permutation as cases

    original_factory = cases.funded_engine
    captured = {}

    def factory(*args, **kwargs):
        host = original_factory(*args, **kwargs)
        captured["host"] = host
        session = host._session_counter._session
        original = session.reports

        def reports():
            for report in original():
                if (
                    report.kind is ExecutionReportKind.CANCEL
                    and report.order_id == "target-2025-01-04-0-0"
                ):
                    continue
                yield report

        session.reports = reports
        return host

    monkeypatch.setattr(cases, "funded_engine", factory)
    # Two of five units sell and the balance's cancel is lost: the live remainder
    # cannot be replanned, so the day rolls back and publishes no success.
    with pytest.raises(PartialTargetError):
        cases.replay(20, reverse, sale_volume=2)
    host = captured["host"]
    assert host._ledger.balance() == pytest.approx(149.95)
    assert [(p.symbol, p.quantity) for p in host._positions.get_all_positions()] == [(A, 5)]
    assert host._date == date(2025, 1, 4)


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_earlier_target_without_its_cancel_stops_later_purchase(monkeypatch, reverse):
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
        execute(host, price_a=15, volume_a=2, reverse=reverse)
    assert len(fills) == 1 and fills[0][0].endswith("0-0") and fills[0][1] == 2
    assert tuple(host._ledger.entries()) == entries
    assert host._positions.get_all_positions() == []
    assert host.order_owner.reserved_cash() == 80


@pytest.mark.parametrize("include_later_bar", [False, True])
def test_lost_partial_fill_followed_by_cancel_fails_closed(monkeypatch, include_later_bar):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    entries = tuple(host._ledger.entries())
    session = host._session_counter._session
    original = session.reports
    observed = []

    def reports():
        for report in original():
            observed.append((report.order_id, report.kind))
            if report.order_id.endswith("0-0") and report.kind is ExecutionReportKind.FILL:
                continue
            yield report

    monkeypatch.setattr(session, "reports", reports)
    bars = {A: engine_bar(3, "15:00", A, 10).model_copy(update={"volume": 2})}
    if include_later_bar:
        bars[B] = engine_bar(3, "15:00", B, 10)
    with pytest.raises(OrderOwnerError, match="next_close purchase fill is unconfirmed"):
        host.replay_batch_day(
            trading_date=date(2025, 1, 3),
            settlement_timestamp=datetime(2025, 1, 3, 15),
            settlement_price={A: 10, B: 10},
            margin_rates={A: 0, B: 0},
            opportunities=[],
            contract_bars=[bars],
            next_open=False,
            next_close=True,
            funded=True,
            sizer=FourLots(),
            lot_size=1,
        )
    assert any(key.endswith("0-0") and kind is ExecutionReportKind.FILL for key, kind in observed)
    assert any(key.endswith("0-0") and kind is ExecutionReportKind.CANCEL for key, kind in observed)
    assert not any(
        key.endswith("1-0") and kind is ExecutionReportKind.FILL for key, kind in observed
    )
    assert tuple(host._ledger.entries()) == entries
    assert host._positions.get_all_positions() == []
    assert host.order_owner.reserved_cash() == 80


def test_fill_economics_must_match_purchase_review(monkeypatch):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    entries = tuple(host._ledger.entries())
    session = host._session_counter._session
    original = session.reports

    def reports():
        for report in original():
            if report.order_id.endswith("0-0") and report.kind is ExecutionReportKind.FILL:
                report = report.model_copy(update={"fee": 1.0})
            yield report

    monkeypatch.setattr(session, "reports", reports)
    with pytest.raises(OrderOwnerError, match="purchase fill differs from reviewed execution"):
        execute(host)
    assert tuple(host._ledger.entries()) == entries
    assert host._positions.get_all_positions() == []
    assert host.order_owner.reserved_cash() == 80


def test_terminal_after_placement_without_fill_is_ambiguous(monkeypatch):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A, B], [A, B])
    entries = tuple(host._ledger.entries())
    session = host._session_counter._session
    original = session.reports

    def reports():
        for report in original():
            if report.order_id.endswith("1-0") and report.kind is ExecutionReportKind.CANCEL:
                yield report.model_copy(
                    update={"kind": ExecutionReportKind.PLACED, "report_id": "ambiguous-placement"}
                )
            yield report

    monkeypatch.setattr(session, "reports", reports)
    with pytest.raises(OrderOwnerError, match="terminal after placement lacks fill evidence"):
        day(host, 3, 15, [], [A, B])
    assert tuple(host._ledger.entries()) == entries
    assert host._positions.get_all_positions() == []
    assert host.order_owner.reserved_cash() == 80


@pytest.mark.parametrize("reverse", [False, True])
def test_lost_earlier_fill_blocks_purchase_from_other_batch(monkeypatch, reverse):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    day(host, 2, 10, [A], [A])
    day(host, 3, 10, [B], [B], decision_only_marks=[A])
    entries = tuple(host._ledger.entries())
    session = host._session_counter._session
    original = session.reports
    fills = []

    def reports():
        for report in original():
            if report.kind is ExecutionReportKind.FILL:
                fills.append(report.order_id)
                if report.order_id.startswith("target-2025-01-02"):
                    continue
            yield report

    monkeypatch.setattr(session, "reports", reports)
    bars = {s: engine_bar(4, "15:00", s, 12.5 if s == A else 10) for s in (A, B)}
    ordered = {s: bars[s] for s in ([B, A] if reverse else [A, B])}
    with pytest.raises(OrderOwnerError, match="next_close .*unconfirmed"):
        host.replay_batch_day(
            trading_date=date(2025, 1, 4),
            settlement_timestamp=datetime(2025, 1, 4, 15),
            settlement_price={A: 12.5, B: 10},
            margin_rates={A: 0, B: 0},
            opportunities=[],
            contract_bars=[ordered],
            next_open=False,
            next_close=True,
            funded=True,
            sizer=FourLots(),
            lot_size=1,
        )
    assert len(fills) == 1 and fills[0].startswith("target-2025-01-02")
    assert tuple(host._ledger.entries()) == entries
    assert host.order_owner.reserved_cash() == 80
