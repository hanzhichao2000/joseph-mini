from datetime import date

import pytest
from joseph_api.execution import ExecutionReportKind
from test_gateway_pricing import funded_engine
from test_next_close_priority_boundaries import A, B, day

from joseph_mini.oms import OrderOwnerError


def test_close_allocation_rejects_two_missing_reports(monkeypatch):
    import test_next_close_permutation as cases

    factory = cases.funded_engine
    captured = {}

    def new_host(*args, **kwargs):
        host = factory(*args, **kwargs)
        captured["host"] = host
        session = host._session_counter._session
        reports = session.reports

        def filtered():
            for report in reports():
                if report.order_id == "target-2025-01-04-0-0" and report.kind in (
                    ExecutionReportKind.PLACED,
                    ExecutionReportKind.FILL,
                ):
                    captured.setdefault("dropped", []).append(report.kind)
                    continue
                yield report

        session.reports = filtered
        return host

    monkeypatch.setattr(cases, "funded_engine", new_host)
    with pytest.raises(OrderOwnerError, match="close allocation has no confirmed fill"):
        cases.replay(31, False, sale_volume=2)
    host = captured["host"]
    assert captured["dropped"] == [ExecutionReportKind.PLACED, ExecutionReportKind.FILL]
    assert host._ledger.balance() == pytest.approx(149.95)
    assert [(p.symbol, p.quantity) for p in host._positions.get_all_positions()] == [(A, 5)]
    assert host._date == date(2025, 1, 4)


def test_placed_then_zero_fill_cancel_is_allowed(monkeypatch):
    import test_next_close_permutation as cases

    factory = cases.funded_engine

    def new_host(*args, **kwargs):
        host = factory(*args, **kwargs)
        session = host._session_counter._session
        reports = session.reports

        def placed_then_cancel():
            for report in reports():
                if (
                    report.order_id == "target-2025-01-04-0-0"
                    and report.kind is ExecutionReportKind.CANCEL
                ):
                    yield report.model_copy(
                        update={"kind": ExecutionReportKind.PLACED, "report_id": "placed-zero-sale"}
                    )
                yield report

        session.reports = placed_then_cancel
        return host

    monkeypatch.setattr(cases, "funded_engine", new_host)
    result = cases.replay(31, False, sale_volume=0)
    assert {(o["side"], o["status"], o["filled"]) for o in result["orders"]} == {
        ("SELL", "CANCELLED", 0),
        ("BUY", "CANCELLED", 0),
    }
    assert result["fills"] == []
    assert result["cash"] == pytest.approx(149.95)


def test_close_allocation_with_two_possible_orders_aborts_and_rolls_back(monkeypatch):
    import test_next_close_permutation as cases

    factory = cases.funded_engine
    captured = {}

    def new_host(*args, **kwargs):
        host = factory(*args, **kwargs)
        captured["host"] = host
        owner = host.order_owner
        resolve = owner._resolve_close_allocation

        def inject_ambiguity(symbol, side, offset, trading_day):
            key = next(
                key
                for key, (order, _, _) in owner._held_orders.items()
                if (order.symbol, order.side, order.offset) == (symbol, side, offset)
            )
            order, bar, decision = owner._held_orders[key]
            other = order.model_copy(update={"order_id": "other-sale", "quantity": 1.0})
            owner._oms.submit(other)
            owner._oms.accept(other.order_id)
            owner._held_orders[other.order_id] = (other, bar, decision)
            owner._known_orders[other.order_id] = other
            return resolve(symbol, side, offset, trading_day)

        owner._resolve_close_allocation = inject_ambiguity
        return host

    monkeypatch.setattr(cases, "funded_engine", new_host)
    with pytest.raises(OrderOwnerError, match="ambiguous or missing order identity"):
        cases.replay(20, False)
    host = captured["host"]
    assert host._ledger.balance() == pytest.approx(149.95)
    assert [(p.symbol, p.quantity) for p in host._positions.get_all_positions()] == [(A, 5)]
    assert "other-sale" not in host.order_owner._held_orders
    assert host._date == date(2025, 1, 4)


def test_unbound_allocation_is_rejected_before_matching(monkeypatch):
    host = funded_engine(90, fill_timing="next_close", commission_bp=0)
    monkeypatch.setattr(host._session_counter, "bind_fill_economics", lambda _: False)
    with pytest.raises(ValueError, match="requires bound purchase review capability"):
        day(host, 2, 10, [A, B], [A, B])
    assert host._session_counter.calls == 0


def test_close_fill_without_actual_allocation_is_rejected(monkeypatch):
    import test_next_close_permutation as cases

    from joseph_mini.trading.day_context import FillAllocation

    original = FillAllocation.__call__
    factory = cases.funded_engine
    captured = {}

    def no_close_allocation(self, **kwargs):
        if kwargs["side"] == "SELL" and kwargs["offset"] == "CLOSE":
            return 0.0
        return original(self, **kwargs)

    def new_host(*args, **kwargs):
        host = factory(*args, **kwargs)
        captured["host"] = host
        return host

    monkeypatch.setattr(FillAllocation, "__call__", no_close_allocation)
    monkeypatch.setattr(cases, "funded_engine", new_host)
    with pytest.raises(
        OrderOwnerError, match="close fill does not match a unique gateway allocation"
    ):
        cases.replay(20, False)
    host = captured["host"]
    assert host._ledger.balance() == pytest.approx(149.95)
    assert host._date == date(2025, 1, 4)


def test_close_report_quantity_must_match_allocation(monkeypatch):
    import test_next_close_permutation as cases

    factory = cases.funded_engine
    captured = {}

    def new_host(*args, **kwargs):
        host = factory(*args, **kwargs)
        captured["host"] = host
        session = host._session_counter._session
        reports = session.reports

        def changed_fill():
            for report in reports():
                if (
                    report.order_id == "target-2025-01-04-0-0"
                    and report.kind is ExecutionReportKind.FILL
                ):
                    report = report.model_copy(update={"quantity": 4.0})
                yield report

        session.reports = changed_fill
        return host

    monkeypatch.setattr(cases, "funded_engine", new_host)
    with pytest.raises(
        OrderOwnerError, match="close fill does not match a unique gateway allocation"
    ):
        cases.replay(20, False)
    host = captured["host"]
    assert host._ledger.balance() == pytest.approx(149.95)
    assert host._date == date(2025, 1, 4)
