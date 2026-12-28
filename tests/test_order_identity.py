from datetime import UTC, date, datetime

import pytest
from joseph_api.execution import ExecutionReport, ExecutionReportKind, PhysicalOrder

from joseph_mini.oms.order_identity import OrderIdentityRegistry

NOW = datetime(2025, 1, 2, tzinfo=UTC)


def order(order_id="order-1", symbol="SHFE.rb2505"):
    return PhysicalOrder(
        order_id=order_id,
        symbol=symbol,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=NOW,
    )


def report(order_id="order-1"):
    return ExecutionReport(
        report_id="fill-1",
        order_id=order_id,
        kind=ExecutionReportKind.FILL,
        gateway_id="test",
        venue_clock=NOW,
        price=100,
        quantity=1,
        trading_day=date(2025, 1, 2),
        fee=0,
    )


def test_report_resolves_registered_physical_symbol_and_account():
    registry = OrderIdentityRegistry()
    expected = registry.register("account-a", order())
    assert registry.register("account-a", order()) == expected
    assert registry.resolve("account-a", report()) == expected
    assert expected.symbol == "SHFE.rb2505"
    assert not hasattr(report(), "symbol")


def test_unknown_and_cross_account_reports_are_rejected():
    registry = OrderIdentityRegistry()
    registry.register("account-a", order())
    with pytest.raises(ValueError, match="unknown order"):
        registry.resolve("account-a", report("missing"))
    with pytest.raises(ValueError, match="another account"):
        registry.resolve("account-b", report())


def test_conflicting_registrations_are_rejected_without_mutation():
    registry = OrderIdentityRegistry()
    expected = registry.register("account-a", order())
    with pytest.raises(ValueError, match="conflicting identity"):
        registry.register("account-a", order(symbol="SHFE.rb2510"))
    with pytest.raises(ValueError, match="conflicting identity"):
        registry.register("account-b", order())
    assert registry.resolve("account-a", report()) == expected


def test_blank_account_is_rejected():
    with pytest.raises(ValueError, match="account_id"):
        OrderIdentityRegistry().register(" ", order())


def test_batch_reports_resolve_registered_physical_orders(tmp_path, monkeypatch):
    from test_daily_securities import (
        test_composed_daily_decisions_follow_gateway_submission as simulate,
    )

    seen = []
    original = OrderIdentityRegistry.resolve

    def observe(self, account_id, report):
        identity = original(self, account_id, report)
        seen.append(identity)
        return identity

    monkeypatch.setattr(OrderIdentityRegistry, "resolve", observe)
    simulate(tmp_path, monkeypatch, "next_open")
    assert seen and all(item.account_id and item.symbol for item in seen)


@pytest.mark.parametrize("symbol", ["CFFEX.IM2208", "IM2208.CFE", "IM2208"])
def test_catalog_identity_uses_admitted_product(symbol):
    from joseph_mini.batch_admission import _catalog_physical

    assert _catalog_physical(symbol, "CFFEX.IM") == "CFFEX.IM2208"


@pytest.mark.parametrize(
    "symbol", ["CFFEX.IF2208", "SHFE.IM2208", "IM2213", "IM2208.OTHER", "IM%1"]
)
def test_catalog_rejects_unknown_or_conflicting_identity(symbol):
    from joseph_mini.batch_admission import _catalog_physical

    with pytest.raises(ValueError):
        _catalog_physical(symbol, "CFFEX.IM")


def test_linked_rotation_resolves_both_physical_legs(tmp_path, monkeypatch):
    from test_funding_policy import test_open_rotation as rotate

    identities = []
    resolve = OrderIdentityRegistry.resolve

    def observe(self, account_id, report):
        identity = resolve(self, account_id, report)
        if report.kind == ExecutionReportKind.FILL:
            identities.append(identity)
        return identity

    monkeypatch.setattr(OrderIdentityRegistry, "resolve", observe)
    rotate(tmp_path, monkeypatch, None, 1.0, 15.0)
    assert len({item.account_id for item in identities}) == 1
    assert len({item.order_id for item in identities}) == 3
    assert identities[0].symbol == identities[1].symbol != identities[2].symbol
