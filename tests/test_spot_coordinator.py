from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal

import pytest
from joseph_alpha import build_spot_targets
from joseph_api.execution import ExecutionReport, ExecutionReportKind
from joseph_trading_gw import open_session

from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.spot_coordinator import SpotBuyCoordinator


@dataclass(frozen=True)
class Bar:
    symbol: str
    timestamp: datetime
    trading_date: date
    open: float = 2
    high: float = 4
    low: float = 1
    close: float = 3
    volume: float = 1000
    limit_up: float | None = None
    limit_down: float | None = None
    open_time: datetime | None = None


@dataclass(frozen=True)
class Cost:
    symbol: str
    trading_date: date
    known_at: datetime
    rate: float = 0.01
    fixed_per_lot: float = 0
    multiplier: float = 1
    close_rate: float | None = None
    close_today_rate: float | None = None
    close_fixed_per_lot: float | None = None
    close_today_fixed_per_lot: float | None = None


class Costs:
    def cost(self, symbol, trading_day, at):
        return Cost(symbol, trading_day, at)


@pytest.mark.parametrize(
    ("allocation", "weight", "budget"), [(100, 0.8, 80), (50, 0.8, 40), (100, 0.3, 30)]
)
def test_budget_is_allocation_times_allocated_target_weight(allocation, weight, budget):
    t = datetime(2024, 1, 2, 15)
    target = build_spot_targets(t, [("A", weight)], lambda _, w: w, {"A": "SSE.SPOT"})[0]
    session = open_session("gw-bar", feed=GatewayFeed(), cost_inputs=Costs(), bar_class="daily")
    coordinator = SpotBuyCoordinator(session=session, initial_cash=Decimal(100))
    command = coordinator.submit(
        target=target,
        allocation=Decimal(allocation),
        order_id="buy",
        execution_close=datetime(2024, 1, 3, 15),
    )
    assert command.cash_budget == budget
    assert command.as_of == t


def test_alpha_cash_buy_via_real_checked_gateway_at_next_close():
    t = datetime(2024, 1, 2, 15)
    next_close = datetime(2024, 1, 3, 15)
    target = build_spot_targets(t, [("A", 0.8)], lambda _, w: w, {"A": "SSE.SPOT"})[0]
    feed = GatewayFeed()
    session = open_session("gw-bar", feed=feed, cost_inputs=Costs(), bar_class="daily")
    coordinator = SpotBuyCoordinator(session=session, initial_cash=Decimal(100))
    first = Bar(target.identity, t, t.date())
    feed.push(first)
    assert coordinator.drain() == ()
    command = coordinator.submit(
        target=target, allocation=Decimal(100), order_id="buy", execution_close=next_close
    )
    assert command.as_of == t and command.timing == "next_close"
    assert command.quantity is None and command.cash_budget == 80
    assert coordinator.drain() == ()
    feed.push(replace(first, timestamp=datetime(2024, 1, 2, 16)))
    assert coordinator.drain() == ()
    assert coordinator.oms.snapshot("buy").status == "ACCEPTED"
    early = ExecutionReport(
        report_id="early",
        order_id="buy",
        kind=ExecutionReportKind.FILL,
        gateway_id="gw-bar",
        venue_clock=datetime(2024, 1, 3, 9, 30),
        trading_day=next_close.date(),
        price=2,
        quantity=1,
        exact_quantity="1",
        terminal=True,
        fee=0,
    )
    with pytest.raises(ValueError):
        coordinator.apply_report(early)
    assert coordinator.oms.snapshot("buy").status == "ACCEPTED"
    feed.push(replace(first, timestamp=next_close, trading_date=next_close.date(), open=2, close=3))
    (report,) = coordinator.drain()
    assert report.venue_clock == next_close and report.price == 3
    assert report.exact_quantity is not None and report.terminal is True
    assert coordinator.oms.snapshot("buy").status == "FILLED"
    row = coordinator.ledger.publish(next_close.date(), {target.identity: Decimal(3)})
    units = Decimal(report.exact_quantity)
    assert units * 3 + Decimal(str(report.fee)) <= Decimal(80)
    assert Decimal(row["positions"][0]["exact_quantity"]) == units
    assert Decimal(row["cash"]["amount"]) == Decimal(100) - units * 3 - Decimal(str(report.fee))
    coordinator.apply_report(report)
    with pytest.raises(ValueError):
        coordinator.apply_report(report.model_copy(update={"price": 4}))
    assert coordinator.ledger.publish(next_close.date(), {}) == row


@pytest.mark.parametrize("weight", [0, -0.2])
def test_nonpositive_weight_does_not_submit_initial_buy(weight):
    target = Target(datetime(2024, 1, 2, 15), "A", "SSE.SPOT", weight)
    session = open_session("gw-bar", feed=GatewayFeed(), cost_inputs=Costs(), bar_class="daily")
    coordinator = SpotBuyCoordinator(session=session, initial_cash=Decimal(100))
    with pytest.raises(ValueError):
        coordinator.submit(
            target=target,
            allocation=Decimal(100),
            order_id="buy",
            execution_close=datetime(2024, 1, 3, 15),
        )
    assert coordinator.command is None


@dataclass(frozen=True)
class Target:
    as_of: datetime
    product: str
    identity: str
    weight: float


def test_foreign_gateway_report_is_rejected_before_mutation():
    t = datetime(2024, 1, 2, 15)
    close = datetime(2024, 1, 3, 15)
    session = open_session("gw-bar", feed=GatewayFeed(), cost_inputs=Costs(), bar_class="daily")
    coordinator = SpotBuyCoordinator(session=session, initial_cash=Decimal(100))
    coordinator.submit(
        target=Target(t, "A", "SSE.SPOT", 0.8),
        allocation=Decimal(100),
        order_id="buy",
        execution_close=close,
    )
    report = ExecutionReport(
        report_id="foreign",
        order_id="buy",
        kind=ExecutionReportKind.FILL,
        gateway_id="foreign",
        venue_clock=close,
        trading_day=close.date(),
        price=3,
        quantity=1,
        exact_quantity="1",
        terminal=True,
        fee=0,
    )
    with pytest.raises(ValueError):
        coordinator.apply_report(report)
    assert coordinator.oms.snapshot("buy").status == "ACCEPTED"


def test_submit_exception_blocks_retry_even_if_gateway_accepted_order():
    feed = GatewayFeed()
    session = open_session("gw-bar", feed=feed, cost_inputs=Costs(), bar_class="daily")

    class AmbiguousSession:
        def submit(self, command):
            session.submit(command)
            raise RuntimeError("response lost")

        def reports(self):
            return session.reports()

    coordinator = SpotBuyCoordinator(session=AmbiguousSession(), initial_cash=Decimal(100))
    t = datetime(2024, 1, 2, 15)
    target = Target(t, "A", "SSE.SPOT", 0.8)
    args = {
        "target": target,
        "allocation": Decimal(100),
        "order_id": "buy",
        "execution_close": datetime(2024, 1, 3, 15),
    }
    with pytest.raises(RuntimeError):
        coordinator.submit(**args)
    with pytest.raises(ValueError):
        coordinator.submit(**args)


def test_real_gateway_rotation_uses_exact_holdings_and_net_proceeds():
    t0 = datetime(2024, 1, 2, 15)
    t = datetime(2024, 1, 3, 15)
    close = datetime(2024, 1, 4, 15)
    feed = GatewayFeed()
    session = open_session("gw-bar", feed=feed, cost_inputs=Costs(), bar_class="daily")
    coordinator = SpotBuyCoordinator(session=session, initial_cash=Decimal(100))
    a = Target(t0, "A", "SSE.SPOT", 0.8)
    b = Target(t, "B", "SSE.OTHER", 1.0)
    feed.push(Bar(a.identity, t0, t0.date()))
    feed.push(Bar(b.identity, t0, t0.date()))
    coordinator.drain()
    coordinator.submit(target=a, allocation=Decimal(100), order_id="initial", execution_close=t)
    coordinator.drain()
    feed.push(Bar(a.identity, t, t.date()))
    feed.push(Bar(b.identity, t, t.date()))
    (initial,) = coordinator.drain()
    held = Decimal(initial.exact_quantity)
    assert coordinator.ledger.holding(a.identity) == held
    sell, buy = coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell-A",
        buy_order_id="buy-B",
        execution_close=close,
    )
    assert sell.as_of == buy.as_of == t
    assert sell.exact_quantity == str(held)
    assert buy.funding_order_ids == ("sell-A",) and buy.cash_budget is None
    coordinator.drain()
    feed.push(Bar(b.identity, close, close.date(), close=2))
    assert coordinator.drain() == ()
    feed.push(Bar(a.identity, close, close.date(), close=4))
    sold, bought = coordinator.drain()
    assert (sold.order_id, bought.order_id) == ("sell-A", "buy-B")
    assert Decimal(sold.exact_quantity) == held
    assert coordinator.ledger.holding(a.identity) == 0
    assert coordinator.ledger.holding(b.identity) == Decimal(bought.exact_quantity)
    assert (
        coordinator.oms.snapshot("sell-A").status
        == coordinator.oms.snapshot("buy-B").status
        == "FILLED"
    )
    row = coordinator.ledger.publish(close.date(), {b.identity: Decimal(2)})
    expected_cash = (
        Decimal(100)
        - held * 3
        - Decimal(str(initial.fee))
        + held * 4
        - Decimal(str(sold.fee))
        - Decimal(bought.exact_quantity) * 2
        - Decimal(str(bought.fee))
    )
    assert Decimal(row["cash"]["amount"]) == expected_cash
    assert Decimal(row["nav"]["amount"]) == expected_cash + Decimal(bought.exact_quantity) * 2


def rotation_setup(costs=None):
    t0 = datetime(2024, 1, 2, 15)
    t = datetime(2024, 1, 3, 15)
    feed = GatewayFeed()
    session = open_session("gw-bar", feed=feed, cost_inputs=costs or Costs(), bar_class="daily")
    coordinator = SpotBuyCoordinator(session=session, initial_cash=Decimal(100))
    a = Target(t0, "A", "SSE.SPOT", 0.8)
    b = Target(t, "B", "SSE.OTHER", 1)
    for symbol in (a.identity, b.identity):
        feed.push(Bar(symbol, t0, t0.date()))
    coordinator.drain()
    coordinator.submit(target=a, allocation=Decimal(100), order_id="initial", execution_close=t)
    coordinator.drain()
    for symbol in (a.identity, b.identity):
        feed.push(Bar(symbol, t, t.date()))
    (initial,) = coordinator.drain()
    return coordinator, feed, a, b, initial


def test_funded_buy_rejects_buy_reference_without_mutation():
    coordinator, _, a, b, _ = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    coordinator._rotation_commands["buy"] = coordinator._rotation_commands["buy"].model_copy(
        update={"funding_order_ids": ("initial",)}
    )
    coordinator.command = coordinator.command.model_copy(
        update={"as_of": coordinator._rotation_commands["buy"].as_of}
    )
    coordinator._closes["initial"] = close
    before = (
        coordinator.oms.snapshot("initial"),
        coordinator.oms.snapshot("buy"),
        coordinator.ledger.publish(close.date(), {a.identity: Decimal(3)}),
        coordinator.reports,
        dict(coordinator._reservations),
    )
    report = ExecutionReport(
        report_id="invalid-funding",
        order_id="buy",
        kind=ExecutionReportKind.FILL,
        gateway_id="gw-bar",
        venue_clock=close,
        trading_day=close.date(),
        price=3,
        quantity=1,
        exact_quantity="1",
        fee=0,
        terminal=True,
    )
    with pytest.raises(ValueError, match="invalid funding command"):
        coordinator.apply_report(report)
    assert before == (
        coordinator.oms.snapshot("initial"),
        coordinator.oms.snapshot("buy"),
        coordinator.ledger.publish(close.date(), {a.identity: Decimal(3)}),
        coordinator.reports,
        dict(coordinator._reservations),
    )


def test_funded_buy_cannot_use_unrelated_cash():
    coordinator, _, a, b, initial = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    sell = ExecutionReport(
        report_id="manual-sell",
        order_id="sell",
        kind=ExecutionReportKind.FILL,
        gateway_id="gw-bar",
        venue_clock=close,
        trading_day=close.date(),
        price=3,
        quantity=float(initial.exact_quantity),
        exact_quantity=initial.exact_quantity,
        fee=0,
        terminal=True,
    )
    coordinator.apply_report(sell)
    before = (
        coordinator.oms.snapshot("sell"),
        coordinator.oms.snapshot("buy"),
        coordinator.ledger.publish(close.date(), {}),
        coordinator.reports,
        dict(coordinator._reservations),
    )
    quantity = Decimal(initial.exact_quantity) + 1
    buy = ExecutionReport(
        report_id="manual-buy",
        order_id="buy",
        kind=ExecutionReportKind.FILL,
        gateway_id="gw-bar",
        venue_clock=close,
        trading_day=close.date(),
        price=3,
        quantity=float(quantity),
        exact_quantity=str(quantity),
        fee=0,
        terminal=True,
    )
    with pytest.raises(ValueError, match="funding proceeds"):
        coordinator.apply_report(buy)
    assert before == (
        coordinator.oms.snapshot("sell"),
        coordinator.oms.snapshot("buy"),
        coordinator.ledger.publish(close.date(), {}),
        coordinator.reports,
        dict(coordinator._reservations),
    )


def test_cash_exit_sells_exact_holding():
    coordinator, feed, a, b, initial = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    sell, buy = coordinator.rotate(
        target=replace(b, weight=0),
        sell_symbol=a.identity,
        sell_order_id="exit",
        buy_order_id="unused",
        execution_close=close,
    )
    assert buy is None and sell.exact_quantity == initial.exact_quantity
    coordinator.drain()
    feed.push(Bar(a.identity, close, close.date(), close=4))
    (fill,) = coordinator.drain()
    row = coordinator.ledger.publish(close.date(), {})
    held = Decimal(initial.exact_quantity)
    assert row["positions"] == []
    assert Decimal(row["cash"]["amount"]) == Decimal(100) - held * 3 - Decimal(
        str(initial.fee)
    ) + held * 4 - Decimal(str(fill.fee))
    assert coordinator.drain() == ()


@pytest.mark.parametrize("target_bar", [None, {"volume": 0}, {"limit_up": 3}])
def test_unavailable_target_holds_both(target_bar):
    coordinator, feed, a, b, initial = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    coordinator.drain()
    feed.push(Bar(a.identity, close, close.date()))
    if target_bar is not None:
        feed.push(Bar(b.identity, close, close.date(), **target_bar))
    assert coordinator.drain() == ()
    assert coordinator.ledger.holding(a.identity) == Decimal(initial.exact_quantity)
    assert (
        coordinator.oms.snapshot("sell").status
        == coordinator.oms.snapshot("buy").status
        == "ACCEPTED"
    )


def test_unfilled_sell_records_dependency_cancel():
    class MissingSellCost(Costs):
        def cost(self, symbol, trading_day, at):
            if symbol == "SSE.SPOT" and trading_day == date(2024, 1, 4):
                return None
            return super().cost(symbol, trading_day, at)

    coordinator, feed, a, b, initial = rotation_setup(MissingSellCost())
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    coordinator.drain()
    for symbol in (a.identity, b.identity):
        feed.push(Bar(symbol, close, close.date()))
    assert coordinator.drain() == ()
    assert coordinator.ledger.holding(a.identity) == Decimal(initial.exact_quantity)
    assert coordinator.oms.snapshot("buy").reason == "dependency unfilled"
    assert [
        (r.order_id, r.reason) for r in coordinator.reports if r.kind == ExecutionReportKind.CANCEL
    ][-2:] == [("sell", "missing or mismatched cost input"), ("buy", "dependency unfilled")]
    assert coordinator.drain() == ()


def test_failed_buy_after_sale_records_execution_difference():
    coordinator, feed, a, b, initial = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    coordinator.drain()
    feed.push(Bar(a.identity, close, close.date(), close=4))
    feed.push(Bar(b.identity, close, close.date(), close=1e20))
    (sell,) = coordinator.drain()
    row = coordinator.ledger.publish(close.date(), {})
    assert row["positions"] == []
    assert Decimal(row["cash"]["amount"]) == Decimal(100) - Decimal(
        initial.exact_quantity
    ) * 3 - Decimal(str(initial.fee)) + Decimal(sell.exact_quantity) * 4 - Decimal(str(sell.fee))
    assert coordinator.execution_differences == (("buy", "no fill at the bar"),)
    assert coordinator.drain() == ()


def test_replace_pending_pair_with_newer_decision():
    coordinator, feed, a, b, initial = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell1",
        buy_order_id="buy1",
        execution_close=close,
    )
    coordinator.drain()
    feed.push(Bar(a.identity, close, close.date()))
    assert coordinator.drain() == ()
    new_t = datetime(2024, 1, 4, 16)
    new_close = datetime(2024, 1, 5, 15)
    for symbol in (a.identity, b.identity):
        feed.push(Bar(symbol, new_t, new_t.date()))
    coordinator.rotate(
        target=replace(b, as_of=new_t),
        sell_symbol=a.identity,
        sell_order_id="sell2",
        buy_order_id="buy2",
        execution_close=new_close,
    )
    assert (
        coordinator.oms.snapshot("sell1").status
        == coordinator.oms.snapshot("buy1").status
        == "CANCELLED"
    )
    coordinator.drain()
    for symbol in (a.identity, b.identity):
        feed.push(Bar(symbol, new_close, new_close.date()))
    fills = coordinator.drain()
    assert [f.order_id for f in fills] == ["sell2", "buy2"]
    assert fills[0].exact_quantity == initial.exact_quantity


def test_partial_sell_rejected_without_ledger_mutation():
    coordinator, _feed, a, b, initial = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    report = ExecutionReport(
        report_id="partial",
        order_id="sell",
        kind=ExecutionReportKind.FILL,
        gateway_id="gw-bar",
        venue_clock=close,
        trading_day=close.date(),
        price=3,
        quantity=1,
        exact_quantity="1",
        fee=0,
        terminal=False,
    )
    with pytest.raises(ValueError):
        coordinator.apply_report(report)
    assert coordinator.ledger.holding(a.identity) == Decimal(initial.exact_quantity)
    assert coordinator.oms.snapshot("sell").status == "ACCEPTED"


@pytest.mark.parametrize("target_bar", [None, {"volume": 0}, {"limit_up": 3}])
def test_pair_waits_for_later_joint_close(target_bar):
    coordinator, feed, a, b, _initial = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    coordinator.drain()
    feed.push(Bar(a.identity, close, close.date()))
    if target_bar is not None:
        feed.push(Bar(b.identity, close, close.date(), **target_bar))
    assert coordinator.drain() == ()
    later = datetime(2024, 1, 5, 15)
    for symbol in (a.identity, b.identity):
        feed.push(Bar(symbol, later, later.date()))
    assert [r.order_id for r in coordinator.drain()] == ["sell", "buy"]


def test_sell_price_changes_proceeds_not_decision_commands():
    outcomes = []
    for price in (3, 4):
        coordinator, feed, a, b, _ = rotation_setup()
        close = datetime(2024, 1, 4, 15)
        commands = coordinator.rotate(
            target=b,
            sell_symbol=a.identity,
            sell_order_id="sell",
            buy_order_id="buy",
            execution_close=close,
        )
        coordinator.drain()
        feed.push(Bar(a.identity, close, close.date(), close=price))
        feed.push(Bar(b.identity, close, close.date(), close=2))
        sell, buy = coordinator.drain()
        outcomes.append(
            (
                tuple(c.model_dump() for c in commands),
                Decimal(sell.exact_quantity) * Decimal(str(sell.price)) - Decimal(str(sell.fee)),
                Decimal(buy.exact_quantity),
            )
        )
    assert outcomes[0][0] == outcomes[1][0]
    assert outcomes[0][1] < outcomes[1][1]
    assert outcomes[0][2] < outcomes[1][2]


def test_replacement_duplicate_id_preserves_pending_pair():
    coordinator, _feed, a, b, _ = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    coordinator.drain()
    with pytest.raises(ValueError, match="duplicate"):
        coordinator.rotate(
            target=replace(b, as_of=close),
            sell_symbol=a.identity,
            sell_order_id="sell",
            buy_order_id="new",
            execution_close=datetime(2024, 1, 5, 15),
        )
    assert (
        coordinator.oms.snapshot("sell").status
        == coordinator.oms.snapshot("buy").status
        == "ACCEPTED"
    )
    assert [c.order_id for c in coordinator.commands] == ["initial", "sell", "buy"]


def test_split_buy_rejected_without_ledger_mutation():
    coordinator, _feed, a, b, initial = rotation_setup()
    close = datetime(2024, 1, 4, 15)
    coordinator.rotate(
        target=b,
        sell_symbol=a.identity,
        sell_order_id="sell",
        buy_order_id="buy",
        execution_close=close,
    )
    report = ExecutionReport(
        report_id="partial-buy",
        order_id="buy",
        kind=ExecutionReportKind.FILL,
        gateway_id="gw-bar",
        venue_clock=close,
        trading_day=close.date(),
        price=3,
        quantity=1,
        exact_quantity="1",
        fee=0,
        terminal=False,
    )
    with pytest.raises(ValueError):
        coordinator.apply_report(report)
    assert coordinator.ledger.holding(a.identity) == Decimal(initial.exact_quantity)
    assert coordinator.ledger.holding(b.identity) == 0
    assert coordinator.oms.snapshot("buy").status == "ACCEPTED"


def test_multiple_pending_buys_reserve_shared_cash():
    t = datetime(2024, 1, 2, 15)
    session = open_session("gw-bar", feed=GatewayFeed(), cost_inputs=Costs(), bar_class="daily")
    coordinator = SpotBuyCoordinator(session=session, initial_cash=Decimal(100))
    targets = build_spot_targets(
        t, [("A", 0.6), ("B", 0.6)], lambda _, w: w, {"A": "SSE.A", "B": "SSE.B"}
    )
    coordinator.submit(
        target=targets[0],
        allocation=Decimal(100),
        order_id="a",
        execution_close=datetime(2024, 1, 3, 15),
    )
    with pytest.raises(ValueError, match="cash"):
        coordinator.submit(
            target=targets[1],
            allocation=Decimal(100),
            order_id="b",
            execution_close=datetime(2024, 1, 3, 15),
        )
    assert len(coordinator.commands) == 1
