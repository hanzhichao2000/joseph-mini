from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction

import pytest
from cost_stub import Costs
from joseph_api.execution import ExecutionReport, PhysicalOrder
from joseph_dal.execution_costs import CostRecord

from joseph_mini.batch_tick_costs import FrozenResearchTickCosts, research_tick_cost_revision
from joseph_mini.batch_tick_terms import ResearchTickRecord, ResearchTickTerms
from joseph_mini.oms import AdmissionResult, StepResult, report_prefix_entry
from joseph_mini.trading import day_engine
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.intraday_policy import check_risk_terms, freeze_risk_terms
from joseph_mini.trading.ledger import checked_fraction_text
from joseph_mini.trading.position import MarginRates

START = datetime(2025, 1, 2, 10, tzinfo=UTC)
SYMBOL = "CFFEX.IM2502"
OTHER = "CFFEX.IM2503"


def terms():
    return {
        "account_id": "account",
        "revision": "r1",
        "contracts": {
            SYMBOL: {
                "valid_from": START - timedelta(days=1),
                "valid_until": START + timedelta(days=3),
                "allowed": (("BUY", "OPEN"), ("SELL", "CLOSE_TODAY")),
                "max_long": 2,
                "max_short": 0,
            }
        },
    }


class TickGateway:
    def __init__(self):
        self.calls = []
        self.queue = []
        self.current = None
        self.order = None
        self.last_fill = None

    def advance(self, *, until):
        self.calls.append(("advance", until))
        self.current = until
        if self.order is not None:
            self.last_fill = ExecutionReport(
                report_id="fill",
                order_id=self.order.order_id,
                kind="fill",
                gateway_id="synthetic-checked",
                venue_clock=until,
                trading_day=until.date(),
                price=100,
                quantity=1,
                fee=2,
            )
            self.queue.append(self.last_fill)
            self.order = None

    def submit(self, command, *, submitted_at):
        assert submitted_at == self.current
        self.calls.append(("submit", command.as_of, submitted_at))
        self.order = command

    def cancel(self, order_id):
        self.calls.append(("cancel", order_id, self.current))

    def reports(self):
        pending, self.queue = self.queue, []
        yield from pending

    def finish(self):
        self.calls.append(("finish", self.current))


class CheckedOwner:
    coherent_risk = True
    owner_id = "synthetic-checked-owner"
    features = ("tick",)
    batch_features = ("direct-quantity", "tick")
    admitted_gateways = ("synthetic-checked",)

    def __init__(self, session):
        self.session = session
        self.identity = None
        self.prefix = ()
        self.fills = ()
        self.orders = {}
        self.steps = []

    def checkpoint(self):
        return (self.identity, self.prefix, self.fills, self.orders.copy())

    def restore(self, state):
        self.identity, self.prefix, self.fills, self.orders = state

    def has_open_order(self, symbol):
        return False

    def submit_logical(self, order, *, marks, at):
        raise NotImplementedError

    def cancel_order(self, order_id, *, reason, at):
        raise NotImplementedError

    def snapshot(self):
        raise NotImplementedError

    def logical_status(self, logical_order_id):
        raise NotImplementedError

    def bind_risk_session(self, session_id, *, fresh):
        if fresh:
            if self.identity is not None or self.prefix or self.fills or self.orders:
                return False
            self.identity = session_id
            return True
        return self.identity == session_id

    def bind_batch_account(self, view):
        self.view = view

    def risk_readback(self, *, at):
        projection = self.view.risk_projection(at)
        capital = Fraction(projection.cash_balance_exact) + sum(
            Fraction(leg.unrealized_pnl_exact) for leg in projection.legs
        )
        margin = sum((Fraction(str(leg.current_margin)) for leg in projection.legs), Fraction())
        return {
            "cutoff": at,
            "account_id": projection.account_id,
            "binding_generation": projection.binding_generation,
            "ledger_revision": projection.ledger_revision,
            "valuation_revision": projection.valuation_revision,
            "report_watermark": projection.report_watermark,
            "processed_fill_ids": projection.processed_fill_ids,
            "reservation_revision": 0,
            "risk_capital_exact": checked_fraction_text(capital),
            "margin_max_exact": checked_fraction_text(margin),
            "available_exact": checked_fraction_text(capital - margin),
            "utilization_exact": checked_fraction_text(margin / capital),
            "denominator_nonpositive": False,
            "severity": "OK",
        }

    def unbind_batch_account(self):
        pass

    def report_progress(self):
        return self.prefix, self.fills

    def reconcile_reports(self, *, at, marks):
        fills = []
        for item in self.session.reports():
            self.prefix += (report_prefix_entry(item),)
            if item.kind == "fill" and item.report_id not in self.fills:
                self.fills += (item.report_id,)
                fills.append(item)
        return StepResult(fills=tuple(fills))

    @contextmanager
    def dispatch_guard(self, commands, *, at, linked_kwargs=None):
        projection = self.view.risk_projection(at, symbols=(commands[0].symbol,))
        assert projection.session_id == self.identity
        assert projection.report_watermark == self.prefix
        yield

    def submit_physical(self, item, *, marks, at):
        self.orders[item.order_id] = (item.symbol, item.side, item.offset)
        self.session.submit(item.as_command())
        return AdmissionResult((item,), ())

    def describe_order(self, order_id):
        return self.orders.get(order_id)

    def step(self, *, at, marks, window_end=False):
        self.steps.append(at)
        return StepResult()


class FrozenTickCosts:
    revision = "fee-r1"
    window_start = START
    window_end = START + timedelta(seconds=1)

    def cost(self, symbol, trading_day, at):
        return CostRecord(
            symbol,
            trading_day,
            self.window_start,
            0,
            2,
            1,
            close_rate=0,
            close_today_rate=0,
            close_fixed_per_lot=2,
            close_today_fixed_per_lot=2,
        )


class TickSessionFactory:
    gateway_id = "synthetic-checked"

    def __init__(self, costs, result_factory=TickGateway):
        self.cost_inputs = costs
        self.result_factory = result_factory
        self.created = []

    def __call__(self):
        gateway = self.result_factory()
        self.created.append(gateway)
        return gateway


def declare_owner(monkeypatch):
    from joseph_mini.oms import host

    monkeypatch.setattr(
        host, "discover_order_owners", lambda: {"synthetic-checked-owner": CheckedOwner}
    )


def research_costs(
    end,
    *,
    hedge_class="speculative",
    second_short="0.1",
    window_start=START,
    symbols=(SYMBOL, OTHER),
    multiplier=1,
    pin=None,
):
    revision = "1" * 64
    records = tuple(
        ResearchTickRecord(
            symbol=symbol,
            day=start.date(),
            known_at=window_start,
            published_at=None,
            effective_from=start - timedelta(hours=10),
            effective_until=start + timedelta(hours=14),
            research_available_at=start,
            multiplier=Decimal(multiplier),
            rate=Decimal(0),
            fixed_per_lot=Decimal(2),
            close_rate=Decimal(0),
            close_today_rate=Decimal(0),
            close_fixed_per_lot=Decimal(2),
            close_today_fixed_per_lot=Decimal(2),
            margin_rate_long=Decimal("0.1"),
            margin_rate_short=Decimal(second_short if start != window_start else "0.1"),
            hedge_margin_rate_long=Decimal("0.15"),
            hedge_margin_rate_short=Decimal("0.25"),
            opening_fee_price_ceiling=Decimal(120),
            settlement=Decimal(100),
            settlement_known_at=start + timedelta(seconds=1),
            settlement_published_at=None,
            settlement_research_available_at=start + timedelta(seconds=1),
            source_reference=f"file:source-binding.json sha256:{revision}",
        )
        for symbol in symbols
        for start in (window_start, window_start + timedelta(days=1))
        if start <= end
    )
    source = ResearchTickTerms(
        source_revision=revision,
        known_at=window_start,
        assumption_reason="synthetic checked account",
        assumption_from=window_start,
        assumption_until=end + timedelta(days=1),
        assumption_fields=("terms", "settlement"),
        account_id="account",
        hedge_class=hedge_class,
        risk_revision=revision,
        risk_contracts=(),
        records=records,
        terms_sha256="2" * 64,
    )
    return FrozenResearchTickCosts(
        terms=source,
        expected_revision=pin
        or research_tick_cost_revision(source, window_start=window_start, window_end=end),
        window_start=window_start,
        window_end=end,
        evidence_digest=revision,
    )


def make_engine(monkeypatch, *, window_end=None, costs=None, permissions=None):
    declare_owner(monkeypatch)
    monkeypatch.setattr(
        day_engine,
        "open_order_owner",
        lambda name, *, session, planner, policy, _verified_factory: CheckedOwner(session),
    )
    if costs is None:
        costs = FrozenTickCosts()
        costs.window_end = window_end or START + timedelta(seconds=1)
    factory = TickSessionFactory(costs)
    engine = day_engine.TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=costs,
        checked_session_factory=factory,
        checked_window_start=START,
        checked_window_end=window_end or START + timedelta(seconds=1),
        checked_gateway_id="synthetic-checked",
        feed=GatewayFeed(),
        route=False,
        account_id="account",
        order_owner="synthetic-checked-owner",
        owner_policy={"coherent_risk_terms": permissions or terms()},
    )
    return engine, factory.created[0]


def research_engine(monkeypatch, *, window_end=None):
    end = window_end or START + timedelta(seconds=1)
    return make_engine(monkeypatch, window_end=end, costs=research_costs(end))


def test_scalar_terms_cannot_open_even_with_visible_mark(monkeypatch):
    engine, gateway = make_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    result = _run_one_intent(engine, lambda port: _prepare_one_intent(port, _one_order(), end))
    assert [row.status for row in result.orders] == ["REJECTED"]
    assert result.orders[0].reason == "tick margin class and four rates are not supported"
    assert not any(call[0] == "submit" for call in gateway.calls)


@pytest.mark.parametrize(
    "hedge_class,first_rates,second_rates",
    [
        ("speculative", MarginRates(0.1, 0.1), MarginRates(0.1, 0.2)),
        ("hedge", MarginRates(0.15, 0.25), MarginRates(0.15, 0.25)),
    ],
)
def test_second_day_short_uses_daily_fill_risk_and_settlement_rates(
    monkeypatch, hedge_class, first_rates, second_rates
):
    sent = START + timedelta(days=1)
    end = sent + timedelta(seconds=1)
    permissions = terms()
    permissions["contracts"][SYMBOL].update(allowed=(("SELL", "OPEN"),), max_short=1)
    costs = research_costs(end, hedge_class=hedge_class, second_short="0.2")
    engine, gateway = make_engine(monkeypatch, window_end=end, costs=costs, permissions=permissions)
    engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=START + timedelta(seconds=1),
        margin_rates={SYMBOL: first_rates},
        intraday_driver=lambda port: None,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
    )

    def driver(port):
        port.begin_clock(sent)
        port.reconcile(sent)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=sent, at=sent)
        port.advance(until=sent)
        port.reconcile(sent)
        order = _one_order().model_copy(update={"side": "SELL", "as_of": sent})
        port.submit(order, at=sent)
        port.reconcile(sent)
        port.step(sent)
        port.begin_clock(end)
        port.reconcile(end)
        port.advance(until=end)
        port.reconcile(end)
        projection = engine.order_owner.view.risk_projection(end)
        (leg,) = projection.legs
        assert leg.direction == "SHORT"
        assert leg.booked_margin == leg.current_margin == 100 * second_rates.short
        assert projection.economics[SYMBOL].margin_rate_long == second_rates.long
        port.step(end)
        port.finish(end)

    result = engine.replay_day(
        trading_date=sent.date(),
        events=[],
        settlement_price={SYMBOL: 110},
        settlement_timestamp=end,
        margin_rates={SYMBOL: second_rates},
        intraday_driver=driver,
        intraday_start=sent,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert ("submit", sent, sent) in gateway.calls
    assert result.account_margin == result.positions[0].margin == 110 * second_rates.short


def test_mismatched_research_margin_refused_before_gateway_advance(monkeypatch):
    end = START + timedelta(seconds=1)
    engine, gateway = make_engine(monkeypatch, costs=research_costs(end, hedge_class="hedge"))
    with pytest.raises(ValueError, match="daily margin rates differ"):
        _run_one_intent(engine, lambda port: _prepare_one_intent(port, _one_order(), end))
    assert not gateway.calls


def test_intraday_driver_uses_actual_send_clock_and_one_final_finish(monkeypatch):
    engine, gateway = research_engine(monkeypatch, window_end=START + timedelta(seconds=2))
    sent = START + timedelta(seconds=1)
    end = START + timedelta(seconds=2)
    order = PhysicalOrder(
        order_id="one",
        symbol=SYMBOL,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=START,
        logical_order_id=None,
        deadline=None,
    )

    def driver(port):
        port.begin_clock(sent)
        port.reconcile(sent)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=sent)
        port.advance(until=sent)
        port.reconcile(sent)
        port.submit(order, at=sent)
        port.reconcile(sent)
        port.step(sent)
        port.begin_clock(end)
        port.reconcile(end)
        assert engine.order_owner.fills == ()
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=end, at=end)
        port.advance(until=end)
        port.reconcile(end)
        port.step(end)
        port.finish(end)

    result = engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert [(fill.fill_id, fill.fee) for fill in result.fills] == [("fill", 2)]
    assert gateway.calls == [
        ("advance", sent),
        ("submit", START, sent),
        ("advance", end),
        ("finish", end),
    ]
    assert engine.order_owner.steps == [sent, end]


def test_unadvanced_checked_send_fails_without_fallback():
    gateway = TickGateway()
    session = day_engine._CountingSession(gateway)
    session._checked_tick = True
    session._host_constructed_checked = True
    session._risk_terms = freeze_risk_terms(terms(), account_id="account")
    owner = CheckedOwner(session)
    from test_batch_risk_projection import setup_view

    view, _ = setup_view()
    session.bind_risk(owner, view)
    owner.bind_batch_account(view)
    session.acknowledge(())
    session._clock = START
    order = PhysicalOrder(
        order_id="one",
        symbol=SYMBOL,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=START,
        logical_order_id=None,
        deadline=None,
    )
    session.begin_checked_intent(order.as_command(), START)
    with pytest.raises(ValueError, match="not advanced"):
        session.submit(order.as_command())
    assert gateway.calls == []


def test_terms_are_frozen_and_rechecked_at_actual_send_time():
    raw = terms()
    frozen = freeze_risk_terms(raw, account_id="account")
    raw["contracts"][SYMBOL]["max_long"] = 999
    assert frozen["contracts"][SYMBOL]["max_long"] == 2
    with pytest.raises(TypeError):
        frozen["contracts"][SYMBOL]["max_long"] = 999
    order = PhysicalOrder(
        order_id="one",
        symbol=SYMBOL,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=START,
        logical_order_id=None,
        deadline=None,
    ).as_command()
    check_risk_terms(frozen, account_id="account", command=order, at=START)
    with pytest.raises(ValueError, match="not valid"):
        check_risk_terms(frozen, account_id="account", command=order, at=START + timedelta(days=3))
    with pytest.raises(ValueError, match="account"):
        check_risk_terms(frozen, account_id="wrong", command=order, at=START)
    with pytest.raises(ValueError, match="not valid"):
        check_risk_terms(frozen, account_id="account", command=order, at=START.replace(tzinfo=None))
    with pytest.raises(ValueError, match="do not permit"):
        check_risk_terms(
            frozen,
            account_id="account",
            command=order.model_copy(update={"side": "SELL"}),
            at=START,
        )
    with pytest.raises(ValueError, match="do not permit"):
        check_risk_terms(
            frozen,
            account_id="account",
            command=order.model_copy(update={"offset": "CLOSE"}),
            at=START,
        )
    invalid = terms()
    invalid["contracts"][SYMBOL]["allowed"] = (("SELL", "CLOSE"),)
    with pytest.raises(ValueError, match="permission"):
        freeze_risk_terms(invalid, account_id="account")


def test_fee_known_time_changes_valuation_revision():
    import threading
    from dataclasses import replace
    from types import SimpleNamespace

    from test_batch_risk_projection import setup_view

    from joseph_mini.oms import BatchRiskMark
    from joseph_mini.trading.batch_account import _ProjectionProgress
    from joseph_mini.trading.ledger import LedgerStore

    view, context = setup_view()
    context.ledger = LedgerStore(258.5, init_timestamp=START)
    context.ledger.enable_checked_precision()
    from fractions import Fraction

    context.positions.checked_price = lambda position: Fraction(str(position.avg_price))
    context.intraday_marks = {
        symbol: (BatchRiskMark(100, START), START) for symbol in context.multipliers
    }
    progress = _ProjectionProgress(
        checked_tick=True,
        thread_id=threading.get_ident(),
        booked_fill_ids=(),
        session_id="session",
        watermark=(),
        fee_revision="fee-r1",
        fee_window_start=START - timedelta(days=1),
        fee_window_end=START + timedelta(days=1),
    )
    view._progress = progress

    class TimedCosts:
        known_at = START

        def cost(self, symbol, trading_day, at):
            return SimpleNamespace(
                symbol=symbol,
                trading_date=trading_day,
                multiplier=10,
                rate=0,
                fixed_per_lot=2,
                known_at=self.known_at,
            )

    costs = TimedCosts()
    context.cost_inputs = costs
    cutoff = START + timedelta(seconds=2)
    before = view.risk_projection(cutoff)
    view._progress = replace(progress, fee_revision="fee-r2")
    assert view.risk_projection(cutoff).valuation_revision != before.valuation_revision
    view._progress = progress
    costs.known_at = START + timedelta(seconds=1)
    after = view.risk_projection(cutoff)
    assert after.valuation_revision != before.valuation_revision
    costs.known_at = cutoff + timedelta(seconds=1)
    with pytest.raises(ValueError, match="economics timestamp"):
        view.risk_projection(cutoff)


def test_intraday_driver_requires_explicit_terms_before_gateway_advance(monkeypatch):
    monkeypatch.setattr(
        day_engine, "open_order_owner", lambda name, *, session, planner: CheckedOwner(session)
    )
    gateway = TickGateway()
    engine = day_engine.TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=Costs(multiplier=1),
        gateway=gateway,
        feed=GatewayFeed(),
        route=False,
        account_id="account",
    )
    with pytest.raises(ValueError, match="incomplete intraday"):
        engine.replay_day(
            trading_date=START.date(),
            events=[],
            settlement_price={SYMBOL: 100},
            settlement_timestamp=START + timedelta(seconds=1),
            margin_rates={SYMBOL: 0.1},
            intraday_driver=lambda port: None,
            intraday_start=START,
            intraday_symbols=(SYMBOL,),
        )
    assert gateway.calls == []


def test_checked_owner_factory_cannot_send_before_binding(monkeypatch):
    gateway = TickGateway()
    costs = FrozenTickCosts()
    factory = TickSessionFactory(costs, lambda: gateway)
    declare_owner(monkeypatch)

    def open_owner(name, *, session, planner, policy, _verified_factory):
        order = PhysicalOrder(
            order_id="early",
            symbol=SYMBOL,
            side="BUY",
            offset="OPEN",
            type="MARKET",
            quantity=1,
            as_of=START,
            logical_order_id=None,
            deadline=None,
        )
        session.submit(order.as_command())
        raise AssertionError("unreachable")

    monkeypatch.setattr(day_engine, "open_order_owner", open_owner)
    with pytest.raises(ValueError, match="binding is inactive"):
        day_engine.TradingDayEngine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=0.1,
            cost_inputs=costs,
            checked_session_factory=factory,
            checked_window_start=START,
            checked_window_end=START + timedelta(seconds=1),
            checked_gateway_id="synthetic-checked",
            feed=GatewayFeed(),
            route=False,
            account_id="account",
            order_owner="synthetic-checked-owner",
            owner_policy={"coherent_risk_terms": terms()},
        )
    assert gateway.calls == []


def test_missing_terms_refuse_before_checked_session_factory_runs():
    calls = []

    def factory():
        calls.append("called")
        return TickGateway()

    with pytest.raises(ValueError, match="requires coherent risk terms"):
        day_engine.TradingDayEngine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=0.1,
            cost_inputs=Costs(multiplier=1),
            checked_session_factory=factory,
            feed=GatewayFeed(),
            route=False,
            account_id="account",
        )
    assert calls == []


@pytest.mark.parametrize("missing", [None, "submit", "cancel", "reports", "advance", "finish"])
def test_incomplete_checked_factory_never_opens_bar_or_invokes_owner(monkeypatch, missing):
    from types import SimpleNamespace

    import joseph_trading_gw

    def forbidden(*args, **kwargs):
        pytest.fail("an interface, Bar factory, or owner was called")

    monkeypatch.setattr(joseph_trading_gw, "open_session", forbidden)
    monkeypatch.setattr(
        day_engine,
        "open_order_owner",
        lambda name, *, session, planner, policy, _verified_factory: CheckedOwner(session),
    )
    declare_owner(monkeypatch)
    methods = {name: forbidden for name in ("submit", "cancel", "reports", "advance", "finish")}
    if missing is not None:
        methods[missing] = None
    result = None if missing is None else SimpleNamespace(**methods)
    costs = FrozenTickCosts()
    factory = TickSessionFactory(costs, lambda: result)
    with pytest.raises(TypeError, match="checked session missing required interfaces"):
        day_engine.TradingDayEngine(
            initial_capital=1000,
            multiplier=1,
            margin_rate=0.1,
            cost_inputs=costs,
            checked_session_factory=factory,
            checked_window_start=START,
            checked_window_end=START + timedelta(seconds=1),
            checked_gateway_id="synthetic-checked",
            feed=GatewayFeed(),
            route=False,
            account_id="account",
            order_owner="synthetic-checked-owner",
            owner_policy={"coherent_risk_terms": terms()},
            fill_timing="next_open",
        )


def test_group_event_cannot_submit_before_gateway_advances(monkeypatch):
    engine, gateway = research_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    order = PhysicalOrder(
        order_id="one",
        symbol=SYMBOL,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=START,
        logical_order_id=None,
        deadline=None,
    )

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=end)
        with pytest.raises(ValueError, match="group-end"):
            port.submit(order, at=end)

    with pytest.raises(ValueError, match="driver failed"):
        engine.replay_day(
            trading_date=START.date(),
            events=[],
            settlement_price={SYMBOL: 100},
            settlement_timestamp=end,
            margin_rates={SYMBOL: 0.1},
            intraday_driver=driver,
            intraday_start=START,
            intraday_symbols=(SYMBOL,),
            intraday_final_window=True,
        )
    assert gateway.calls == []


def test_empty_window_steps_at_end_without_inventing_market_data(monkeypatch):
    engine, gateway = research_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    result = engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=lambda port: None,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert result.fills == ()
    assert gateway.calls == [("advance", end), ("finish", end)]
    assert engine.order_owner.steps == [end]


def test_same_session_rebind_preserves_fill_and_rejects_wrong_session(monkeypatch):
    engine, gateway = research_engine(monkeypatch, window_end=START + timedelta(days=1, seconds=1))
    first_end = START + timedelta(seconds=2)
    sent = START + timedelta(seconds=1)
    order = PhysicalOrder(
        order_id="one",
        symbol=SYMBOL,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=START,
        logical_order_id=None,
        deadline=None,
    )
    generations = []

    def first_day(port):
        port.begin_clock(sent)
        port.reconcile(sent)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=sent)
        port.advance(until=sent)
        port.reconcile(sent)
        generations.append(engine.order_owner.view.risk_projection(sent).binding_generation)
        port.submit(order, at=sent)
        port.reconcile(sent)
        port.step(sent)
        port.begin_clock(first_end)
        port.reconcile(first_end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=first_end, at=first_end)
        port.advance(until=first_end)
        port.reconcile(first_end)
        port.step(first_end)

    first = engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=first_end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=first_day,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
    )
    assert [fill.fill_id for fill in first.fills] == ["fill"]
    original_id = engine.order_owner.identity
    gateway.queue.append(gateway.last_fill)
    second_start = START + timedelta(days=1)
    second_end = second_start + timedelta(seconds=1)

    def second_day(port):
        port.begin_clock(second_end)
        port.reconcile(second_end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=second_end, at=second_end)
        port.advance(until=second_end)
        port.reconcile(second_end)
        projection = engine.order_owner.view.risk_projection(second_end)
        assert projection.processed_fill_ids == ("fill",)
        assert projection.session_id == original_id
        generations.append(projection.binding_generation)
        port.step(second_end)
        port.finish(second_end)

    second = engine.replay_day(
        trading_date=second_start.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=second_end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=second_day,
        intraday_start=second_start,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert second.fills == ()
    assert generations[0] != generations[1]
    assert engine.order_owner.identity == original_id
    assert len(engine.order_owner.prefix) == 2
    foreign = day_engine._CountingSession(TickGateway())
    foreign._checked_tick = True
    foreign._host_constructed_checked = True
    foreign._risk_terms = freeze_risk_terms(terms(), account_id="account")
    from test_batch_risk_projection import setup_view

    view, _ = setup_view()
    with pytest.raises(ValueError, match="session identity"):
        foreign.bind_risk(engine.order_owner, view)


def _one_order():
    return PhysicalOrder(
        order_id="one",
        symbol=SYMBOL,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=START,
        logical_order_id=None,
        deadline=None,
    )


def _prepare_one_intent(port, order, at):
    port.begin_clock(at)
    port.reconcile(at)
    port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=at)
    port.advance(until=at)
    port.reconcile(at)
    port.submit(order, at=at)
    port.reconcile(at)
    port.step(at)
    port.finish(at)


def _run_one_intent(engine, driver):
    end = START + timedelta(seconds=1)
    return engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )


@pytest.mark.parametrize(
    "mode", ["wrong_quantity", "wrong_symbol", "wrong_clock", "sent_without_admission", "extra"]
)
def test_checked_physical_send_must_match_one_frozen_request(monkeypatch, mode):
    engine, gateway = research_engine(monkeypatch)
    owner = engine.order_owner

    def submit(item, *, marks, at):
        owner.orders[item.order_id] = (item.symbol, item.side, item.offset)
        if mode == "wrong_quantity":
            owner.session.submit(item.model_copy(update={"quantity": 2}).as_command())
        elif mode == "wrong_symbol":
            owner.session.submit(item.model_copy(update={"symbol": "CFFEX.IH2502"}).as_command())
        elif mode == "wrong_clock":
            owner.session.submit(item.model_copy(update={"as_of": at}).as_command())
        else:
            owner.session.submit(item.as_command())
        if mode == "extra":
            try:
                owner.session.submit(item.model_copy(update={"order_id": "extra"}).as_command())
            except ValueError:
                pass
        return (
            AdmissionResult() if mode == "sent_without_admission" else AdmissionResult((item,), ())
        )

    owner.submit_physical = submit
    end = START + timedelta(seconds=1)
    with pytest.raises(ValueError):
        _run_one_intent(engine, lambda port: _prepare_one_intent(port, _one_order(), end))
    submits = [call for call in gateway.calls if call[0] == "submit"]
    assert len(submits) == (1 if mode in ("sent_without_admission", "extra") else 0)
    with pytest.raises(ValueError, match="failed day"):
        _run_one_intent(engine, lambda port: None)


def test_checked_step_cannot_send_without_port_intent(monkeypatch):
    engine, gateway = research_engine(monkeypatch)
    owner = engine.order_owner
    end = START + timedelta(seconds=1)

    def step(*, at, marks, window_end=False):
        try:
            owner.session.submit(_one_order().as_command())
        except ValueError:
            pass
        return StepResult()

    owner.step = step

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=end)
        port.advance(until=end)
        port.reconcile(end)
        port.step(end)

    with pytest.raises(ValueError, match="session has failed"):
        _run_one_intent(engine, driver)
    assert not any(call[0] == "submit" for call in gateway.calls)


def test_swallowed_report_iteration_error_cannot_publish(monkeypatch):
    engine, gateway = research_engine(monkeypatch, window_end=START + timedelta(seconds=2))
    owner = engine.order_owner
    original_reports = gateway.reports

    def broken_reports():
        for report in original_reports():
            yield report
            if report.kind == "fill":
                raise RuntimeError("report stream broke")

    gateway.reports = broken_reports
    original_reconcile = owner.reconcile_reports

    def swallowing_reconcile(*, at, marks):
        try:
            return original_reconcile(at=at, marks=marks)
        except RuntimeError:
            return StepResult()

    owner.reconcile_reports = swallowing_reconcile
    first = START + timedelta(seconds=1)
    end = START + timedelta(seconds=2)

    def driver(port):
        port.begin_clock(first)
        port.reconcile(first)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=first)
        port.advance(until=first)
        port.reconcile(first)
        port.submit(_one_order(), at=first)
        port.reconcile(first)
        port.step(first)
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=end, at=end)
        port.advance(until=end)
        port.reconcile(end)
        port.step(end)

    with pytest.raises(ValueError, match="session has failed"):
        engine.replay_day(
            trading_date=START.date(),
            events=[],
            settlement_price={SYMBOL: 100},
            settlement_timestamp=end,
            margin_rates={SYMBOL: 0.1},
            intraday_driver=driver,
            intraday_start=START,
            intraday_symbols=(SYMBOL,),
            intraday_final_window=True,
        )
    with pytest.raises(ValueError, match="failed day"):
        _run_one_intent(engine, lambda port: None)


def test_reconciliation_must_fully_drain_checked_reports(monkeypatch):
    engine, gateway = research_engine(monkeypatch)
    engine.order_owner.reconcile_reports = lambda *, at, marks: StepResult()
    end = START + timedelta(seconds=1)

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)

    with pytest.raises(ValueError, match="not fully drained"):
        _run_one_intent(engine, driver)
    assert gateway.calls == []
    assert engine._failed and engine._session_counter._risk_failed


def test_driver_failure_and_failing_restore_preserve_original_and_lock_engine(monkeypatch):
    engine, _ = research_engine(monkeypatch)
    owner = engine.order_owner

    def failed_restore(state):
        raise RuntimeError("restore failure")

    owner.restore = failed_restore
    end = START + timedelta(seconds=1)

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.advance(until=end)
        raise ValueError("original driver failure")

    with pytest.raises(ValueError, match="original driver failure") as error:
        _run_one_intent(engine, driver)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert engine._failed and engine._session_counter._risk_failed
    with pytest.raises(ValueError, match="failed day"):
        _run_one_intent(engine, lambda port: None)


def test_first_clock_failure_and_swallowed_invalid_mark_poison_session(monkeypatch):
    engine, _ = research_engine(monkeypatch)
    with pytest.raises(RuntimeError, match="first clock"):
        _run_one_intent(engine, lambda port: (_ for _ in ()).throw(RuntimeError("first clock")))
    assert engine._failed and engine._session_counter._risk_failed
    with pytest.raises(ValueError, match="failed day"):
        _run_one_intent(engine, lambda port: None)

    engine, _ = research_engine(monkeypatch)
    end = START + timedelta(seconds=1)

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        try:
            port.update_mark(SYMBOL, "bad", source_time=START, at=end)
        except ValueError:
            pass

    with pytest.raises(ValueError, match="driver failed"):
        _run_one_intent(engine, driver)
    assert engine._failed and engine._session_counter._risk_failed


def test_swallowed_order_timezone_mismatch_poison_session(monkeypatch):
    engine, gateway = research_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    order = _one_order().model_copy(update={"as_of": START.replace(tzinfo=None)})

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=end)
        port.advance(until=end)
        port.reconcile(end)
        with pytest.raises(ValueError):
            port.submit(order, at=end)

    with pytest.raises(ValueError, match="driver failed"):
        _run_one_intent(engine, driver)
    assert engine._failed and engine._session_counter._risk_failed
    assert not any(call[0] == "submit" for call in gateway.calls)
    with pytest.raises(ValueError, match="failed day"):
        _run_one_intent(engine, lambda port: None)


def test_checked_owner_receives_only_stable_narrow_session_port(monkeypatch):
    from joseph_mini.oms.protocols import CheckedSessionPort

    engine, _ = research_engine(monkeypatch)
    owner = engine.order_owner
    session = owner.session
    for name in (
        "begin_checked_intent",
        "end_checked_intent",
        "_session",
        "owner_port",
        "_send",
        "advance_checked",
        "finish_checked",
        "__dict__",
        "_OwnerSessionPort__submit",
    ):
        assert not hasattr(session, name)
    assert all(callable(getattr(session, name)) for name in ("submit", "cancel", "reports"))
    assert isinstance(session, CheckedSessionPort)
    with pytest.raises(AttributeError):
        session.submit = lambda command: None

    end = START + timedelta(seconds=1)

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        progress = owner.view._progress
        assert not hasattr(progress, "begin_checked_intent")
        assert not hasattr(progress, "end_checked_intent")
        with pytest.raises((AttributeError, TypeError)):
            progress.watermark = ()
        port.advance(until=end)
        port.reconcile(end)
        port.step(end)
        port.finish(end)

    _run_one_intent(engine, driver)


@pytest.mark.parametrize("operation", ["owner_submit", "owner_step"])
def test_owner_cannot_rearm_host_send_authorization(monkeypatch, operation):
    engine, gateway = research_engine(monkeypatch)
    owner = engine.order_owner
    end = START + timedelta(seconds=1)

    def submit(item, *, marks, at):
        owner.session.end_checked_intent()
        owner.session.begin_checked_intent(item.model_copy(update={"quantity": 2}).as_command(), at)
        owner.session.submit(item.model_copy(update={"quantity": 2}).as_command())
        return AdmissionResult((item,), ())

    def step(*, at, marks, window_end=False):
        owner.session.begin_checked_intent(_one_order().as_command(), at)
        owner.session.submit(_one_order().as_command())
        owner.session.end_checked_intent()
        return StepResult()

    if operation == "owner_submit":
        owner.submit_physical = submit
        driver = lambda port: _prepare_one_intent(port, _one_order(), end)
    else:
        owner.step = step

        def driver(port):
            port.begin_clock(end)
            port.reconcile(end)
            port.advance(until=end)
            port.reconcile(end)
            port.step(end)

    with pytest.raises(AttributeError):
        _run_one_intent(engine, driver)
    assert not any(call[0] == "submit" for call in gateway.calls)
    assert engine._failed


@pytest.mark.parametrize("mode", ["unstarted_overlap", "partial_overlap", "partial_close", "held"])
def test_checked_report_iterator_must_finish_in_same_reconciliation(monkeypatch, mode):
    engine, gateway = research_engine(monkeypatch, window_end=START + timedelta(seconds=2))
    owner = engine.order_owner
    first = START + timedelta(seconds=1)
    end = START + timedelta(seconds=2)
    saved = []
    original_reconcile = owner.reconcile_reports
    finished = [False]

    def finish():
        gateway.calls.append(("finish", gateway.current))
        gateway.queue.extend(
            (
                ExecutionReport(
                    report_id="placed",
                    order_id="one",
                    kind="placed",
                    gateway_id="synthetic-checked",
                    venue_clock=end,
                ),
                ExecutionReport(
                    report_id="fill",
                    order_id="one",
                    kind="fill",
                    gateway_id="synthetic-checked",
                    venue_clock=end,
                    trading_day=end.date(),
                    price=100,
                    quantity=1,
                    fee=2,
                ),
            )
        )
        finished[0] = True

    def reconcile(*, at, marks):
        if not finished[0]:
            return original_reconcile(at=at, marks=marks)
        stream = owner.session.reports()
        saved.append(stream)
        if mode in ("partial_overlap", "partial_close"):
            next(stream)
        if mode in ("unstarted_overlap", "partial_overlap"):
            try:
                list(owner.session.reports())
            except ValueError:
                pass
        elif mode == "partial_close":
            stream.close()
        return StepResult()

    gateway.finish = finish
    gateway.advance = lambda *, until: (
        gateway.calls.append(("advance", until)),
        setattr(gateway, "current", until),
    )[-1]
    owner.reconcile_reports = reconcile

    def driver(port):
        port.begin_clock(first)
        port.reconcile(first)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=first)
        port.advance(until=first)
        port.reconcile(first)
        port.submit(_one_order(), at=first)
        port.reconcile(first)
        port.step(first)
        port.begin_clock(end)
        port.reconcile(end)
        port.advance(until=end)
        port.reconcile(end)
        port.step(end)
        port.finish(end)

    with pytest.raises(ValueError, match="report stream|session has failed"):
        engine.replay_day(
            trading_date=START.date(),
            events=[],
            settlement_price={SYMBOL: 100},
            settlement_timestamp=end,
            margin_rates={SYMBOL: 0.1},
            intraday_driver=driver,
            intraday_start=START,
            intraday_symbols=(SYMBOL,),
            intraday_final_window=True,
        )
    assert engine._failed and engine._session_counter._risk_failed
    if mode != "partial_close":
        with pytest.raises((ValueError, StopIteration)):
            next(saved[0])


def test_named_refusal_is_published_and_next_order_can_trade(monkeypatch):
    from joseph_mini.oms import PhysicalRefusal

    engine, gateway = research_engine(monkeypatch, window_end=START + timedelta(seconds=2))
    owner = engine.order_owner
    original = owner.submit_physical
    first = START + timedelta(seconds=1)
    end = START + timedelta(seconds=2)

    def submit(item, *, marks, at):
        if item.order_id == "refused":
            return AdmissionResult((), (PhysicalRefusal("refused", "insufficient funds"),))
        return original(item, marks=marks, at=at)

    owner.submit_physical = submit
    refused = _one_order().model_copy(update={"order_id": "refused"})
    accepted = _one_order().model_copy(update={"order_id": "accepted"})

    def driver(port):
        port.begin_clock(first)
        port.reconcile(first)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=first)
        port.advance(until=first)
        port.reconcile(first)
        assert port.submit(refused, at=first).refused[0].reason == "insufficient funds"
        port.reconcile(first)
        port.submit(accepted, at=first)
        port.reconcile(first)
        port.step(first)
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=end, at=end)
        port.advance(until=end)
        port.reconcile(end)
        port.step(end)
        port.finish(end)

    result = engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    by_id = {order.order_id: order for order in result.orders}
    assert by_id["refused"].status == "REJECTED"
    assert by_id["refused"].reason == "insufficient funds"
    assert by_id["refused"].submitted_at is None
    assert [item.fill_id for item in result.fills] == ["fill"]
    assert len([call for call in gateway.calls if call[0] == "submit"]) == 1


@pytest.mark.parametrize("mode", ["wrong_id", "empty_reason", "not_refusal", "duplicate"])
def test_invalid_or_duplicate_refusal_never_reaches_gateway(monkeypatch, mode):
    from types import SimpleNamespace

    from joseph_mini.oms import PhysicalRefusal

    engine, gateway = research_engine(monkeypatch)
    owner = engine.order_owner
    end = START + timedelta(seconds=1)

    def submit(item, *, marks, at):
        if mode == "wrong_id":
            refusal = PhysicalRefusal("other", "refused")
        elif mode == "empty_reason":
            refusal = PhysicalRefusal(item.order_id, "  ")
        elif mode == "not_refusal":
            refusal = SimpleNamespace(order_id=item.order_id, reason="refused")
        else:
            refusal = PhysicalRefusal(item.order_id, "refused")
        return AdmissionResult((), (refusal,))

    owner.submit_physical = submit

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=START, at=end)
        port.advance(until=end)
        port.reconcile(end)
        port.submit(_one_order(), at=end)
        if mode == "duplicate":
            port.reconcile(end)
            port.submit(_one_order(), at=end)

    with pytest.raises(ValueError):
        _run_one_intent(engine, driver)
    assert not any(call[0] == "submit" for call in gateway.calls)
    assert engine._failed


@pytest.mark.parametrize("kind,status", [("cancel", "CANCELLED"), ("reject", "REJECTED")])
@pytest.mark.parametrize("duplicate", [False, True])
def test_confirmed_terminal_report_updates_direct_order(monkeypatch, kind, status, duplicate):
    engine, gateway = research_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    order = _one_order()

    def finish():
        report = ExecutionReport(
            report_id="terminal",
            order_id=order.order_id,
            kind=kind,
            gateway_id="synthetic-checked",
            venue_clock=end,
            reason="end of window",
        )
        gateway.queue.extend((report, report) if duplicate else (report,))

    gateway.finish = finish

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=end, at=end)
        port.advance(until=end)
        port.reconcile(end)
        port.submit(order, at=end)
        port.reconcile(end)
        port.step(end)
        port.finish(end)

    result = engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert [(o.status, o.reason, o.terminal_at) for o in result.orders] == [
        (status, "end of window", end)
    ]
    assert result.fills == ()


def test_intraday_visible_snapshot_is_frozen_and_time_bound(monkeypatch):
    from dataclasses import FrozenInstanceError

    engine, _ = research_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    saved = []

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=end, at=end)
        snapshot = port.snapshot(end)
        assert snapshot.account.cutoff == end
        assert snapshot.account.marks[SYMBOL].price == 100
        assert snapshot.fills == ()
        with pytest.raises((FrozenInstanceError, AttributeError)):
            snapshot.fills = ()
        with pytest.raises(TypeError):
            snapshot.account.marks[SYMBOL] = None
        saved.append(snapshot)
        port.advance(until=end)
        port.reconcile(end)
        port.step(end)
        port.finish(end)

    engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert saved[0].account.marks[SYMBOL].price == 100


def test_partial_order_cancelled_next_day_from_confirmed_report(monkeypatch):
    second_start = START + timedelta(days=1)
    second_end = second_start + timedelta(seconds=1)
    engine, gateway = research_engine(monkeypatch, window_end=second_end)
    first_send = START + timedelta(seconds=1)
    first_end = START + timedelta(seconds=2)
    order = _one_order().model_copy(update={"quantity": 2})

    def day_one(port):
        port.begin_clock(first_send)
        port.reconcile(first_send)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=first_send, at=first_send)
        port.advance(until=first_send)
        port.reconcile(first_send)
        port.submit(order, at=first_send)
        port.reconcile(first_send)
        port.step(first_send)
        port.begin_clock(first_end)
        port.reconcile(first_end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=first_end, at=first_end)
        port.advance(until=first_end)
        port.reconcile(first_end)
        port.step(first_end)

    first = engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=first_end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=day_one,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
    )
    assert [(o.status, o.filled_quantity) for o in first.orders] == [("PARTIAL", 1)]

    def finish():
        gateway.queue.append(
            ExecutionReport(
                report_id="final-cancel",
                order_id=order.order_id,
                kind="cancel",
                gateway_id="synthetic-checked",
                venue_clock=second_end,
                reason="window end",
            )
        )

    gateway.finish = finish

    def day_two(port):
        port.begin_clock(second_end)
        port.reconcile(second_end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=second_end, at=second_end)
        port.advance(until=second_end)
        port.reconcile(second_end)
        port.step(second_end)
        port.finish(second_end)

    second = engine.replay_day(
        trading_date=second_start.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=second_end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=day_two,
        intraday_start=second_start,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert [(o.status, o.filled_quantity) for o in second.orders] == [("CANCELLED", 1)]
    assert second.fills == ()


@pytest.mark.parametrize("mode", ["future", "foreign", "unknown"])
def test_invalid_checked_terminal_reports_abort_day(monkeypatch, mode):
    engine, gateway = research_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    order = _one_order()

    def finish():
        gateway.queue.append(
            ExecutionReport(
                report_id="bad-terminal",
                order_id="unknown" if mode == "unknown" else order.order_id,
                kind="cancel",
                gateway_id="foreign" if mode == "foreign" else "synthetic-checked",
                venue_clock=end + timedelta(seconds=1) if mode == "future" else end,
            )
        )

    gateway.finish = finish

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=end, at=end)
        port.advance(until=end)
        port.reconcile(end)
        port.submit(order, at=end)
        port.reconcile(end)
        port.step(end)
        port.finish(end)

    with pytest.raises(ValueError, match="report identity or clock"):
        engine.replay_day(
            trading_date=START.date(),
            events=[],
            settlement_price={SYMBOL: 100},
            settlement_timestamp=end,
            margin_rates={SYMBOL: 0.1},
            intraday_driver=driver,
            intraday_start=START,
            intraday_symbols=(SYMBOL,),
            intraday_final_window=True,
        )
    assert engine._failed and engine._ledger is None


def test_visible_fill_time_is_first_confirmed_clock_even_after_duplicate(monkeypatch):
    end = START + timedelta(seconds=4)
    engine, gateway = research_engine(monkeypatch, window_end=end)
    one, two, three = (START + timedelta(seconds=n) for n in (1, 2, 3))
    hold = []
    original = gateway.reports
    duplicate = []

    def reports():
        rows = list(original())
        if gateway.current == two and rows:
            hold.extend(rows)
            return iter(())
        if gateway.current == two and hold:
            return iter(())
        if hold:
            rows = hold[:]
            hold.clear()
            duplicate.extend(rows)
        elif gateway.current == three and duplicate:
            rows = duplicate[:]
            duplicate.clear()
        return iter(rows)

    gateway.reports = reports
    seen = []

    def clock(port, at):
        port.begin_clock(at)
        port.reconcile(at)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=at, at=at)
        if at >= three:
            seen.append(port.snapshot(at).fills)
        port.advance(until=at)
        port.reconcile(at)
        if at == one:
            port.submit(_one_order(), at=at)
            port.reconcile(at)
        port.step(at)

    def driver(port):
        clock(port, one)
        clock(port, two)
        # Delivery is made available before the third clock begins.
        gateway.current = three
        clock(port, three)
        clock(port, end)
        port.finish(end)

    engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert len(seen) == 2 and len(seen[0]) == len(seen[1]) == 1
    assert seen[0][0].timestamp == two
    assert seen[0][0].visible_at == seen[1][0].visible_at == three


@pytest.mark.parametrize("try_open", [False, True])
def test_previous_day_mark_remains_visible_but_cannot_authorize_new_risk(monkeypatch, try_open):
    other = OTHER
    day_two = START + timedelta(days=1)
    end = day_two + timedelta(seconds=1)
    engine, gateway = research_engine(monkeypatch, window_end=end)
    sent = START + timedelta(seconds=1)
    first_end = START + timedelta(seconds=2)
    seen = []
    original_step = engine.order_owner.step

    def observe_step(*, at, marks, window_end=False):
        if at == end:
            seen.append(engine.order_owner.view.risk_projection(at, symbols=(other,)))
        return original_step(at=at, marks=marks, window_end=window_end)

    engine.order_owner.step = observe_step

    def first_day(port):
        port.begin_clock(sent)
        port.reconcile(sent)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=sent, at=sent)
        port.advance(until=sent)
        port.reconcile(sent)
        port.submit(_one_order(), at=sent)
        port.reconcile(sent)
        port.step(sent)
        port.begin_clock(first_end)
        port.reconcile(first_end)
        port.update_mark(SYMBOL, 101, exact="101/1", source_time=first_end, at=first_end)
        port.advance(until=first_end)
        port.reconcile(first_end)
        port.step(first_end)

    first = engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100, other: 100},
        settlement_timestamp=first_end,
        margin_rates={SYMBOL: 0.1, other: 0.1},
        intraday_driver=first_day,
        intraday_start=START,
        intraday_symbols=(SYMBOL, other),
    )
    assert len(first.fills) == 1
    before = dict(engine._intraday_marks)
    assert other not in before

    def second_day(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(other, 102, exact="102/1", source_time=end, at=end)
        snapshot = port.snapshot(end)
        assert snapshot.account.marks[SYMBOL].price == 101
        assert snapshot.account.marks[SYMBOL].source_time == first_end
        assert snapshot.account.marks[other].source_time == end
        port.advance(until=end)
        port.reconcile(end)
        if try_open:
            port.submit(_one_order().model_copy(update={"order_id": "later", "as_of": end}), at=end)
        port.step(end)
        port.finish(end)

    kwargs = {
        "trading_date": day_two.date(),
        "events": [],
        "settlement_price": {SYMBOL: 100, other: 100},
        "settlement_timestamp": end,
        "margin_rates": {SYMBOL: 0.1, other: 0.1},
        "intraday_driver": second_day,
        "intraday_start": day_two,
        "intraday_symbols": (SYMBOL, other),
        "intraday_final_window": True,
    }
    if try_open:
        with pytest.raises(ValueError, match="current-day marks"):
            engine.replay_day(**kwargs)
        assert engine._intraday_marks == before and engine._date == START.date()
        assert not any(call[0] == "submit" and call[2] == end for call in gateway.calls)
    else:
        engine.replay_day(**kwargs)
        assert seen[0].marks[SYMBOL].source_time == first_end


@pytest.mark.parametrize("changed", ["account", "session"])
def test_carried_marks_cannot_cross_account_or_session(monkeypatch, changed):
    from joseph_mini.oms import BatchRiskMark

    engine, gateway = research_engine(monkeypatch)
    engine._intraday_marks = {SYMBOL: (BatchRiskMark(100, START), START)}
    engine._intraday_mark_identity = (
        "another-session" if changed == "session" else engine._session_counter.session_id,
        "another-account" if changed == "account" else "account",
    )
    end = START + timedelta(seconds=1)
    with pytest.raises(ValueError, match="different account or session"):
        engine.replay_day(
            trading_date=START.date(),
            events=[],
            settlement_price={SYMBOL: 100},
            settlement_timestamp=end,
            margin_rates={SYMBOL: 0.1},
            intraday_driver=lambda port: pytest.fail("driver must not run"),
            intraday_start=START,
            intraday_symbols=(SYMBOL,),
            intraday_final_window=True,
        )
    assert gateway.calls == []


def test_cancel_request_alone_does_not_publish_confirmed_cancellation(monkeypatch):
    from joseph_mini.oms import OrderOwnerAction

    engine, _ = research_engine(monkeypatch)
    end = START + timedelta(seconds=1)
    order = _one_order()

    def step(*, at, marks, window_end=False):
        return StepResult(
            actions=(
                OrderOwnerAction(
                    trading_date=at.date(),
                    timestamp=at,
                    order_id=order.order_id,
                    decision_id=None,
                    action="cancel",
                    reason="requested",
                    required_margin=None,
                    available_margin=None,
                ),
            )
        )

    engine.order_owner.step = step

    def driver(port):
        port.begin_clock(end)
        port.reconcile(end)
        port.update_mark(SYMBOL, 100, exact="100/1", source_time=end, at=end)
        port.advance(until=end)
        port.reconcile(end)
        port.submit(order, at=end)
        port.reconcile(end)
        port.step(end)
        port.finish(end)

    result = engine.replay_day(
        trading_date=START.date(),
        events=[],
        settlement_price={SYMBOL: 100},
        settlement_timestamp=end,
        margin_rates={SYMBOL: 0.1},
        intraday_driver=driver,
        intraday_start=START,
        intraday_symbols=(SYMBOL,),
        intraday_final_window=True,
    )
    assert [(order.status, order.terminal_at) for order in result.orders] == [("ACCEPTED", None)]


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_intraday_pause_never_publishes_after_failed_rollback(monkeypatch, tmp_path, failure):
    from joseph_mini.batch_tick_host import _Pause

    engine, _ = research_engine(monkeypatch)
    pause = _Pause()
    path = tmp_path / "cut"

    def failed_restore(state):
        raise failure("restore failure")

    def driver(port):
        port.begin_clock(START)
        port.reconcile(START)
        port.advance(until=START)
        port.reconcile(START)
        port.step(START)
        pause.body = {"state": "private-test-state"}
        raise pause

    engine.order_owner.restore = failed_restore
    with pytest.raises(_Pause) as caught:
        _run_one_intent(engine, driver)
    assert caught.value is pause and "private-test-state" not in repr(pause)
    with pytest.raises(failure, match="restore failure"):
        pause.publish(path)
    assert not path.exists() and engine._failed


def test_pause_keeps_strategy_data_out_of_clock_and_write_errors(tmp_path):
    import traceback

    from joseph_mini.batch_tick_host import _Pause

    pause = _Pause()
    pause.body = {"state": "private-test-state"}
    assert not pause.args
    with pytest.raises(FileNotFoundError) as error:
        pause.publish(tmp_path / "missing" / "checkpoint")
    assert "private-test-state" not in "".join(traceback.format_exception(error.value))
