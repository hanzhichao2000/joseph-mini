from contextlib import contextmanager
from datetime import datetime, timedelta
from threading import Thread

import pytest
from joseph_api.execution import ExecutionReport, OrderCommand
from test_batch_risk_projection import setup_view

from joseph_mini.oms import report_prefix_entry
from joseph_mini.trading.day_engine import _CountingSession

AT = datetime(2025, 1, 2, 10)


def command(order_id="order"):
    return OrderCommand(
        order_id=order_id,
        symbol="CFFEX.IF2502",
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
        as_of=AT,
    )


def report(report_id="report", kind="placed", order_id="order", **kwargs):
    return ExecutionReport(
        report_id=report_id,
        order_id=order_id,
        kind=kind,
        gateway_id="test",
        venue_clock=AT,
        **kwargs,
    )


class Gateway:
    def __init__(self):
        self.submitted = []
        self.cancelled = []
        self.pending = []

    def submit(self, item):
        self.submitted.append(item)

    def cancel(self, order_id):
        self.cancelled.append(order_id)

    def reports(self):
        pending, self.pending = self.pending, []
        yield from pending


class Owner:
    coherent_risk = True

    def __init__(self, session):
        self.session = session
        self.prefix = ()
        self.fills = ()
        self.allowed = True
        self.guard_calls = []

    def reconcile_reports(self, *, at, marks):
        raise NotImplementedError

    def report_progress(self):
        return self.prefix, self.fills

    @contextmanager
    def dispatch_guard(self, commands, *, at, linked_kwargs=None):
        self.guard_calls.append((commands, at, linked_kwargs))
        if not self.allowed:
            raise ValueError("changed risk")
        yield


def checked():
    gateway = Gateway()
    session = _CountingSession(gateway)
    owner = Owner(session)
    view, _ = setup_view()
    session.bind_risk(owner, view)
    session.acknowledge(())
    return gateway, session, owner, view


def test_capability_requires_explicit_selection_and_all_hooks():
    class Legacy:
        def reconcile_reports(self, *, at, marks):
            pass

        def report_progress(self):
            return None, ()

    gateway = Gateway()
    session = _CountingSession(gateway)
    view, _ = setup_view()
    legacy = Legacy()
    session.bind_risk(legacy, view)
    session.submit(command())
    assert len(gateway.submitted) == 1
    legacy.coherent_risk = True
    with pytest.raises(ValueError, match="incomplete"):
        session.bind_risk(legacy, view)
    with pytest.raises(ValueError, match="untracked"):
        session.bind_risk(Owner(session), view)


@pytest.mark.parametrize("account_id", [None, "", "  "])
def test_checked_binding_rejects_missing_account_identity(account_id):
    session = _CountingSession(Gateway())
    view, _ = setup_view()
    view._account_id = account_id
    with pytest.raises(ValueError, match="account identity"):
        session.bind_risk(Owner(session), view)


def test_report_prefix_is_ordered_and_duplicates_are_not_collapsed():
    gateway, session, owner, view = checked()
    row = report()
    gateway.pending = [row, row]
    assert list(session.reports()) == [row, row]
    assert view.risk_projection(AT).report_watermark is None
    with pytest.raises(ValueError, match="progress"):
        session.submit(command())
    owner.prefix = (report_prefix_entry(row), report_prefix_entry(row))
    session.acknowledge(())
    assert view.risk_projection(AT).report_watermark == owner.prefix
    session.submit(command())
    assert len(gateway.submitted) == 1


def test_delivered_fill_must_be_booked_and_acknowledged():
    gateway, session, owner, _ = checked()
    fill = report(kind="fill", price=100, quantity=1, fee=2, trading_day=AT.date())
    gateway.pending = [fill]
    list(session.reports())
    owner.prefix = (report_prefix_entry(fill),)
    owner.fills = (fill.report_id,)
    with pytest.raises(ValueError, match="fill identities"):
        session.acknowledge(())
    session.acknowledge((fill,))
    session.submit(command())
    assert len(gateway.submitted) == 1


def test_progress_and_fill_deduplication_survive_rebinding():
    gateway, session, owner, view = checked()
    fill = report(kind="fill", price=100, quantity=1, fee=2, trading_day=AT.date())
    gateway.pending = [fill]
    list(session.reports())
    owner.prefix = (report_prefix_entry(fill),)
    owner.fills = (fill.report_id,)
    session.acknowledge((fill,))
    old_generation = view.risk_projection(AT).binding_generation
    session.unbind_risk()
    with pytest.raises(ValueError, match="no longer active"):
        view.risk_projection(AT)
    new_view, _ = setup_view()
    session.bind_risk(owner, new_view)
    session.acknowledge(())
    assert new_view.risk_projection(AT).binding_generation != old_generation
    gateway.pending = [fill]
    list(session.reports())
    owner.prefix += (report_prefix_entry(fill),)
    session.acknowledge(())
    assert new_view.risk_projection(AT).processed_fill_ids == (fill.report_id,)


def test_checked_session_cannot_rebind_another_account():
    _, session, owner, _ = checked()
    session.unbind_risk()
    other, _ = setup_view()
    other._account_id = "different-account"
    with pytest.raises(ValueError, match="account identity"):
        session.bind_risk(owner, other)


def test_old_binding_authorization_cannot_send_after_rebinding():
    gateway, session, owner, view = checked()
    original = view.risk_projection(AT).binding_generation
    session.unbind_risk()
    replacement, _ = setup_view()
    session.bind_risk(owner, replacement)
    session.acknowledge(())

    @contextmanager
    def stale_guard(commands, *, at, linked_kwargs=None):
        if replacement.risk_projection(at).binding_generation != original:
            raise ValueError("stale binding authorization")
        yield

    owner.dispatch_guard = stale_guard
    with pytest.raises(ValueError, match="stale binding"):
        session.submit(command())
    assert gateway.submitted == []


def test_inactive_binding_cannot_release_or_cancel_an_unsent_order():
    gateway, session, _, view = checked()
    later = AT + timedelta(minutes=1)
    session.hold_until = later
    item = command()
    session.submit(item)
    session.hold_until = None
    session.unbind_risk()
    with pytest.raises(ValueError, match="inactive"):
        session.release(at=later)
    with pytest.raises(ValueError, match="unsent"):
        session.cancel(item.order_id)
    with pytest.raises(ValueError, match="inactive"):
        session.submit(command("other"))
    with pytest.raises(ValueError, match="no longer active"):
        view.risk_projection(AT)
    assert gateway.submitted == [] and gateway.cancelled == []


def test_conflicting_identity_and_late_fill_fail():
    gateway, session, owner, _ = checked()
    gateway.pending = [report(), report(kind="cancel")]
    with pytest.raises(ValueError, match="conflicting report"):
        list(session.reports())
    owner.prefix = (report_prefix_entry(report()),)
    with pytest.raises(ValueError, match="session has failed"):
        session.acknowledge(())
    with pytest.raises(ValueError, match="session has failed"):
        session.submit(command())
    session.unbind_risk()
    new_view, _ = setup_view()
    with pytest.raises(ValueError, match="session has failed"):
        session.bind_risk(owner, new_view)
    gateway, session, _, _ = checked()
    gateway.pending = [
        report(kind="cancel"),
        report("new", kind="fill", price=100, quantity=1, fee=0, trading_day=AT.date()),
    ]
    with pytest.raises(ValueError, match="terminal cancellation"):
        list(session.reports())


@pytest.mark.parametrize("path", ["due", "release", "cancel"])
def test_held_commands_never_bypass_actual_send_guard(path):
    gateway, session, owner, _ = checked()
    later = AT + timedelta(minutes=1)
    session.hold_until = later
    item = command()
    session.submit(item)
    session.hold_until = None
    owner.allowed = False
    with pytest.raises(ValueError):
        if path == "due":
            assert session.due(later) == [item]
            session.hand_over(item, at=later)
        elif path == "release":
            session.release(at=later)
        else:
            session.cancel(item.order_id)
    assert gateway.submitted == [] and gateway.cancelled == []
    assert session._held == [(later, item)]
    if path != "cancel":
        assert owner.guard_calls[-1][1] == later


def test_held_order_cannot_be_sent_before_its_release_time():
    gateway, session, _, _ = checked()
    later = AT + timedelta(minutes=1)
    session.hold_until = later
    item = command()
    session.submit(item)
    session.hold_until = None
    with pytest.raises(ValueError, match="not due"):
        session.hand_over(item, at=AT)
    with pytest.raises(ValueError, match="not due"):
        session.release(at=AT)
    assert gateway.submitted == []
    assert session._held == [(later, item)]


def test_protective_cancel_and_no_reentrant_or_cross_thread_send():
    gateway, session, _owner, _ = checked()
    with pytest.raises(ValueError, match="unknown order"):
        session.cancel("unknown")
    session.submit(command("already-sent"))
    gateway.submitted.clear()
    session.cancel("already-sent")
    assert gateway.cancelled == ["already-sent"]
    failures = []

    def other_thread():
        try:
            session.submit(command())
        except ValueError as exc:
            failures.append(str(exc))

    worker = Thread(target=other_thread)
    worker.start()
    worker.join()
    assert failures and gateway.submitted == []
    gateway, session, _, _ = checked()
    session._reconciling = True
    with pytest.raises(ValueError, match="reconciliation"):
        session.submit(command())
    assert gateway.submitted == []


def test_checked_projection_rejects_cross_thread_reads():
    _, _, _, view = checked()
    failures = []

    def other_thread():
        try:
            view.risk_projection(AT)
        except ValueError as exc:
            failures.append(str(exc))

    worker = Thread(target=other_thread)
    worker.start()
    worker.join()
    assert failures == ["cross-thread account projection"]


@pytest.mark.parametrize("path", ["due", "release", "cancel"])
def test_changed_economics_never_send_held_order(path):
    gateway, session, owner, view = checked()
    later = AT + timedelta(minutes=1)
    original = view.risk_projection(later).valuation_revision

    @contextmanager
    def guard(commands, *, at, linked_kwargs=None):
        if view.risk_projection(at).valuation_revision != original:
            raise ValueError("valuation changed")
        yield

    owner.dispatch_guard = guard
    session.hold_until = later
    item = command()
    session.submit(item)
    session.hold_until = None
    view._context.cost_inputs.fixed_per_lot = 5
    with pytest.raises(ValueError):
        if path == "due":
            session.hand_over(session.due(later)[0], at=later)
        elif path == "release":
            session.release(at=later)
        else:
            session.cancel(item.order_id)
    assert gateway.submitted == [] and gateway.cancelled == []
    assert session._held == [(later, item)]


def test_newly_delivered_report_blocks_held_send_until_booked():
    gateway, session, owner, _ = checked()
    later = AT + timedelta(minutes=1)
    session.hold_until = later
    item = command()
    session.submit(item)
    session.hold_until = None
    row = report()
    gateway.pending = [row]
    list(session.reports())
    with pytest.raises(ValueError, match="progress"):
        session.hand_over(session.due(later)[0], at=later)
    assert gateway.submitted == []
    owner.prefix = (report_prefix_entry(row),)
    with pytest.raises(ValueError, match="session has failed"):
        session.acknowledge(())
    with pytest.raises(ValueError, match="session has failed"):
        session.hand_over(session.due(later)[0], at=later)
    assert gateway.submitted == []


@pytest.mark.parametrize("field", ["_account_id", "_binding_generation"])
def test_guard_refuses_wrong_account_and_binding_generation(field):
    gateway, session, owner, view = checked()
    expected = view.risk_projection(AT)

    @contextmanager
    def guard(commands, *, at, linked_kwargs=None):
        current = view.risk_projection(at)
        if (current.account_id, current.binding_generation) != (
            expected.account_id,
            expected.binding_generation,
        ):
            raise ValueError("binding mismatch")
        yield

    owner.dispatch_guard = guard
    setattr(view, field, "different")
    with pytest.raises(ValueError, match="binding mismatch"):
        session.submit(command())
    assert gateway.submitted == []


def test_send_failure_cannot_be_retried_implicitly():
    gateway, session, _, _ = checked()

    def ambiguous_send(item):
        gateway.submitted.append(item)
        raise RuntimeError("uncertain gateway result")

    gateway.submit = ambiguous_send
    with pytest.raises(RuntimeError, match="uncertain"):
        session.submit(command())
    with pytest.raises(ValueError, match="session has failed"):
        session.submit(command())
    assert len(gateway.submitted) == 1
    session.cancel("order")
    assert gateway.cancelled == ["order"]


def test_guard_cannot_suppress_ambiguous_send_failure():
    gateway, session, owner, _ = checked()

    @contextmanager
    def suppress(commands, *, at, linked_kwargs=None):
        try:
            yield
        except TimeoutError:
            pass

    def ambiguous_send(item):
        gateway.submitted.append(item)
        raise TimeoutError("uncertain gateway result")

    owner.dispatch_guard = suppress
    gateway.submit = ambiguous_send
    with pytest.raises(ValueError, match="session has failed"):
        session.submit(command())
    with pytest.raises(ValueError, match="session has failed"):
        session.submit(command())
    assert len(gateway.submitted) == 1


def test_cancel_callback_cannot_send_a_new_order():
    gateway, session, _, _ = checked()
    session.submit(command())

    def reentrant_cancel(order_id):
        try:
            session.submit(command("nested"))
        except ValueError:
            pass
        gateway.cancelled.append(order_id)

    gateway.cancel = reentrant_cancel
    with pytest.raises(ValueError, match="reentrant"):
        session.cancel("order")
    assert [item.order_id for item in gateway.submitted] == ["order"]
    with pytest.raises(ValueError, match="session has failed"):
        session.submit(command("after"))


def test_unknown_and_ambiguous_cancellations_are_not_retried():
    gateway, session, _, _ = checked()
    session.submit(command())

    def ambiguous_cancel(order_id):
        gateway.cancelled.append(order_id)
        raise RuntimeError("uncertain cancel")

    gateway.cancel = ambiguous_cancel
    with pytest.raises(RuntimeError, match="uncertain"):
        session.cancel("order")
    with pytest.raises(ValueError, match="outcome is unknown"):
        session.cancel("order")
    with pytest.raises(ValueError, match="session has failed"):
        session.submit(command("new"))
    assert gateway.cancelled == ["order"]


def test_reentrant_gateway_callback_fails_even_if_gateway_swallows_error():
    gateway, session, _, _ = checked()

    def reentrant_send(item):
        with pytest.raises(ValueError, match="reentrant"):
            session.cancel("other")
        gateway.submitted.append(item)

    gateway.submit = reentrant_send
    with pytest.raises(ValueError, match="session has failed"):
        session.submit(command())
    assert gateway.cancelled == []
    with pytest.raises(ValueError, match="session has failed"):
        session.submit(command())


@pytest.mark.parametrize("finalize", [False, True])
def test_external_owner_reconciles_and_books_one_fill_once(finalize):
    from cost_stub import Costs
    from gateway_stub import bar_session
    from test_batch_next_open import engine_bar

    from joseph_mini.oms import AdmissionResult, OrderPlacement, StepResult
    from joseph_mini.trading.day_engine import replay_day
    from joseph_mini.trading.models import Order

    class ExternalOwner(Owner):
        def __init__(self, session):
            super().__init__(session)
            self.orders = {}
            self.view = None
            self.steps = []
            self.windows = []

        def bind_batch_account(self, view):
            self.view = view

        def observe_bar(self, bar):
            pass

        def unbind_batch_account(self):
            self.view = None

        def submit_physical(self, item, *, marks, at):
            self.orders[item.order_id] = (item.symbol, item.side, item.offset)
            self.session.submit(item.as_command())
            return AdmissionResult((item,), ())

        def describe_order(self, order_id):
            return self.orders.get(order_id)

        def reconcile_reports(self, *, at, marks):
            fills = []
            placements = []
            for row in self.session.reports():
                self.prefix += (report_prefix_entry(row),)
                if row.kind == "placed":
                    placements.append(OrderPlacement(row.order_id, row.venue_clock))
                if row.kind == "fill" and row.report_id not in self.fills:
                    self.fills += (row.report_id,)
                    fills.append(row)
            return StepResult(fills=tuple(fills), placed=tuple(placements))

        def step(self, *, at, marks, window_end=False):
            self.steps.append(at)
            self.windows.append(window_end)
            return StepResult()

        @contextmanager
        def dispatch_guard(self, commands, *, at, linked_kwargs=None):
            projection = self.view.risk_projection(at, symbols=(commands[0].symbol,))
            assert projection.report_watermark == self.prefix
            assert projection.processed_fill_ids == tuple(sorted(self.fills))
            yield

    symbol = "CFFEX.IF2502"
    costs = Costs(multiplier=1, fixed_per_lot=2)
    gateway, feed = bar_session(cost_inputs=costs)
    session = _CountingSession(gateway)
    owner = ExternalOwner(session)
    bar = engine_bar(2, "15:00" if finalize else "10:00", symbol)
    order = Order(
        order_id="one",
        timestamp=bar.timestamp,
        symbol=symbol,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
    )
    result = replay_day(
        trading_date=bar.trading_date,
        events=[(order, bar)],
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=costs,
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={symbol: 0.1},
        _gateway=session,
        _feed=feed,
        _owner=owner,
        _gateway_trusted=True,
        _account_id="account",
        _finalize=finalize,
    )
    assert len(result.fills) == 1
    assert result.fills[0].fee == 2
    assert len(owner.fills) == 1
    assert owner.steps.count(bar.timestamp) == 1
    assert owner.windows.count(True) == int(finalize)


def test_external_owner_increase_and_duplicate_fill_never_double_fee():
    from cost_stub import Costs
    from gateway_stub import bar_session
    from test_batch_next_open import engine_bar

    from joseph_mini.oms import AdmissionResult, StepResult
    from joseph_mini.trading.day_engine import replay_day
    from joseph_mini.trading.models import Order

    class DuplicateGateway:
        def __init__(self, inner):
            self.inner = inner

        def reports(self):
            for item in self.inner.reports():
                yield item
                if item.kind == "fill":
                    yield item

        def __getattr__(self, name):
            return getattr(self.inner, name)

    class ExternalOwner(Owner):
        def __init__(self, session):
            super().__init__(session)
            self.orders = {}
            self.views = []

        def bind_batch_account(self, view):
            self.view = view

        def unbind_batch_account(self):
            pass

        def submit_physical(self, item, *, marks, at):
            self.orders[item.order_id] = (item.symbol, item.side, item.offset)
            self.session.submit(item.as_command())
            return AdmissionResult((item,), ())

        def describe_order(self, order_id):
            return self.orders.get(order_id)

        def reconcile_reports(self, *, at, marks):
            fills = []
            for item in self.session.reports():
                self.prefix += (report_prefix_entry(item),)
                if item.kind == "fill" and item.report_id not in self.fills:
                    self.fills += (item.report_id,)
                    fills.append(item)
            return StepResult(fills=tuple(fills))

        def step(self, *, at, marks, window_end=False):
            return StepResult()

        @contextmanager
        def dispatch_guard(self, commands, *, at, linked_kwargs=None):
            self.views.append(self.view.risk_projection(at, symbols=(commands[0].symbol,)))
            yield

    symbol = "CFFEX.IF2502"
    costs = Costs(multiplier=1, fixed_per_lot=2)
    gateway, feed = bar_session(cost_inputs=costs)
    session = _CountingSession(DuplicateGateway(gateway))
    owner = ExternalOwner(session)
    bars = [engine_bar(2, "10:00", symbol), engine_bar(2, "11:00", symbol)]
    events = [
        (
            Order(
                order_id=f"order-{index}",
                timestamp=bar.timestamp,
                symbol=symbol,
                side="BUY",
                offset="OPEN",
                type="MARKET",
                quantity=1,
            ),
            bar,
        )
        for index, bar in enumerate(bars)
    ]
    result = replay_day(
        trading_date=bars[0].trading_date,
        events=events,
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=costs,
        settlement_price=100,
        settlement_timestamp=datetime(2025, 1, 2, 15),
        margin_rates={symbol: 0.1},
        _gateway=session,
        _feed=feed,
        _owner=owner,
        _gateway_trusted=True,
        _account_id="account",
    )
    assert len(result.fills) == 2
    assert sum(fill.fee for fill in result.fills) == 4
    assert len(owner.fills) == 2
    assert len(owner.views) == 2
    assert owner.views[0].legs == ()
    assert owner.views[1].legs[0].quantity == 1
    assert len(owner.views[1].processed_fill_ids) == 1


def test_swallowed_conflicting_final_fill_stops_and_restore_cannot_resume(monkeypatch):
    from cost_stub import Costs
    from gateway_stub import bar_session
    from test_batch_next_open import engine_bar

    from joseph_mini.oms import AdmissionResult, StepResult
    from joseph_mini.trading import day_engine
    from joseph_mini.trading.models import Order

    class ConflictingGateway:
        def __init__(self, inner):
            self.inner = inner

        def reports(self):
            for item in self.inner.reports():
                yield item
                if item.kind == "fill":
                    yield item.model_copy(update={"fee": 99.0})

        def __getattr__(self, name):
            return getattr(self.inner, name)

    class CatchingOwner(Owner):
        def __init__(self, session):
            super().__init__(session)
            self.orders = {}
            self.restored = False

        def checkpoint(self):
            return None

        def restore(self, checkpoint):
            self.restored = True

        def has_open_order(self, symbol):
            return False

        def bind_batch_account(self, view):
            self.view = view

        def unbind_batch_account(self):
            pass

        def submit_physical(self, item, *, marks, at):
            self.orders[item.order_id] = (item.symbol, item.side, item.offset)
            self.session.submit(item.as_command())
            return AdmissionResult((item,), ())

        def describe_order(self, order_id):
            return self.orders.get(order_id)

        def reconcile_reports(self, *, at, marks):
            fills = []
            try:
                for item in self.session.reports():
                    self.prefix += (report_prefix_entry(item),)
                    if item.kind == "fill":
                        self.fills += (item.report_id,)
                        fills.append(item)
            except ValueError:
                pass
            return StepResult(fills=tuple(fills))

        def step(self, *, at, marks, window_end=False):
            return StepResult()

    monkeypatch.setattr(
        day_engine, "open_order_owner", lambda name, *, session, planner: CatchingOwner(session)
    )
    symbol = "CFFEX.IF2502"
    costs = Costs(multiplier=1, fixed_per_lot=2)
    gateway, feed = bar_session(cost_inputs=costs)
    engine = day_engine.TradingDayEngine(
        initial_capital=1000,
        multiplier=1,
        margin_rate=0.1,
        cost_inputs=costs,
        gateway=ConflictingGateway(gateway),
        feed=feed,
        route=False,
        account_id="account",
    )
    bar = engine_bar(2, "15:00", symbol)
    order = Order(
        order_id="one",
        timestamp=bar.timestamp,
        symbol=symbol,
        side="BUY",
        offset="OPEN",
        type="MARKET",
        quantity=1,
    )
    kwargs = {
        "trading_date": bar.trading_date,
        "events": [(order, bar)],
        "settlement_price": 100,
        "settlement_timestamp": bar.timestamp,
        "margin_rates": {symbol: 0.1},
    }
    with pytest.raises(ValueError, match="session has failed"):
        engine.replay_day(**kwargs)
    assert engine.order_owner.restored
    with pytest.raises(ValueError, match="failed"):
        engine.replay_day(**kwargs)
