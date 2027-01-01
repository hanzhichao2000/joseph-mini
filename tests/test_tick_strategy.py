from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime, timedelta

import pytest
from joseph_api.execution import PhysicalOrder

from joseph_mini.tick_strategy import (
    TickAccountFacts,
    TickDecisionContext,
    TickIntentValidator,
    TickObservation,
    TickOrderIntent,
    TickPosition,
)

AT = datetime(2025, 1, 2, 10, tzinfo=UTC)
A, B = "EX.A1", "EX.B1"


def context(at=AT, sequence=1, prefix=(), symbol=A):
    tick = TickObservation(symbol, at, at, at, at, sequence, b"visible")
    account = TickAccountFacts(at, 1000, (TickPosition(A, 1, 2, 0, 0),), ())
    return TickDecisionContext(at, tick, (*prefix, tick), account)


def intent(**updates):
    values = {
        "order_id": "one",
        "symbol": A,
        "side": "BUY",
        "offset": "OPEN",
        "type": "LIMIT",
        "quantity": 2,
        "price": 100,
        "as_of": AT,
    }
    values.update(updates)
    return TickOrderIntent(**values)


def validator(callback=lambda _: (), contracts=(A, B)):
    result = TickIntentValidator(callback, contracts=contracts)
    result.begin_day(date(2025, 1, 2))
    return result


def test_raw_intent_is_detached_and_only_staged():
    v = validator(lambda _: (intent(),))
    result = v.decide(context())
    assert isinstance(result[0], PhysicalOrder) and result[0].quantity == 2
    with pytest.raises(FrozenInstanceError):
        intent().quantity = 3
    assert not hasattr(context(), "submit")


@pytest.mark.parametrize(
    "field,value",
    [
        ("quantity", True),
        ("quantity", "2"),
        ("quantity", 0.5),
        ("quantity", 2**53 + 1),
        ("quantity", float("inf")),
        ("price", True),
        ("price", "100"),
        ("price", 0),
        ("price", float("nan")),
        ("as_of", "2025-01-02"),
        ("side", b"BUY"),
        ("offset", "CLOSE"),
    ],
)
def test_raw_values_are_strict(field, value):
    with pytest.raises(ValueError, match="invalid raw"):
        intent(**{field: value})


def test_bypassed_dataclass_validation_and_physical_orders_rejected():
    invalid = intent()
    object.__setattr__(invalid, "quantity", True)
    with pytest.raises(ValueError, match="invalid raw"):
        validator(lambda _: (invalid,)).decide(context())
    order = PhysicalOrder.model_validate(
        {
            "order_id": "x",
            "symbol": A,
            "side": "BUY",
            "offset": "OPEN",
            "type": "LIMIT",
            "quantity": 2,
            "price": 1,
            "as_of": AT,
        }
    )
    with pytest.raises(ValueError, match="raw tick order intents"):
        validator(lambda _: (order,)).decide(context())


def test_prefix_is_append_only_and_trading_day_is_host_advanced():
    v = validator()
    first = context()
    v.decide(first)
    later = context(AT + timedelta(seconds=1), 2, first.observations)
    v.decide(later)
    with pytest.raises(ValueError, match="prefix or clock"):
        v.decide(first)
    nextday = AT + timedelta(days=1)
    v.begin_day(date(2025, 1, 3))
    v.decide(context(nextday, 1))
    with pytest.raises(ValueError, match="trading days"):
        v.begin_day(date(2025, 1, 3))


def test_order_ids_stay_unique_across_trading_days():
    v = validator(lambda ctx: (intent(as_of=ctx.as_of),))
    v.decide(context())
    v.begin_day(date(2025, 1, 3))
    with pytest.raises(ValueError, match="unsupported"):
        v.decide(context(AT + timedelta(days=1)))


def test_unadmitted_account_contract_is_rejected_before_callback():
    view = context()
    view = replace(view, account=replace(view.account, positions=(TickPosition(B, 1, 0, 0, 0),)))
    with pytest.raises(ValueError, match="unadmitted"):
        validator(lambda _: pytest.fail("callback ran"), contracts=(A,)).decide(view)


def test_future_tick_perturbation_does_not_change_prefix():
    traces = []
    for payload in (b"a", b"b"):
        first = context()
        at = AT + timedelta(seconds=1)
        tick = TickObservation(B, at, at, at, at, 2, payload)
        later = TickDecisionContext(
            at, tick, (*first.observations, tick), TickAccountFacts(at, 1000, (), ())
        )
        trace = []
        v = validator(lambda ctx, trace=trace: trace.append(ctx.current.payload) or ())
        v.decide(first)
        v.decide(later)
        traces.append(trace[:1])
    assert traces[0] == traces[1]


def test_binding_reads_only_port_snapshot_before_group_advance():
    from types import SimpleNamespace

    from joseph_mini.batch import _TickDecisionBinding
    from joseph_mini.trading.intraday_driver import IntradayReplayPort, IntradayVisibleSnapshot

    visible = []
    booked = []

    def snapshot(at):
        return IntradayVisibleSnapshot(
            account=SimpleNamespace(
                cutoff=at,
                cash_balance=1000,
                legs=(),
                margin_basis="gross",
                account_id="demo",
                binding_generation=1,
                ledger_revision=0,
                valuation_revision=0,
                report_watermark=at,
                processed_fill_ids=(),
                economics={},
            ),
            fills=tuple(booked),
        )

    def advance(at):
        if not booked:
            booked.append(
                SimpleNamespace(
                    fill_id="f",
                    order_id="o",
                    symbol=A,
                    side="BUY",
                    offset="OPEN",
                    timestamp=at,
                    visible_at=at,
                    quantity=1,
                    price=100,
                    fee=1,
                )
            )

    port = IntradayReplayPort(
        start=AT,
        end=AT + timedelta(seconds=1),
        final_window=True,
        advance=advance,
        update_mark=lambda *args: None,
        reconcile=lambda _: None,
        submit=lambda *args: None,
        step=lambda _: None,
        finish=lambda _: None,
        snapshot=snapshot,
    )
    binding = _TickDecisionBinding(
        lambda ctx: visible.append(tuple(fill.fill_id for fill in ctx.account.fills)) or (),
        contracts=(A, B),
    )
    binding.begin_day(date(2025, 1, 2), port)
    port.begin_clock(AT)
    for seq, symbol in enumerate((A, B)):
        port.reconcile(AT)
        port.update_mark(symbol, 100, source_time=AT, at=AT)
        tick = TickObservation(symbol, AT, AT, AT, AT, seq, b"tick")
        binding.decide(SimpleNamespace(category="tick", clock=AT, payload=tick))
    assert visible == [(), ()]
    port.advance(until=AT)
    port.reconcile(AT)
    port.step(AT)
    later = AT + timedelta(seconds=1)
    port.begin_clock(later)
    port.reconcile(later)
    port.update_mark(A, 100, source_time=later, at=later)
    tick = TickObservation(A, later, later, later, later, 2, b"tick")
    binding.decide(SimpleNamespace(category="tick", clock=later, payload=tick))
    assert visible == [(), (), ("f",)]


def test_callback_cannot_mutate_recorded_observation():
    def corrupt(view):
        object.__setattr__(view.current, "payload", b"changed")
        return ()

    with pytest.raises(ValueError, match="modified its detached context"):
        validator(corrupt).decide(context())


@pytest.mark.parametrize("limit", [1, 2, 5, None])
def test_daily_history_limit_never_drops_a_callback_or_reuses_an_id(limit):
    seen = []

    def observe(ctx):
        seen.append([x.sequence for x in ctx.observations])
        return (intent(as_of=ctx.as_of),) if ctx.current.sequence == 0 else ()

    v = TickIntentValidator(observe, contracts=(A,), history_limit=limit)
    v.begin_day(AT.date())

    def feed(i, at):
        tick = TickObservation(A, at, at, at, at, i, b"tick")
        account = TickAccountFacts(at, 1000, (), ())
        return v.decide(TickDecisionContext(at, tick, v.observations_with(tick), account))

    for i in range(20):
        feed(i, AT + timedelta(milliseconds=i // 2))
        assert seen[-1] == list(range(max(0, i + 1 - (limit or 20)), i + 1))
    assert len(seen) == 20
    with pytest.raises(ValueError):
        feed(0, AT + timedelta(seconds=1))
    with pytest.raises(ValueError):
        feed(18, AT + timedelta(milliseconds=9))
    assert len(seen) == 20
    tomorrow = AT + timedelta(days=1)
    v.begin_day(tomorrow.date())
    with pytest.raises(ValueError, match="unsupported tick order"):
        feed(0, tomorrow)
    assert seen[-1] == [0]


@pytest.mark.parametrize("limit", [True, False, 0, -1, 1.0, "2"])
def test_invalid_history_limits(limit):
    with pytest.raises(ValueError, match="history limit"):
        TickIntentValidator(lambda _: (), contracts=(A,), history_limit=limit)


def test_single_observation_window_still_enforces_same_clock_order():
    v = TickIntentValidator(lambda _: (), contracts=(A,), history_limit=1)
    v.begin_day(AT.date())
    v.decide(context(sequence=2))
    with pytest.raises(ValueError, match="prefix or clock"):
        v.decide(context(sequence=1))
