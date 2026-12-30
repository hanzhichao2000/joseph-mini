"""Synthetic frozen-cost and checked session factory contract."""

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta

import pytest
from joseph_dal.execution_costs import CostRecord

from joseph_mini.batch_tick_costs import (
    CheckedTickSessionFactory,
    FrozenTickCosts,
    tick_cost_revision,
)

START = datetime(2026, 1, 2, 10, tzinfo=UTC)
END = START + timedelta(days=1, seconds=1)
A, B = "CFFEX.IF2502", "CFFEX.IH2502"
PIN = "006b93eb6a443cfd812a0cc2a800777ecffbc273aaa82896f8d5fb9d84c6fce7"
COVERAGE = frozenset((s, d) for s in (A, B) for d in (START.date(), END.date()))


def records():
    return [
        CostRecord(s, d, START - timedelta(seconds=1), 0, 2, 10, 0, 0, 2, 2)
        for s in (A, B)
        for d in (START.date(), END.date())
    ]


def costs(*, rows=None, pin=PIN, coverage=COVERAGE):
    return FrozenTickCosts(
        expected_revision=pin,
        window_start=START,
        window_end=END,
        records=records() if rows is None else rows,
        coverage=coverage,
    )


def test_independent_pin_frozen_table_and_inclusive_window():
    rows = records()
    assert tick_cost_revision(START, END, rows, COVERAGE) == PIN
    frozen = costs(rows=rows)
    rows.clear()
    assert frozen.revision == PIN and frozen.coverage == COVERAGE
    assert frozen.cost(A, START.date(), START).fixed_per_lot == 2
    assert frozen.cost(B, END.date(), END).close_today_fixed_per_lot == 2
    with pytest.raises(FrozenInstanceError):
        frozen.revision = "changed"
    with pytest.raises(TypeError):
        frozen._records[(A, START.date())] = records()[0]
    with pytest.raises(FrozenInstanceError):
        frozen.cost(A, START.date(), START).rate = 1
    for at in (
        START - timedelta(microseconds=1),
        END + timedelta(microseconds=1),
        START.replace(tzinfo=None),
    ):
        with pytest.raises(ValueError, match="outside"):
            frozen.cost(A, START.date(), at)
    with pytest.raises(ValueError, match="coverage"):
        frozen.cost("missing", START.date(), START)


@pytest.mark.parametrize(
    "field,value",
    [
        ("rate", None),
        ("close_rate", None),
        ("close_today_rate", 0.1),
        ("fixed_per_lot", 2.001),
        ("close_fixed_per_lot", None),
        ("close_today_fixed_per_lot", -1),
        ("multiplier", float("inf")),
        ("known_at", START + timedelta(microseconds=1)),
        ("known_at", START.replace(tzinfo=None)),
    ],
)
def test_bad_costs_fail_before_pin_use(field, value):
    rows = records()
    rows[0] = replace(rows[0], **{field: value})
    with pytest.raises(ValueError):
        costs(rows=rows)


def test_cost_coverage_version_and_cross_day_change_rejected():
    with pytest.raises(ValueError, match="revision"):
        costs(pin="0" * 64)
    with pytest.raises(ValueError, match="coverage"):
        costs(rows=records()[:-1])
    rows = records()
    rows[1] = replace(rows[1], fixed_per_lot=3)
    with pytest.raises(ValueError, match="constant"):
        costs(rows=rows)
    with pytest.raises(ValueError, match="duplicate"):
        costs(rows=[*records(), records()[0]])


def test_factory_binds_same_cost_instance_and_is_single_use(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_window import admit, calendar

    admitted = admit()
    trading_day_at = calendar
    queue = admitted.schedule()
    frozen = costs()
    calls = []

    class Plugin:
        gateway_id = "example"

        def submit_checked(self, command, *, submitted_at):
            pass

        def cancel_checked(self, order_id, *, reason, cancelled_at):
            pass

        def activation_at(self, order_id):
            return None

        def match_group(self, group, *, eligible):
            pass

        def drain_reports(self):
            return iter(())

    def gateway_factory(**kwargs):
        calls.append(kwargs)
        return Plugin()

    gateway_factory.checked_tick_v1 = True
    monkeypatch.setattr(checked, "discover_gateways", lambda: {"example": gateway_factory})
    config = checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", START, END)
    factory = CheckedTickSessionFactory(
        gateway="example",
        config=config,
        source_factory=admitted,
        cost_inputs=frozen,
        symbols=(A, B),
        trading_day_at=trading_day_at,
    )
    assert factory.cost_inputs is frozen and factory.gateway_id == "example"
    with pytest.raises(AttributeError):
        factory.gateway_id = "different"
    with pytest.raises(AttributeError):
        factory._gateway = "different"
    with pytest.raises(AttributeError):
        factory.cost_inputs = costs()
    with pytest.raises(AttributeError):
        factory._costs = costs()
    session = factory()
    assert calls[0]["cost_inputs"] is frozen and calls[0]["symbols"] == (A, B)
    with pytest.raises(ValueError, match="already been used"):
        factory()
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()
    with pytest.raises(ValueError, match="has failed"):
        session.advance(until=START)


def test_factory_rejects_reusing_reserved_source_before_gateway_construction(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_window import admit, calendar

    admitted = admit()
    trading_day_at = calendar
    queue = admitted.schedule()
    frozen = costs()
    config = checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", START, END)
    args = {
        "gateway": "example",
        "config": config,
        "source_factory": admitted,
        "cost_inputs": frozen,
        "symbols": (A, B),
        "trading_day_at": trading_day_at,
    }
    CheckedTickSessionFactory(**args)
    with pytest.raises(ValueError, match="not fresh"):
        CheckedTickSessionFactory(**args)
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()


def test_unavailable_gateway_fails_without_opening_source_and_invalidates_input(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_window import admit, calendar

    admitted = admit()
    trading_day_at = calendar
    queue = admitted.schedule()
    monkeypatch.setattr(checked, "discover_gateways", dict)
    config = checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", START, END)
    factory = CheckedTickSessionFactory(
        gateway="missing",
        config=config,
        source_factory=admitted,
        cost_inputs=costs(),
        symbols=(A, B),
        trading_day_at=trading_day_at,
    )
    with pytest.raises(checked.GatewayError, match="unknown gateway"):
        factory()
    with pytest.raises(ValueError, match="has failed"):
        admitted()
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()
    with pytest.raises(ValueError, match="already been used"):
        factory()


def test_cost_validation_and_pin_ignore_decimal_context():
    from decimal import Decimal, localcontext

    rows = records()
    with localcontext() as context:
        context.prec = 3
        assert tick_cost_revision(START, END, rows, COVERAGE) == PIN
        frozen = costs(rows=rows)
        assert frozen.cost(A, START.date(), START).fixed_per_lot == 2
        changed = [
            replace(
                row, fixed_per_lot=2.001, close_fixed_per_lot=2.001, close_today_fixed_per_lot=2.001
            )
            for row in rows
        ]
        with pytest.raises(ValueError, match="whole cents"):
            costs(rows=changed)
        with pytest.raises(ValueError, match="whole cents"):
            tick_cost_revision(START, END, changed, COVERAGE)

    exact = Decimal("90071992547409.93")
    for field in ("fixed_per_lot", "multiplier"):
        changed = [replace(row, **{field: exact}) for row in rows]
        with pytest.raises(ValueError, match="represented"):
            costs(rows=changed)


def test_equivalent_decimal_spellings_have_one_context_free_revision():
    from decimal import Decimal, localcontext

    rows = [
        replace(row, fixed_per_lot=Decimal("2.00"), multiplier=Decimal("10.000"))
        for row in records()
    ]
    with localcontext() as context:
        context.prec = 2
        assert tick_cost_revision(START, END, rows, COVERAGE) == PIN


def test_reserved_source_cannot_be_opened_directly_or_used_after_capture(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_window import admit, calendar

    admitted = admit()
    trading_day_at = calendar
    queue = admitted.schedule()
    calls = []
    monkeypatch.setattr(checked, "discover_gateways", lambda: calls.append("gateway") or {})
    factory = CheckedTickSessionFactory(
        gateway="example",
        config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", START, END),
        source_factory=admitted,
        cost_inputs=costs(),
        symbols=(A, B),
        trading_day_at=trading_day_at,
    )
    with pytest.raises(ValueError, match="unreserved"):
        admitted()
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()
    with pytest.raises(ValueError, match="has failed"):
        factory()
    assert calls == []


def test_source_opened_before_factory_is_rejected_and_revoked():
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_window import admit, calendar

    admitted = admit()
    trading_day_at = calendar
    queue = admitted.schedule()
    cursor = admitted()
    with pytest.raises(ValueError, match="not fresh"):
        CheckedTickSessionFactory(
            gateway="example",
            config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", START, END),
            source_factory=admitted,
            cost_inputs=costs(),
            symbols=(A, B),
            trading_day_at=trading_day_at,
        )
    with pytest.raises(ValueError, match="has failed"):
        cursor.next_group(until=START)
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()


def test_reserved_factory_and_direct_open_are_atomic(monkeypatch):
    from threading import Barrier, Thread

    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_window import admit, calendar

    class Plugin:
        gateway_id = "example"
        checked_tick_v1 = True

        def __init__(self, **kwargs):
            pass

        def submit_checked(self, command, *, submitted_at):
            pass

        def cancel_checked(self, order_id, *, reason, cancelled_at):
            pass

        def activation_at(self, order_id):
            return None

        def match_group(self, group, *, eligible):
            pass

        def drain_reports(self):
            return iter(())

    monkeypatch.setattr(checked, "discover_gateways", lambda: {"example": Plugin})
    admitted = admit()
    trading_day_at = calendar
    queue = admitted.schedule()
    factory = CheckedTickSessionFactory(
        gateway="example",
        config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", START, END),
        source_factory=admitted,
        cost_inputs=costs(),
        symbols=(A, B),
        trading_day_at=trading_day_at,
    )
    barrier = Barrier(2)
    results = []

    def run(label, callback):
        barrier.wait()
        try:
            results.append((label, callback()))
        except ValueError:
            results.append((label, "refused"))

    first = Thread(target=run, args=("direct", admitted))
    second = Thread(target=run, args=("factory", factory))
    first.start()
    second.start()
    first.join(timeout=2)
    second.join(timeout=2)
    assert not first.is_alive() and not second.is_alive()
    assert next(value for label, value in results if label == "direct") == "refused"
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()


def test_factory_refuses_uncovered_source_before_gateway_and_invalidates_queue(monkeypatch):
    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_memory import Source, encode, identity, trading_day_at

    from joseph_mini.batch_tick_memory import admit_tick_memory

    admitted = admit_tick_memory(identity(), Source(), encode=encode, trading_day_at=trading_day_at)
    queue = admitted.schedule()
    calls = []
    monkeypatch.setattr(checked, "discover_gateways", lambda: calls.append("gateway") or {})
    with pytest.raises(ValueError, match="coverage or window"):
        CheckedTickSessionFactory(
            gateway="example",
            config=checked.CheckedConfig("tick", "next_fresh_tick", "microsecond", START, END),
            source_factory=admitted,
            cost_inputs=costs(),
            symbols=(A, B),
            trading_day_at=trading_day_at,
        )
    assert calls == []
    with pytest.raises(ValueError, match="has failed"):
        queue.peek()


def test_factory_rejects_equal_instants_with_different_window_timezone():
    from datetime import timedelta, timezone

    checked = pytest.importorskip("joseph_trading_gw.checked")
    from test_batch_tick_window import admit, calendar

    admitted = admit()
    admitted.schedule()
    offset = timezone(timedelta(hours=8))
    config = checked.CheckedConfig(
        "tick",
        "next_fresh_tick",
        "microsecond",
        START.astimezone(offset),
        END.astimezone(offset),
    )
    with pytest.raises(ValueError, match="configuration"):
        CheckedTickSessionFactory(
            gateway="example",
            config=config,
            source_factory=admitted,
            cost_inputs=costs(),
            symbols=(A, B),
            trading_day_at=calendar,
        )
    assert not admitted._opened
