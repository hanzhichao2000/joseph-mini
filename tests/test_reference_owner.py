from pathlib import Path

import pytest

from joseph_mini.oms import OrderOwnerError, discover_order_owners, open_order_owner
from joseph_mini.oms.guards import owner_plugin_import_violations
from joseph_mini.oms.protocols import OrderOwner
from joseph_mini.oms.vectors import _RecordingSession, run_owner_vectors


def make_ref_owner(*, session, planner, policy):
    return open_order_owner("mini-reference", session=session, planner=planner, policy=policy)


def test_entry_point_discovery():
    assert "mini-reference" in discover_order_owners()
    owner = open_order_owner("mini-reference", session=_RecordingSession())
    from joseph_mini.trading.reference_owner import MiniReferenceOrderOwner

    assert isinstance(owner, MiniReferenceOrderOwner)
    assert isinstance(owner, OrderOwner)
    assert owner.features == ("bar",)
    assert owner.admitted_gateways == ("NaiveBarGateway",)


def test_baseline_vectors():
    results = run_owner_vectors("baseline", make_ref_owner)
    assert len(results) == 12
    assert not any(result.skipped_unsupported for result in results)


def test_extension_vectors_refuse_unsupported():
    results = run_owner_vectors("extensions", make_ref_owner, require_extensions=False)
    assert any(result.skipped_unsupported for result in results)
    with pytest.raises(OrderOwnerError):
        run_owner_vectors("extensions", make_ref_owner, require_extensions=True)


def test_owner_import_guard_detects_mutations():
    path = Path(__file__).parents[1] / "src/joseph_mini/trading/reference_owner.py"
    text = path.read_text()
    assert not owner_plugin_import_violations(text, "joseph_mini.trading")
    for mutation in (
        "import joseph_exec_immediate",
        "import joseph_trading_gw_bar",
        'importlib.import_module("joseph_exec_immediate")',
    ):
        assert owner_plugin_import_violations(text + "\n" + mutation, "joseph_mini.trading")


def test_checkpoint_restore_isolates_subsequent_mutations():
    from datetime import datetime

    from joseph_api.execution import PhysicalOrder

    at = datetime.fromisoformat("2025-01-01T09:00:00")
    session = _RecordingSession()
    owner = make_ref_owner(session=session, planner=None, policy={})
    order = PhysicalOrder.model_validate(
        {
            "order_id": "physical-1",
            "symbol": "IF2506",
            "side": "BUY",
            "offset": "OPEN",
            "type": "MARKET",
            "quantity": 1,
            "timing": "next_open",
            "as_of": at,
        }
    )
    empty = owner.checkpoint()
    assert owner.submit_physical(order, marks={"IF2506": 100}, at=at).admitted
    admitted = owner.checkpoint()
    assert owner.has_open_order("IF2506")
    owner.restore(empty)
    assert not owner.has_open_order("IF2506")
    owner.restore(admitted)
    assert owner.has_open_order("IF2506")
    owner.cancel_order("physical-1", reason="test", at=at)
    owner.restore(admitted)
    owner.cancel_order("physical-1", reason="test again", at=at)
    assert len(session.cancelled) == 2


def _orders(at):
    from joseph_api.execution import LogicalOrder, PhysicalOrder

    fields = {
        "symbol": "IF2506",
        "side": "BUY",
        "offset": "OPEN",
        "type": "MARKET",
        "quantity": 2,
        "timing": "next_open",
        "as_of": at,
    }
    logical = LogicalOrder.model_validate(
        {**fields, "order_id": "logical", "decision_id": "decision", "leg": 0}
    )
    physical = PhysicalOrder.model_validate(
        {**fields, "order_id": "physical", "logical_order_id": "logical"}
    )
    return logical, physical


def _report(at, report_id, order_id, kind, **kwargs):
    from joseph_api.execution import ExecutionReport

    return ExecutionReport.model_validate(
        {
            "report_id": report_id,
            "order_id": order_id,
            "kind": kind,
            "gateway_id": "NaiveBarGateway",
            "venue_clock": at,
            **kwargs,
        }
    )


@pytest.mark.parametrize(
    ("placed", "kind", "expected"),
    [(False, "reject", "REJECTED"), (True, "reject", "REJECTED"), (True, "cancel", "CANCELLED")],
)
def test_gateway_terminal_status_and_reason(placed, kind, expected):
    from datetime import datetime

    at = datetime.fromisoformat("2025-01-01T09:00:00")
    session = _RecordingSession()
    owner = make_ref_owner(session=session, planner=None, policy={})
    logical, physical = _orders(at)
    owner.submit_logical(logical, marks={}, at=at)
    owner.submit_physical(physical, marks={}, at=at)
    reports = [_report(at, "placed", "physical", "placed")] if placed else []
    reports.append(_report(at, "terminal", "physical", kind, reason="venue reason"))
    session.batches.append(reports)
    owner.step(at=at, marks={})
    summary = owner.logical_status("logical")
    assert summary.status == expected
    assert summary.terminal_reason == "venue reason"


def test_failed_report_batch_rolls_back_and_fill_can_be_replayed():
    from datetime import datetime

    at = datetime.fromisoformat("2025-01-01T09:00:00")
    session = _RecordingSession()
    owner = make_ref_owner(session=session, planner=None, policy={})
    logical, physical = _orders(at)
    owner.submit_logical(logical, marks={}, at=at)
    owner.submit_physical(physical, marks={}, at=at)
    before = owner.snapshot()
    status = owner.logical_status("logical")
    fill = _report(at, "fill", "physical", "fill", quantity=1, price=100, trading_day=at.date())
    invalid = _report(at, "unknown", "missing", "placed")
    session.batches.append([fill, invalid])
    with pytest.raises(OrderOwnerError, match="unknown order"):
        owner.step(at=at, marks={})
    assert owner.snapshot() == before
    assert owner.logical_status("logical") == status
    session.batches.append([fill])
    result = owner.step(at=at, marks={})
    assert result.fills == (fill,)
    assert owner.logical_status("logical").filled_quantity == 1


@pytest.mark.parametrize("kind", ["reject", "cancel"])
def test_partially_filled_terminal_order_is_cancelled(kind):
    from datetime import datetime

    at = datetime.fromisoformat("2025-01-01T09:00:00")
    session = _RecordingSession()
    owner = make_ref_owner(session=session, planner=None, policy={})
    logical, physical = _orders(at)
    owner.submit_logical(logical, marks={}, at=at)
    owner.submit_physical(physical, marks={}, at=at)
    session.batches.append(
        [
            _report(at, "fill", "physical", "fill", quantity=1, price=100, trading_day=at.date()),
            _report(at, "terminal", "physical", kind, reason="venue reason"),
        ]
    )
    owner.step(at=at, marks={})
    summary = owner.logical_status("logical")
    assert summary.status == "CANCELLED"
    assert summary.filled_quantity == 1
    assert summary.terminal_reason == "venue reason"


@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("amount", [{"cash_budget": 100}, {"funding_order_ids": ("x",)}])
def test_amount_order_rejected_before_owner_mutation(logical, amount):
    from datetime import datetime

    from joseph_api.execution import LogicalOrder, PhysicalOrder

    at = datetime(2025, 1, 1)
    session = _RecordingSession()
    owner = make_ref_owner(session=session, planner=None, policy={})
    args = dict(
        order_id="a",
        symbol="ABC",
        side="BUY",
        offset="OPEN",
        type="MARKET",
        timing="same_close",
        as_of=at,
        **amount,
    )
    if logical:
        order = LogicalOrder(decision_id="d", leg=0, **args)
        submit = owner.submit_logical
    else:
        order = PhysicalOrder(**args)
        submit = owner.submit_physical
    with pytest.raises(ValueError, match="fixed quantity required"):
        submit(order, marks={"ABC": 100}, at=at)
    assert not session.submitted
    assert not owner.marks and not owner.logical and not owner.physical
