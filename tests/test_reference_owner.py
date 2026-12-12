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
    assert owner.admitted_gateways == ("gw-bar",)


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
