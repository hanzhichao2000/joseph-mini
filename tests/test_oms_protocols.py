from dataclasses import FrozenInstanceError
from datetime import datetime

import pytest

from joseph_mini.oms.protocols import OWNER_ENTRY_POINT_GROUP, PlanningState, PlanResult


def test_planning_contract_is_immutable_and_minimal() -> None:
    state = PlanningState("logical", 3.0, 1.0, 2.0, (), ())
    assert state.remaining_quantity == 2.0
    assert not hasattr(state, "position")
    with pytest.raises(FrozenInstanceError):
        state.filled_quantity = 2.0  # type: ignore[misc]
    assert PlanResult().orders == ()
    assert PlanResult(next_wakeup=datetime(2026, 1, 1)).next_wakeup is not None
    assert OWNER_ENTRY_POINT_GROUP == "joseph_oms.owners"
