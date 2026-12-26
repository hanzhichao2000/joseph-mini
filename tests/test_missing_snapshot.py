from datetime import UTC, date, datetime

import pytest

from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weights import WeightDecision, WeightReplay, WeightStrategyError


def test_weight_request_requires_prepared_snapshot():
    replay = WeightReplay(("IF",), "UTC", EpisodeSizing(1), 1, "test", None)
    day = date(2025, 1, 2)
    replay.load({"future-bar": [{"day": str(day), "symbol": "IF"}]}, [day])
    with pytest.raises(WeightStrategyError, match="missing daily snapshot"):
        replay.plan(day, [WeightDecision(datetime(2025, 1, 2, tzinfo=UTC), (("IF", 1),))], ())


def test_empty_weight_decision_requires_prepared_snapshot():
    replay = WeightReplay(("IF",), "UTC", EpisodeSizing(1), 1, "test", None)
    day = date(2025, 1, 2)
    replay.load(
        {
            "future-bar": [
                {"day": str(day), "symbol": "IF", "timestamp": "2025-01-02T00:00:00+00:00"}
            ]
        },
        [day],
    )
    with pytest.raises(WeightStrategyError, match="missing daily snapshot"):
        replay.plan(day, [WeightDecision(datetime(2025, 1, 2, tzinfo=UTC), ())], ())


def test_empty_weight_decision_with_explicit_snapshot_accepted():
    replay = WeightReplay(("IF",), "UTC", EpisodeSizing(1), 1, "test", None)
    day = date(2025, 1, 2)
    cutoff = datetime(2025, 1, 2, 0, tzinfo=UTC)
    replay.load(
        {
            "future-bar": [
                {"day": str(day), "symbol": "IF", "timestamp": "2025-01-02T00:00:00+00:00"}
            ]
        },
        [day],
    )
    replay.prepare_snapshot(day, date(2025, 1, 1), cutoff, "IF", None, {}, {})
    plan = replay.plan(day, [WeightDecision(cutoff, ())], ())
    assert plan.opportunities == []
