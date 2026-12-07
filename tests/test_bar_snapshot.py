from datetime import UTC, date, datetime

from joseph_dal.universe import Rule

from joseph_mini.batch_config import RuleConfig
from joseph_mini.portfolio import EqualNotionalAllocation
from joseph_mini.weights import WeightReplay


def replay_and_row():
    replay = WeightReplay(
        ("IF",),
        "UTC",
        Rule(**RuleConfig(name="oi", version="1", metric="open_interest").model_dump()),
        EqualNotionalAllocation(1),
        1,
        "fixture",
        None,
    )
    row = {
        "day": "2025-01-02",
        "timestamp": "2025-01-02T09:00:00+00:00",
        "symbol": "IF",
        "open": 1.0,
        "high": 1.0,
        "low": 1.0,
        "close": 1.0,
        "volume": 1.0,
    }
    return replay, row


def test_bar_snapshot_nested_values_are_isolated_both_ways():
    replay, row = replay_and_row()
    row["extra"] = {"items": ([{"x": 1}], {2, 3})}
    replay.load_bars([row])
    snapshot = replay._bar_snapshots[date(2025, 1, 2)][0][1]
    row["extra"]["items"][0][0]["x"] = 7
    assert snapshot["extra"]["items"][0][0]["x"] == 1
    snapshot["extra"]["items"][1].add(4)
    assert row["extra"]["items"][1] == {2, 3}
    replay.load_bars([row])
    assert replay._bar_snapshots[date(2025, 1, 2)][0][1]["extra"]["items"][0][0]["x"] == 7


def test_scalar_bar_snapshot_does_not_deepcopy(monkeypatch):
    from joseph_mini import weights

    replay, row = replay_and_row()
    row.update(
        {
            "none": None,
            "bool": True,
            "bytes": b"x",
            "date": date(2025, 1, 2),
            "datetime": datetime(2025, 1, 2, tzinfo=UTC),
        }
    )
    calls = []
    original = weights.deepcopy

    def counted(value, *args):
        calls.append(value)
        return original(value, *args)

    monkeypatch.setattr(weights, "deepcopy", counted)
    replay.load_bars([row])
    assert calls == []
    assert replay._bar_snapshots[date(2025, 1, 2)][0][1] == row
