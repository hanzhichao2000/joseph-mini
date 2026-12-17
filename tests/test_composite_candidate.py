from datetime import UTC, datetime, timedelta

import pytest
from joseph_alpha._composite_strategy import CompositeWeightStrategy

from joseph_mini.weights import WeightStrategyError, _prepare_composite


class Context:
    def __init__(self):
        self.calls = []
        self.allocation = self

    def composite_identity(self, selector, stamp):
        if selector not in ("A", "A1"):
            raise WeightStrategyError("no authority")
        return "A1", "A"

    def price(self, contract, stamp):
        return 10.0

    def multiplier(self, contract, stamp):
        return 2.0

    def target(self, product, contract, weight, price, multiplier):
        self.calls.append((product, contract, weight))
        return 50 * weight


now = datetime(2025, 1, 2, tzinfo=UTC)


def sig(name, weight, selector="A", as_of=now):
    return {"signal": name, "as_of": as_of, "selector": selector, "weight": weight}


def test_composite_once_and_provenance():
    ctx = Context()
    weights, targets, sources = _prepare_composite(
        CompositeWeightStrategy(), now, [sig("x", 0.4), sig("y", -0.1)], ctx, ("A",)
    )
    assert weights == [("A", pytest.approx(0.3))]
    assert targets[0].quantity == pytest.approx(15)
    assert [x["signal"] for x in sources[0]] == ["x", "y"]
    assert len(ctx.calls) == 1


@pytest.mark.parametrize(
    "signals",
    [
        [sig("x", 0.2, "A2")],
        [sig("x", float("nan"))],
        [sig("x", 0.2, as_of=now - timedelta(days=1))],
        [sig("x", 0.2), sig("x", 0.3)],
    ],
)
def test_composite_rejects_before_allocating(signals):
    ctx = Context()
    with pytest.raises((WeightStrategyError, ValueError)):
        _prepare_composite(CompositeWeightStrategy(), now, signals, ctx, ("A",))
    assert not ctx.calls


def test_composite_runs_through_batch(tmp_path, monkeypatch):
    import weight_stub
    from test_batch_weights import env_builder, run

    def decide_composite(self, as_of, view):
        weights = self.decide(as_of, view)
        if not weights:
            return []
        product, weight = weights[0]
        duplicate = dict(self.decisions[-1])
        duplicate["decision_id"] = (
            duplicate["decision_id"].split("#")[0]
            + "#"
            + str(sum(row["trading_date"] == duplicate["trading_date"] for row in self.decisions))
        )
        self.decisions.append(duplicate)
        return [
            {"signal": "first", "as_of": as_of, "selector": product, "weight": weight},
            {"signal": "second", "as_of": as_of, "selector": product, "weight": -weight / 2},
        ]

    monkeypatch.setattr(weight_stub.WeightStub, "decide_composite", decide_composite, raising=False)
    monkeypatch.setattr(
        weight_stub.WeightStub,
        "build_composite_targets",
        CompositeWeightStrategy.build_composite_targets,
        raising=False,
    )
    from test_batch_universe_wiring import (
        _activate_selector_fixture,
        _selector_config,
        _selector_data_with_null_on,
    )

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    path = _selector_config(build, _selector_data_with_null_on(None))
    result = run(tmp_path, path)
    universe = result.run["strategies"][0]["universe"]
    contributions = [u["contributions"] for u in universe if "contributions" in u]
    assert contributions and [x["signal"] for x in contributions[0]] == ["first", "second"]
    allocations = result.instances["strategy-1"].tables["allocations"].to_pylist()
    assert len(allocations) == len(contributions)


def test_context_requires_visible_unambiguous_product_evidence():
    from types import SimpleNamespace

    from joseph_dal.universe_filter import Receipt

    from joseph_mini.weights import DailySnapshot, _Context

    day = now.date()
    proof = Receipt(
        "fixture", "rule", "A*1", "fixture", (), (), day, day - timedelta(days=1), now, "1"
    )
    snapshot = DailySnapshot(day, day - timedelta(days=1), "A*1", now, "A1", receipt=proof)
    row = {
        "symbol": "A1",
        "product": "A",
        "timestamp": (now - timedelta(hours=1)).isoformat(),
        "known_at": (now - timedelta(hours=1)).isoformat(),
    }
    replay = SimpleNamespace(
        products=("A",),
        _contract_rows=[row],
        _contract_indices={"A1": [(day, 0)]},
        _selector_snapshots={(day, "A*1"): snapshot},
        instance="fixture",
        identity="fixture",
    )
    context = _Context(replay, day, now, snapshot)
    assert context.composite_identity("A*1", now) == ("A1", "A")
    assert context.composite_identity("A", now) == ("A1", "A")
    with pytest.raises(WeightStrategyError):
        context.composite_identity("A2", now)
    row["timestamp"] = (now + timedelta(hours=1)).isoformat()
    with pytest.raises(WeightStrategyError):
        context.composite_identity("A*1", now)
    row["timestamp"] = (now - timedelta(hours=1)).isoformat()
    replay._contract_rows.append({**row, "product": "B"})
    replay._contract_indices["A1"].append((day, 1))
    with pytest.raises(WeightStrategyError):
        context.composite_identity("A*1", now)
