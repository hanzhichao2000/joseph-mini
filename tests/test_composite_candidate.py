from datetime import UTC, datetime, timedelta

import pytest
from joseph_alpha._composite_strategy import CompositeWeightStrategy

from joseph_mini.futures_targets import _prepare_composite
from joseph_mini.weight_types import WeightStrategyError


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


def test_composite_replay_allocates_with_provenance():
    from test_fixed_composite import CUTOFF, DAY, PREV, _replay, _SelectorPlugin

    from joseph_mini.weight_types import WeightDecision

    replay = _replay()
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%1", _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502"}), {}, {}
    )
    plan = replay.plan(
        DAY,
        [
            WeightDecision(
                CUTOFF,
                (),
                (
                    {"signal": "first", "as_of": CUTOFF, "selector": "CFFEX.IF%1", "weight": 0.3},
                    {
                        "signal": "second",
                        "as_of": CUTOFF,
                        "selector": "CFFEX.IF%1",
                        "weight": -0.15,
                    },
                ),
            )
        ],
        (),
    )
    contributions = [u["contributions"] for u in replay.universe if "contributions" in u]
    assert contributions and [x["signal"] for x in contributions[0]] == ["first", "second"]
    assert len(plan.opportunities) == len(contributions)
    assert plan.opportunities[0][0] == "CFFEX.IF2502"
    assert plan.opportunities[0][1] == pytest.approx(0.5)


def test_context_requires_visible_unambiguous_product_evidence():

    from joseph_dal.universe_filter import Receipt

    from joseph_mini.futures_targets import TargetContext
    from joseph_mini.weight_types import DailySnapshot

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
    from joseph_mini.futures_inputs import FuturesInputs

    replay = FuturesInputs(("A",), "UTC", "fixture", instance="fixture")
    replay.load({"future-bar": [dict(row, day=day)]}, [day])
    row = replay._contract_rows[0]
    replay.bind_selector(snapshot)
    context = TargetContext(replay, day, now, snapshot)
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
