"""Settled feedback planning and its decision evidence."""

from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest

from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_replay import ReplayDay
from joseph_mini.batch_weight_replay import BatchDayPlanner
from joseph_mini.portfolio import SettledSizing, settled_resize_callback

DAY = date(2026, 1, 2)
STAMP = datetime(2026, 1, 2, 16, tzinfo=UTC)


def make_feedback(targets):
    calls = []

    class Strategy:
        products = ("A", "B", "C", "D")

        def decide_after_settlement(self, stamp, view, account):
            calls.append((stamp, view, account))
            return targets

    planner = object.__new__(BatchDayPlanner)
    planner.strategy = Strategy()
    planner.replay = SimpleNamespace(
        opportunity_sizing={(DAY, i): (p, 0.0, 10.0, 10.0) for i, p in enumerate("ABCD")},
        context={(DAY, i): {"decision_id": f"{DAY}#{i}"} for i in range(4)},
        allocation=SimpleNamespace(at_equity=lambda equity: None, share=lambda n: 1000.0),
        inputs=SimpleNamespace(_local=lambda stamp: stamp.replace(tzinfo=None)),
    )
    plan = ReplayDay([(p, 0.0, {p}, {}) for p in "ABCD"], {}, {}, {}, STAMP)

    def build_settled(day, stamp, weights, plan, equity, sizing):
        for index, product in enumerate("ABCD"):
            sizing.decide(index, product, product, weights[product], 10.0, 10.0, equity)
            planner.replay.opportunity_sizing[(day, index)] = (
                product,
                weights[product],
                10.0,
                10.0,
            )

    planner.replay.build_settled_targets = build_settled
    view, account = object(), SimpleNamespace(net_equity=1000.0)
    planner.portfolio_sizing = SettledSizing()
    callback = planner._settled_feedback(DAY, STAMP, view, plan, planner.portfolio_sizing)
    return planner, plan, callback, view, account, calls


@pytest.mark.parametrize("fault", [None, "decision_id", "trading_date", "timestamp", "symbol"])
def test_feedback_evidence_must_match_planned_opportunities(fault):
    targets = [(p, 0.1) for p in "DCBA"]
    planner, _, callback, _, account, _ = make_feedback(targets)
    strategy = planner.strategy
    strategy.decisions = []

    def decide(stamp, view, settled):
        for product, weight in targets:
            index = strategy.products.index(product)
            strategy.decisions.append(
                {
                    "decision_id": f"{DAY}#{index}",
                    "trading_date": DAY,
                    "timestamp": STAMP.replace(tzinfo=None),
                    "symbol": product,
                    "weight": weight,
                }
            )
        if fault == "decision_id":
            for index, row in enumerate(strategy.decisions):
                row["decision_id"] = f"{DAY}#{index}"
        elif fault:
            strategy.decisions[0][fault] = None
        return targets

    strategy.decide_after_settlement = decide
    if fault is None:
        callback(account)
        assert strategy.decisions[0]["decision_id"] == f"{DAY}#3"
    else:
        with pytest.raises(BatchError, match="evidence"):
            callback(account)


def test_feedback_runs_only_when_settled_and_sizes_from_updated_weights():
    planner, plan, callback, view, account, calls = make_feedback(
        [("A", 0.2), ("B", -0.3), ("C", 0.0), ("D", 0.1)]
    )
    assert calls == []
    callback(account)
    assert calls == [(STAMP, view, account)]
    resize = settled_resize_callback(planner.replay, plan, DAY, planner.portfolio_sizing)
    assert [resize(i, p, 0, False, False, 1000) for i, p in enumerate("ABCD")] == [2, -3, 0, 1]
    assert [record["weight"] for record in planner.strategy.decisions] == [0.2, -0.3, 0, 0.1]


@pytest.mark.parametrize(
    "targets",
    [
        [("A", 0), ("B", 0), ("C", 0)],
        [("A", 0), ("A", 0), ("C", 0), ("D", 0)],
        [("A", float("nan")), ("B", 0), ("C", 0), ("D", 0)],
        [("A", True), ("B", 0), ("C", 0), ("D", 0)],
    ],
)
def test_feedback_rejects_incomplete_duplicate_and_invalid_weights(targets):
    planner, _, callback, _, account, _ = make_feedback(targets)
    with pytest.raises(BatchError, match="invalid settled weight decision"):
        callback(account)
    assert all(sizing[1] == 0 for sizing in planner.replay.opportunity_sizing.values())


def test_feedback_planning_retains_view_without_calling_strategy(monkeypatch):
    from joseph_mini import batch_weight_decisions

    view = object()
    monkeypatch.setattr(batch_weight_decisions, "_weight_view", lambda *args: view)

    class Strategy:
        products = ("A", "B")

        def decide(self, *args):
            pytest.fail("strategy called before settlement")

    views = {}
    decision = batch_weight_decisions._weight_decisions(
        Strategy(), None, None, DAY, (DAY,), STAMP, {}, views=views, settled=True
    )
    assert decision.weights == (("A", 0.0), ("B", 0.0))
    assert views == {STAMP: view}


def test_settled_clock_skips_last_decision(monkeypatch):
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    from joseph_mini import batch_weight_decisions
    from joseph_mini.weight_types import WeightDecision

    next_day = DAY + timedelta(days=1)
    next_stamp = STAMP + timedelta(days=1)
    planner = object.__new__(BatchDayPlanner)
    planner.strategy = SimpleNamespace(products=("A",), decide_after_settlement=lambda *args: ())
    planner.selection_hooks = False
    planner.timers = None
    planner.config = SimpleNamespace(decision_cutoffs={DAY: STAMP, next_day: next_stamp})
    planner.days = (DAY, next_day)
    planner.calendar = planner.days
    planner.replay = SimpleNamespace(inputs=SimpleNamespace(zone=ZoneInfo("UTC")))
    planner.declaration = planner.inputs = planner.history_view = None
    calls = []

    def prepare(*args, **kwargs):
        calls.append(args[5])
        return WeightDecision(args[5], (("A", 0),))

    monkeypatch.setattr(batch_weight_decisions, "_weight_decisions", prepare)
    ordered = planner._settled_ordered_days()
    assert next(ordered) == STAMP
    assert len(next(ordered)[0]) == 1
    assert next(ordered) == next_stamp
    assert next(ordered) == ([], {})
    assert calls == [STAMP]


def test_futures_host_receives_only_verified_clock(monkeypatch):
    from joseph_dal import CoverageCell

    from joseph_mini import _clock_admission
    from joseph_mini.futures_host import FuturesHost

    cell = CoverageCell("future-bar", DAY, "CFFEX.IF")
    planner = object.__new__(BatchDayPlanner)
    planner.strategy = object.__new__(FuturesHost)
    planner.config = SimpleNamespace(verify_clock_grid=True)
    planner.declaration = SimpleNamespace(clock="future-bar")
    admitted = object()
    planner.inputs = SimpleNamespace(
        strategy_cells={"future-bar": {cell}}, admitted={"future-bar": admitted}
    )
    grid = {cell: {STAMP}}
    monkeypatch.setattr(FuturesHost, "incremental_clock_request", lambda self: (grid, {"close"}))
    calls = []

    def admit(clock, actual, requested, fields, *, daily_members):
        assert daily_members == {}
        calls.append((clock, actual, requested, fields))
        return SimpleNamespace(capability=clock)

    monkeypatch.setattr(_clock_admission, "_admit_incremental_clock", admit)
    assert planner._verified_settled_clock() == "future-bar"
    assert calls == [("future-bar", admitted, grid, {"close"})]
    planner.config.verify_clock_grid = False
    with pytest.raises(BatchError, match="verification is disabled"):
        planner._verified_settled_clock()
    planner.config.verify_clock_grid = True
    grid.clear()
    with pytest.raises(BatchError, match="does not cover"):
        planner._verified_settled_clock()


def test_settled_host_passes_verified_clock_to_decision_view(monkeypatch):
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    from joseph_mini import batch_weight_decisions
    from joseph_mini.futures_host import FuturesHost
    from joseph_mini.weight_types import WeightDecision

    planner = object.__new__(BatchDayPlanner)
    planner.strategy = object.__new__(FuturesHost)
    planner.selection_hooks = False
    planner.timers = None
    second = DAY + timedelta(days=1)
    planner.config = SimpleNamespace(
        decision_cutoffs={DAY: STAMP, second: STAMP + timedelta(days=1)}
    )
    planner.days = planner.calendar = (DAY, second)
    planner.replay = SimpleNamespace(inputs=SimpleNamespace(zone=ZoneInfo("UTC")))
    planner.declaration = planner.inputs = planner.history_view = None
    monkeypatch.setattr(BatchDayPlanner, "_verified_settled_clock", lambda self: "future-bar")
    received = []

    def prepare(*args, **kwargs):
        received.append(args[7])
        return WeightDecision(args[5], ())

    monkeypatch.setattr(batch_weight_decisions, "_weight_decisions", prepare)
    ordered = planner._settled_ordered_days()
    next(ordered)
    next(ordered)
    assert received == ["future-bar"]


def test_four_product_batch_builder_never_sees_planning_weights(tmp_path, monkeypatch):
    from test_daily_settled_batch import PRODUCTS, FourProductStrategy, multi_batch_fixture

    calls = []
    original = FourProductStrategy.build_targets

    def build(self, stamp, weights, context):
        calls.append(tuple(weights))
        assert len(weights) == 4
        assert all(weight == 0.6 for _, weight in weights)
        return original(self, stamp, weights, context)

    monkeypatch.setattr(FourProductStrategy, "build_targets", build)
    monkeypatch.setattr(
        FourProductStrategy,
        "decide_after_settlement",
        lambda self, stamp, view, account: [(product, 0.6) for product in PRODUCTS],
        raising=False,
    )
    tables = multi_batch_fixture(tmp_path, monkeypatch)("real-weights")
    assert len(calls) == 2
    assert tables["fills"].num_rows > 0
    assert {row["weight"] for row in tables["decisions"].to_pylist()} == {0.6}


def test_fixed_composite_and_feedback_build_from_one_portfolio_result(tmp_path, monkeypatch):
    from test_daily_settled_batch import PRODUCTS, FourProductStrategy, multi_batch_fixture

    sized = []
    built = []
    original_size = SettledSizing.decide
    original_composite = FourProductStrategy.build_composite_targets
    original_normal = FourProductStrategy.build_targets

    def decide(self, *args, **kwargs):
        result = original_size(self, *args, **kwargs)
        sized.append(result)
        return result

    def composite(self, stamp, resolved, product_map, context):
        pairs = original_composite(self, stamp, resolved, product_map, context)
        built.extend((target.contract, target.quantity) for target, _ in pairs)
        return pairs

    def ordinary(self, stamp, weights, context):
        targets = original_normal(self, stamp, weights, context)
        built.extend((target.contract, target.quantity) for target in targets)
        return targets

    monkeypatch.setattr(SettledSizing, "decide", decide)
    monkeypatch.setattr(FourProductStrategy, "build_composite_targets", composite)
    monkeypatch.setattr(FourProductStrategy, "build_targets", ordinary)
    replay = multi_batch_fixture(tmp_path, monkeypatch)
    fixed = replay("once-fixed")
    assert len(sized) == len(built) == 8
    assert sorted((item.contract, item.quantity) for item in sized) == sorted(built)
    sized.clear()
    built.clear()
    monkeypatch.setattr(
        FourProductStrategy,
        "decide_after_settlement",
        lambda self, stamp, view, account: [(product, 0.6) for product in PRODUCTS],
        raising=False,
    )
    feedback = replay("once-feedback")
    assert len(sized) == len(built) == 8
    assert sorted((item.contract, item.quantity) for item in sized) == sorted(built)
    assert fixed["allocations"].to_pylist() == feedback["allocations"].to_pylist()
