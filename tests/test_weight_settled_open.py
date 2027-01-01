from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from test_composite_multiselector import CUTOFF, DAY, STAMP, prepared

from joseph_mini.futures_targets import TargetContext
from joseph_mini.weight_types import WeightDecision, WeightStrategyError


def test_settled_open_uses_visible_close_and_preserves_open_time():
    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    replay.builder.decision_timing = "next_open"
    close = datetime(2025, 1, 2, 15)
    decision = datetime(2025, 1, 2, 18)
    symbol = "CFFEX.IF2502"
    bar = replay.inputs._opportunity(DAY, decision, {symbol})[symbol]
    assert bar.timestamp == close
    assert replay.inputs._bar(DAY, decision, symbol, datetime(2025, 1, 2, 10, tzinfo=UTC)) == bar
    with pytest.raises(WeightStrategyError, match="missing contract bar"):
        replay.inputs._bar(DAY, decision, symbol, datetime(2025, 1, 2, 6, tzinfo=UTC))


def test_settled_open_rejects_decision_before_settlement_even_without_target():
    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    replay.inputs.settlement_cutoffs = {DAY: CUTOFF + timedelta(hours=2)}
    with pytest.raises(WeightStrategyError, match="precedes settlement"):
        replay.plan(DAY, [WeightDecision(STAMP, ())], ())


def test_settled_open_resolves_unique_product_snapshot_and_rejects_ambiguity():
    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    context = TargetContext(replay.inputs, DAY, STAMP, replay.inputs._daily_snapshots[DAY], {})
    assert context.main("IF", STAMP) == "CFFEX.IF2502"
    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502", "CFFEX.IF*2": "CFFEX.IF2503"})
    replay.inputs.settled_open = True
    context = TargetContext(replay.inputs, DAY, STAMP, replay.inputs._daily_snapshots[DAY], {})
    with pytest.raises(WeightStrategyError, match="ambiguous product"):
        context.main("IF", STAMP)


def test_settled_open_requires_boolean():
    from joseph_mini.futures_inputs import FuturesInputs
    from joseph_mini.futures_plan import FuturesDayPlanner

    with pytest.raises(WeightStrategyError, match="boolean"):
        FuturesDayPlanner(
            FuturesInputs(("IF",), "UTC", "test", settled_open=1), None, SimpleNamespace()
        )


def test_settled_open_plan_settles_without_a_final_target():
    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    replay.builder.decision_timing = "next_open"
    replay.inputs.settlement_cutoffs = {DAY: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    replay.inputs.session_close = {DAY: datetime(2025, 1, 2, 7, tzinfo=UTC)}
    replay.inputs.calendar = (DAY,)
    plan = replay.plan(DAY, [], ())
    assert plan.settlement_timestamp == datetime(2025, 1, 2, 17)
    assert not plan.opportunities
    assert not plan.decision_times


def test_settled_open_plan_records_post_settlement_decision():
    from weight_stub import WeightStub

    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    replay.builder.decision_timing = "next_open"
    replay.inputs.settlement_cutoffs = {DAY: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    replay.inputs.session_close = {DAY: datetime(2025, 1, 2, 7, tzinfo=UTC)}
    replay.inputs.calendar = (DAY,)
    for row in replay.inputs._contract_rows:
        if row["day"] == DAY.isoformat():
            row["availability"]["settle"] = row["timestamp"]
    replay.builder = WeightStub()
    replay.builder.decision_timing = "next_open"
    decision = datetime(2025, 1, 2, 10, tzinfo=UTC)
    plan = replay.plan(DAY, [WeightDecision(decision, (("IF", 0.2),))], ())
    assert plan.decision_times == [datetime(2025, 1, 2, 18)]
    assert plan.opportunities[0][3]["CFFEX.IF2502"].timestamp == datetime(2025, 1, 2, 15)


def test_feedback_builder_receives_only_real_weights_and_reprices_unchanged_targets():
    from weight_stub import WeightStub

    from joseph_mini.portfolio import SettledSizing, settled_resize_callback

    calls = []

    class Strategy(WeightStub):
        def decide_after_settlement(self, *args):
            raise AssertionError("must be called by the engine only")

        def build_targets(self, stamp, weights, context):
            calls.append(tuple(weights))
            assert weights == [("IF", 0.5)]
            return super().build_targets(stamp, weights, context)

    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    replay.builder = Strategy()
    replay.inputs.settlement_cutoffs = {DAY: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    replay.inputs.session_close = {DAY: datetime(2025, 1, 2, 7, tzinfo=UTC)}
    replay.inputs.calendar = (DAY,)
    for row in replay.inputs._contract_rows:
        if row["day"] == DAY.isoformat():
            row["availability"]["settle"] = row["timestamp"]
    stamp = datetime(2025, 1, 2, 10, tzinfo=UTC)
    plan = replay.plan(DAY, [WeightDecision(stamp, (("IF", 0.0),))], ())
    assert calls == []
    assert replay._sizing_inputs == {}
    _, _, price, multiplier = replay.opportunity_sizing[(DAY, 0)]
    unit = price * multiplier
    for lots in (2, 3):
        equity = (lots * 2 + 0.5) * unit
        sizing = SettledSizing()
        replay.build_settled_targets(DAY, stamp, {"IF": 0.5}, plan, equity, sizing)
        resize = settled_resize_callback(replay, plan, DAY, sizing)
        assert resize(0, "CFFEX.IF2502", 0, False, False, equity) == lots
    assert calls == [(("IF", 0.5),), (("IF", 0.5),)]


def test_feedback_builder_cannot_change_prepared_contract_or_quantity():
    from weight_stub import WeightStub

    from joseph_mini.portfolio import SettledSizing

    class BadStrategy(WeightStub):
        def decide_after_settlement(self, *args):
            return []

        def build_targets(self, stamp, weights, context):
            return [SimpleNamespace(contract="CFFEX.IF2502", quantity=999999)]

    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    replay.builder = BadStrategy()
    replay.inputs.settlement_cutoffs = {DAY: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    replay.inputs.session_close = {DAY: datetime(2025, 1, 2, 7, tzinfo=UTC)}
    replay.inputs.calendar = (DAY,)
    for row in replay.inputs._contract_rows:
        if row["day"] == DAY.isoformat():
            row["availability"]["settle"] = row["timestamp"]
    stamp = datetime(2025, 1, 2, 10, tzinfo=UTC)
    plan = replay.plan(DAY, [WeightDecision(stamp, (("IF", 0.0),))], ())
    with pytest.raises(WeightStrategyError, match="quantity must come from"):
        replay.build_settled_targets(DAY, stamp, {"IF": 0.5}, plan, 3_000_000, SettledSizing())
    assert replay.opportunity_sizing[(DAY, 0)][1] == 0.0


def test_admitted_open_and_valuation_points_preserve_trusted_capacity():
    from test_daily_futures_clock import _opening_inputs

    from joseph_mini.daily_futures import execution_points
    from joseph_mini.trading.models import Bar

    day, daily, opening = _opening_inputs(capacity=7)
    points = execution_points(
        day,
        daily["symbol"],
        [daily],
        [(datetime.fromisoformat(daily["start"]), opening)],
        settled_open=True,
    )
    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    assert points[0]["volume"] == 0 and points[0]["opening_capacity"] == 7
    rows = replay.inputs.load_bars(points)
    replay.inputs.retain_bar_window(day, 0, (day,), rows)
    open_bar, valuation = replay.inputs.bars_by_day[day][daily["symbol"]]
    assert open_bar.execution_point == "open"
    assert open_bar.opening_capacity == 7 and open_bar.volume == 0
    assert open_bar.open_time == open_bar.timestamp
    assert open_bar.open == open_bar.high == open_bar.low == open_bar.close
    assert valuation.execution_point == "valuation"
    assert valuation.opening_capacity is None and valuation.volume == 0
    assert valuation.open == valuation.high == valuation.low == valuation.close
    assert (
        replay.inputs._bar(
            day, valuation.timestamp, daily["symbol"], replay.inputs._aware(valuation.timestamp)
        )
        == valuation
    )
    assert Bar.from_dataclass(open_bar.to_dataclass()) == open_bar
    assert Bar.from_dataclass(valuation.to_dataclass()) == valuation


def test_settled_open_rejects_forged_or_duplicate_point():
    from test_daily_futures_clock import _opening_inputs

    from joseph_mini.daily_futures import execution_points

    day, daily, opening = _opening_inputs()
    points = execution_points(
        day,
        daily["symbol"],
        [daily],
        [(datetime.fromisoformat(daily["start"]), opening)],
        settled_open=True,
    )
    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    forged = dict(points[0], _trusted_execution_point="open", execution_point="open")
    with pytest.raises(WeightStrategyError, match="requires admitted points"):
        replay.inputs.load_bars([forged])
    duplicate = dict(points[0])
    duplicate["timestamp"] = (
        datetime.fromisoformat(duplicate["timestamp"]) + timedelta(minutes=1)
    ).isoformat()
    with pytest.raises(WeightStrategyError, match="duplicate opening point"):
        replay.inputs.load_bars([points[0], duplicate])
    replay.inputs.load_bars(points)
    with pytest.raises(WeightStrategyError, match="duplicate opening point"):
        replay.inputs.load_bars([points[0]])


def test_legacy_daily_open_points_keep_volume_and_have_no_new_markers():
    from test_daily_futures_clock import _opening_inputs

    from joseph_mini.daily_futures import execution_points

    day, daily, opening = _opening_inputs(capacity=7)
    points = execution_points(
        day, daily["symbol"], [daily], [(datetime.fromisoformat(daily["start"]), opening)]
    )
    replay = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    rows = replay.inputs.load_bars(points)
    replay.inputs.retain_bar_window(day, 0, (day,), rows)
    open_bar, valuation = replay.inputs.bars_by_day[day][daily["symbol"]]
    assert open_bar.volume == 7 and open_bar.execution_point is None
    assert valuation.volume == 0 and valuation.execution_point is None


@pytest.mark.parametrize(
    "changes",
    [
        {"opening_capacity": 0},
        {"opening_capacity": float("inf")},
        {"opening_capacity": True},
        {"volume": 1},
        {"high": 101},
        {"open_time": datetime(2025, 1, 2, 9)},
        {"execution_point": "valuation"},
        {"execution_point": None},
    ],
)
def test_point_model_rejects_invalid_capacity_or_shape(changes):
    from pydantic import ValidationError

    from joseph_mini.trading.models import Bar

    stamp = datetime(2025, 1, 2, 10)
    point = {
        "timestamp": stamp,
        "open_time": stamp,
        "trading_date": stamp.date(),
        "symbol": "CFFEX.IF2502",
        "open": 100,
        "high": 100,
        "low": 100,
        "close": 100,
        "volume": 0,
        "execution_point": "open",
        "opening_capacity": 7,
    }
    with pytest.raises(ValidationError):
        Bar.model_validate(point | changes)


def test_fixed_composite_nets_same_contract_before_one_portfolio_decision():
    from fractions import Fraction

    from joseph_alpha._composite_strategy import CompositeWeightStrategy

    from joseph_mini.portfolio import SettledSizing

    first, second = "CFFEX.IF*1", "CFFEX.IF@1"
    replay = prepared({first: "CFFEX.IF2502", second: "CFFEX.IF2502"})
    replay.inputs.settled_open = True
    replay.builder = CompositeWeightStrategy()
    replay.inputs.settlement_cutoffs = {DAY: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    replay.inputs.session_close = {DAY: datetime(2025, 1, 2, 7, tzinfo=UTC)}
    replay.inputs.calendar = (DAY,)
    for row in replay.inputs._contract_rows:
        if row["day"] == DAY.isoformat():
            row["availability"]["settle"] = row["timestamp"]
    stamp = datetime(2025, 1, 2, 10, tzinfo=UTC)
    signals = (
        {"signal": "first", "as_of": stamp, "selector": first, "weight": 0.7},
        {"signal": "second", "as_of": stamp, "selector": second, "weight": -0.2},
    )
    plan = replay.plan(DAY, [WeightDecision(stamp, (), signals)], ())
    assert len(plan.opportunities) == 1
    sizing = SettledSizing()
    replay.build_settled_targets(DAY, stamp, None, plan, 1_800_000, sizing, signals)
    assert sizing.result(0).net_weight == Fraction(1, 2)
    assert sizing.result(0).quantity == 1
    with pytest.raises(ValueError, match="has not been sized"):
        sizing.result(1)


@pytest.mark.parametrize(
    ("case", "failure"),
    [
        ("on_time", None),
        ("late_pending", "execution-terms CFFEX.IF2502"),
        ("late_reselected", "execution-terms CFFEX.IF2502"),
        ("late_new", "execution-terms CFFEX.IF2503"),
        ("late_settlement", "settlement gap"),
    ],
)
def test_settled_roll_keeps_opening_decision_and_settlement_separate(case, failure):
    from test_futures_terms import rows
    from weight_stub import WeightStub

    from joseph_mini.futures_terms import FuturesTerms

    old, new = "CFFEX.IF2502", "CFFEX.IF2503"
    selected = old if case == "late_reselected" else new
    replay = prepared({"CFFEX.IF*1": selected})
    replay.builder = WeightStub()
    replay.builder.decision_timing = "next_open"
    inputs = replay.inputs
    inputs.settled_open = True
    # Shanghai 09:30 opening, 18:00 settlement and 18:05 decision.
    settlement = datetime(2025, 1, 2, 10, tzinfo=UTC)
    decision = settlement + timedelta(minutes=5)
    inputs.settlement_cutoffs = {DAY: settlement}
    inputs.session_close = {DAY: settlement - timedelta(hours=3)}
    published = settlement + timedelta(minutes=int(case == "late_settlement"))
    for row in inputs._contract_rows:
        if row["day"] == DAY.isoformat():
            row["availability"]["settle"] = published.isoformat()
    catalog, terms = zip(rows(DAY, old), rows(DAY, new), strict=True)
    late = case in ("late_pending", "late_reselected")
    terms[0]["known_at"] = settlement.replace(hour=1, minute=31 if late else 30).isoformat()
    terms[1]["known_at"] = settlement.replace(minute=6 if case == "late_new" else 4).isoformat()
    inputs.futures_terms = FuturesTerms(catalog, terms, "speculative")

    def plan():
        return replay.plan(
            DAY, [WeightDecision(decision, (("IF", 0.2),))], (), unfinished_contracts=(old,)
        )

    if failure:
        with pytest.raises(WeightStrategyError, match=failure):
            plan()
    else:
        assert set(plan().fill_margin_rates) == {old, new}
