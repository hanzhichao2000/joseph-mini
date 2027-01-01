from datetime import UTC, date, datetime

import pytest
from joseph_dal.universe_filter import DataError, NormalNull, Receipt, Resolved
from test_clock_admission import clock_data  # noqa: F401

from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weight_types import WeightDecision, WeightStrategyError

DAY = date(2024, 1, 3)
PREVIOUS = date(2024, 1, 2)
CUTOFF = datetime(2024, 1, 2, 13, tzinfo=UTC)


def replay():
    return FuturesDayPlanner(
        FuturesInputs(("CFFEX.IF",), "Asia/Shanghai", "instance", instance="instance"),
        EpisodeSizing(1),
        None,
    )


def receipt():
    return Receipt("futures", "%1", "CFFEX.IF%1", "instance", (), (), DAY, PREVIOUS, CUTOFF, "1")


class Plugin:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def resolve(self, day, previous, inputs, selector, instance, config):
        self.calls += 1
        assert (day, previous, inputs["cutoff"], selector, instance) == (
            DAY,
            PREVIOUS,
            CUTOFF,
            "CFFEX.IF%1",
            "instance",
        )
        return self.result


def test_snapshot_is_frozen_and_preserves_receipt():
    instance = replay()
    plugin = Plugin(Resolved("CFFEX.IF2402", receipt()))
    first = instance.inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, "CFFEX.IF%1", plugin, {}, {})
    plugin.result = NormalNull("empty", receipt())
    second = instance.inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, "CFFEX.IF%1", plugin, {}, {})
    assert first is second
    assert first.contract == "CFFEX.IF2402"
    assert first.receipt == receipt()
    assert plugin.calls == 1


def test_normal_null_is_not_an_error():
    snapshot = replay().inputs.prepare_snapshot(
        DAY, PREVIOUS, CUTOFF, "CFFEX.IF%1", Plugin(NormalNull("empty", receipt())), {}, {}
    )
    assert snapshot.contract is None
    assert snapshot.reason == "empty"


def test_data_error_is_fatal():
    with pytest.raises(WeightStrategyError, match="incomplete"):
        replay().inputs.prepare_snapshot(
            DAY,
            PREVIOUS,
            CUTOFF,
            "CFFEX.IF%1",
            Plugin(DataError(DAY, "instance", "CFFEX.IF%1", "incomplete")),
            {},
            {},
        )


def test_fixed_contract_bypasses_plugin():
    snapshot = replay().inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, "CFFEX.IF2402", None, {}, {})
    assert snapshot.contract == "CFFEX.IF2402"
    assert snapshot.receipt is None
    assert snapshot.reason is None


def test_invalid_predecessor_is_fatal():
    with pytest.raises(WeightStrategyError):
        replay().inputs.prepare_snapshot(DAY, DAY, CUTOFF, "CFFEX.IF2402", None, {}, {})


def test_unfinished_order_keeps_execution_economics():
    from test_batch_weights import rows

    instance = replay()
    day = date(2025, 1, 2)
    events = rows()
    bars = instance.inputs.load(events, [day])
    instance.inputs.retain_bar_window(day, 0, [day], bars)
    symbol = "CFFEX.IF2502"
    result = instance.plan(day, [], (), unfinished_contracts={symbol})
    assert result.settlement_price[symbol] == 3000
    assert result.multiplier[symbol] == 300
    assert any(symbol in group for group in result.bars)


def test_normal_null_plan_suppresses_strategy_target():
    from test_batch_weights import rows

    from joseph_mini.weight_types import WeightDecision

    instance = replay()
    day = date(2025, 1, 2)
    previous = date(2024, 12, 31)
    cutoff = datetime(2025, 1, 2, 1, tzinfo=UTC)
    events = rows()
    bars = instance.inputs.load(events, [previous, day])
    instance.inputs.retain_bar_window(day, 0, [previous, day], bars)
    null_receipt = Receipt(
        "futures", "%1", "CFFEX.IF%1", "instance", (), (), day, previous, cutoff, "1"
    )

    class NullPlugin:
        def resolve(self, *args):
            return NormalNull("empty", null_receipt)

    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF%1", NullPlugin(), {}, {})
    result = instance.plan(day, [WeightDecision(cutoff, (("CFFEX.IF", 1.0),))], ())
    assert result.opportunities == []
    assert instance.gaps == []


def test_context_allocation_release_uses_the_instance_episode():
    from joseph_mini.futures_targets import TargetContext

    instance = replay()
    instance.allocation.account_capital = 9_000_000
    instance.allocation.share(2)
    snapshot = instance.inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, "CFFEX.IF2502", None, {}, {})
    context = TargetContext(instance.inputs, DAY, CUTOFF, snapshot, policy=instance.allocation)
    target = lambda: context.allocation.target("CFFEX.IF", "CFFEX.IF2502", 0.6, 3000, 300)
    assert target() == 3
    instance.allocation.release("instance")
    instance.allocation.share(1)
    assert target() == 6


def test_unchanged_episode_target_keeps_locked_share_when_valid_count_changes():
    from test_batch_weights import rows
    from weight_stub import WeightStub

    instance = replay()
    instance.builder = WeightStub()
    instance.allocation.account_capital = 3_000_000
    instance.allocation.share(1)
    instance.share = 3_000_000
    day = date(2025, 1, 2)
    previous = date(2024, 12, 31)
    cutoff = datetime(2025, 1, 2, 1, 35, tzinfo=UTC)
    bars = instance.inputs.load(rows(), [previous, day])
    instance.inputs.retain_bar_window(day, 0, [previous, day], bars)
    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF2502", None, {}, {})
    decision = WeightDecision(cutoff, (("CFFEX.IF", 0.6),))
    instance.plan(day, [decision], ())
    instance.allocation.account_capital = 6_000_000
    instance.allocation.share(1)
    instance.share = 6_000_000
    result = instance.plan(day, [decision], ())
    assert result.opportunities[0][1] == 2


def test_snapshot_does_not_map_other_products():
    from joseph_mini.futures_targets import TargetContext

    instance = replay()
    instance.inputs.products = ("CFFEX.IF", "CFFEX.IM")
    snapshot = instance.inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, "CFFEX.IF2402", None, {}, {})
    context = TargetContext(instance.inputs, DAY, CUTOFF, snapshot, policy=instance.allocation)
    assert context.main("CFFEX.IF", CUTOFF) == "CFFEX.IF2402"
    assert context.main("CFFEX.IM", CUTOFF) is None


def test_decision_cannot_precede_snapshot_cutoff():
    from test_batch_weights import rows

    from joseph_mini.weight_types import WeightDecision

    instance = replay()
    day = date(2025, 1, 2)
    cutoff = datetime(2025, 1, 2, 1, tzinfo=UTC)
    bars = instance.inputs.load(rows(), [day])
    instance.inputs.retain_bar_window(day, 0, [day], bars)
    instance.inputs.prepare_snapshot(day, date(2024, 12, 31), cutoff, "CFFEX.IF2502", None, {}, {})
    with pytest.raises(WeightStrategyError, match="cutoff"):
        instance.plan(day, [WeightDecision(datetime(2025, 1, 2, 0, tzinfo=UTC), ())], ())


def _instance_without_contract_rows_for(day):
    from test_batch_weights import rows

    instance = replay()
    previous = date(2024, 12, 31)
    cutoff = datetime(2025, 1, 2, 1, tzinfo=UTC)
    events = rows()
    events["future-bar"] = [row for row in events["future-bar"] if row["day"] != day.isoformat()]
    bars = instance.inputs.load(events, [previous, day])
    instance.inputs.retain_bar_window(day, 0, [previous, day], bars)
    null_receipt = Receipt(
        "futures", "%1", "CFFEX.IF%1", "instance", (), (), day, previous, cutoff, "1"
    )
    return instance, previous, cutoff, null_receipt


def test_null_day_without_contract_rows_plans_no_targets():
    day = date(2025, 1, 2)
    instance, previous, cutoff, null_receipt = _instance_without_contract_rows_for(day)

    class NullPlugin:
        def resolve(self, *args):
            return NormalNull("empty", null_receipt)

    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF%1", NullPlugin(), {}, {})
    result = instance.plan(day, [WeightDecision(cutoff, (("CFFEX.IF", 1.0),))], ())
    assert result.opportunities == []
    assert instance.gaps == []
    assert instance.universe[-1]["status"] == "null"


def test_post_eod_explicit_null_without_bars_plans_empty_day():
    day = date(2025, 1, 2)
    instance, previous, cutoff, null_receipt = _instance_without_contract_rows_for(day)
    instance.inputs.bars_by_day[day] = {}
    instance.inputs.settlement_cutoffs = {day: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    instance.inputs.session_close = {day: datetime(2025, 1, 2, 7, tzinfo=UTC)}

    class NullPlugin:
        def resolve(self, *args):
            return NormalNull("empty", null_receipt)

    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF%1", NullPlugin(), {}, {})
    result = instance.plan(day, [WeightDecision(cutoff, (("CFFEX.IF", 1.0),))], ())
    assert result.opportunities == []
    assert result.bars == []
    assert result.settlement_price == {}
    assert result.settlement_timestamp == datetime(2025, 1, 2, 17)
    assert instance.universe[-1]["status"] == "null"
    assert instance.gaps == []


@pytest.mark.parametrize(
    ("hour", "reason"),
    [
        (0, "precedes daily snapshot"),
        (9, "invalid settlement cutoff"),
        (10, "invalid settlement cutoff"),
    ],
)
def test_post_eod_null_day_rejects_out_of_window_decision(hour, reason):
    day = date(2025, 1, 2)
    instance, previous, cutoff, null_receipt = _instance_without_contract_rows_for(day)
    instance.inputs.bars_by_day[day] = {}
    instance.inputs.settlement_cutoffs = {day: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    instance.inputs.session_close = {day: datetime(2025, 1, 2, 7, tzinfo=UTC)}

    class NullPlugin:
        def resolve(self, *args):
            return NormalNull("empty", null_receipt)

    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF%1", NullPlugin(), {}, {})
    decision = WeightDecision(datetime(2025, 1, 2, hour, tzinfo=UTC), (("CFFEX.IF", 1.0),))
    with pytest.raises(WeightStrategyError, match=reason):
        instance.plan(day, [decision], ())


def test_post_eod_null_day_rejects_stray_bar():
    day = date(2025, 1, 2)
    instance, previous, cutoff, null_receipt = _instance_without_contract_rows_for(day)
    instance.inputs.settlement_cutoffs = {day: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    instance.inputs.session_close = {day: datetime(2025, 1, 2, 7, tzinfo=UTC)}

    class NullPlugin:
        def resolve(self, *args):
            return NormalNull("empty", null_receipt)

    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF%1", NullPlugin(), {}, {})
    instance.inputs.bars_by_day[day] = {
        symbol: [bar for bar in bars if bar.timestamp.hour == 9]
        for symbol, bars in instance.inputs.bars_by_day[day].items()
    }
    assert any(instance.inputs.bars_by_day[day].values())
    with pytest.raises(WeightStrategyError, match="incomplete session close"):
        instance.plan(day, [], ())


@pytest.mark.parametrize("case", ["unfinished", "resolved", "missing_snapshot", "bad_cutoff"])
def test_post_eod_empty_bars_still_fail_closed(case):
    from test_batch_weights import rows

    day = date(2025, 1, 2)
    instance = replay()
    instance.inputs.load(rows(), [day])
    instance.inputs.settlement_cutoffs = {day: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    instance.inputs.session_close = {day: datetime(2025, 1, 2, 7, tzinfo=UTC)}
    null_receipt = Receipt(
        "futures", "%1", "CFFEX.IF%1", "instance", (), (), day, PREVIOUS, CUTOFF, "1"
    )

    class NullPlugin:
        def resolve(self, *args):
            return NormalNull("empty", null_receipt)

    if case == "resolved":
        instance.inputs.prepare_snapshot(day, PREVIOUS, CUTOFF, "CFFEX.IF2502", None, {}, {})
    elif case != "missing_snapshot":
        instance.inputs.prepare_snapshot(day, PREVIOUS, CUTOFF, "CFFEX.IF%1", NullPlugin(), {}, {})
    if case == "bad_cutoff":
        instance.inputs.settlement_cutoffs[day] = datetime(2025, 1, 2, 7, tzinfo=UTC)
    expected = "invalid settlement cutoff" if case == "bad_cutoff" else "incomplete session close"
    unfinished = {"CFFEX.IF2502"} if case == "unfinished" else set()
    with pytest.raises(WeightStrategyError, match=expected):
        instance.plan(day, [], (), unfinished_contracts=unfinished)


def test_resolved_contract_without_contract_rows_fails_closed():
    day = date(2025, 1, 2)
    instance, previous, cutoff, _ = _instance_without_contract_rows_for(day)

    class ResolvedPlugin:
        def resolve(self, *args):
            from dataclasses import replace

            return Resolved(
                "CFFEX.IF2402", replace(receipt(), day=day, previous_day=previous, cutoff=cutoff)
            )

    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF%1", ResolvedPlugin(), {}, {})
    with pytest.raises(WeightStrategyError, match="missing future-bar rows"):
        instance.plan(day, [], ())


def test_empty_clock_prefix_composes_with_null_then_resolved_planning(request):
    from test_batch_weights import rows
    from weight_stub import WeightStub

    from joseph_mini._clock_admission import _admit_incremental_clock

    admitted, grid, provider, _ = request.getfixturevalue("clock_data")
    first, second = sorted(grid, key=lambda cell: cell.day)
    provider.covered_empty = staticmethod(lambda revision: frozenset({first}))
    provider.mutate = staticmethod(lambda row: [] if row["day"] == str(first.day) else [row])
    evidence = _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})
    assert first in evidence.revisions[0][3]

    first_day, second_day = first.day, second.day
    instance = replay()
    instance.builder = WeightStub()
    instance.allocation.account_capital = 3_000_000
    instance.allocation.share(1)
    instance.share = 3_000_000
    events = rows()
    events["future-bar"] = [row for row in events["future-bar"] if row["day"] == str(second_day)]
    bars = instance.inputs.load(events, [first_day, second_day])
    cutoff1 = datetime(2025, 1, 2, 1, 35, tzinfo=UTC)
    cutoff2 = datetime(2025, 1, 3, 1, 35, tzinfo=UTC)

    class Plugin:
        def resolve(self, day, previous, inputs, selector, name, config):
            proof = Receipt(
                "futures", "%1", selector, name, (), (), day, previous, inputs["cutoff"], "1"
            )
            return (
                NormalNull("empty", proof) if day == first_day else Resolved("CFFEX.IF2502", proof)
            )

    instance.inputs.retain_bar_window(first_day, 0, [first_day, second_day], bars)
    instance.inputs.prepare_snapshot(
        first_day, date(2024, 12, 31), cutoff1, "CFFEX.IF%1", Plugin(), {}, {}
    )
    first_plan = instance.plan(first_day, [WeightDecision(cutoff1, (("CFFEX.IF", 0.6),))], ())
    assert first_plan.opportunities == []
    assert instance.universe[-1]["status"] == "null"

    bars = instance.inputs.load_bars(events["future-bar-minute"])
    instance.inputs.retain_bar_window(second_day, 0, [first_day, second_day], bars)
    instance.inputs.prepare_snapshot(second_day, first_day, cutoff2, "CFFEX.IF%1", Plugin(), {}, {})
    second_plan = instance.plan(second_day, [WeightDecision(cutoff2, (("CFFEX.IF", 0.6),))], ())
    assert second_plan.opportunities[0][0] == "CFFEX.IF2502"
    assert second_plan.opportunities[0][1] > 0
    assert instance.universe[-1]["status"] == "resolved"


def test_unfinished_order_without_contract_rows_fails_closed():
    day = date(2025, 1, 2)
    instance, previous, cutoff, null_receipt = _instance_without_contract_rows_for(day)

    class NullPlugin:
        def resolve(self, *args):
            return NormalNull("empty", null_receipt)

    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF%1", NullPlugin(), {}, {})
    with pytest.raises(WeightStrategyError, match="missing future-bar rows"):
        instance.plan(day, [], (), unfinished_contracts={"CFFEX.IF2502"})


def test_held_position_without_contract_rows_fails_closed():
    from joseph_mini.trading.models import Position

    day = date(2025, 1, 2)
    instance, previous, cutoff, null_receipt = _instance_without_contract_rows_for(day)

    class NullPlugin:
        def resolve(self, *args):
            return NormalNull("empty", null_receipt)

    instance.inputs.prepare_snapshot(day, previous, cutoff, "CFFEX.IF%1", NullPlugin(), {}, {})
    held = (
        Position(
            symbol="CFFEX.IF2402",
            direction="LONG",
            quantity=1,
            td_quantity=1,
            avg_price=100,
            open_trading_date=previous,
            margin=100,
        ),
    )
    with pytest.raises(WeightStrategyError, match="missing future-bar rows"):
        instance.plan(day, [], held)


@pytest.mark.parametrize("contract", [None, "", 123])
def test_resolved_selector_requires_a_contract(contract):
    class InvalidResolved:
        def resolve(self, *args):
            return Resolved(contract, receipt())

    with pytest.raises(WeightStrategyError, match="resolved selector requires"):
        replay().inputs.prepare_snapshot(
            DAY, PREVIOUS, CUTOFF, "CFFEX.IF%1", InvalidResolved(), {}, {}
        )
