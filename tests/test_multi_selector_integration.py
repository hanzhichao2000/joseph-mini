from types import SimpleNamespace

import pytest
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from test_fixed_composite import (
    CUTOFF,
    DAY,
    PREV,
    _canonical_rows,
    _catalogs,
    _execute,
    _replay,
    _SelectorPlugin,
    _signals,
)

from joseph_mini.batch_weight_replay import BatchDayPlanner
from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weight_types import WeightDecision, WeightStrategyError


def test_two_selectors_resolve_and_keep_one_account():
    replay = _replay()
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%1", _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502"}), {}, {}
    )
    replay.inputs.prepare_snapshot(
        DAY, PREV, CUTOFF, "CFFEX.IF%2", _SelectorPlugin({"CFFEX.IF%2": "CFFEX.IF2503"}), {}, {}
    )
    plan = replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals(("CFFEX.IF%1", 0.3), ("CFFEX.IF%2", 0.2)))],
        (),
    )
    assert {entry["contract"] for entry in replay.universe} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }
    assert {receipt["selector"] for entry in replay.universe for receipt in entry["receipts"]} == {
        "CFFEX.IF%1",
        "CFFEX.IF%2",
    }
    _engine, result = _execute(plan)
    fills = result.fills
    assert sorted(
        (f.symbol, pytest.approx(f.fill_quantity), pytest.approx(f.fee)) for f in fills
    ) == sorted(
        [
            ("CFFEX.IF2502", pytest.approx(1.0), pytest.approx(90.0)),
            ("CFFEX.IF2503", pytest.approx(2 / 3), pytest.approx(60.0)),
        ]
    )
    assert sum(f.fee for f in fills) == pytest.approx(150.0)
    assert result.capital == pytest.approx(2_999_850.0)


def test_snapshot_set_is_rolled_back_if_second_resolution_fails():
    replay = _replay()
    planner = object.__new__(BatchDayPlanner)
    planner.strategy = SimpleNamespace(
        primary_instrument="CFFEX.IF%1",
        additional_instruments=("CFFEX.IF%2",),
        products=("CFFEX.IF",),
        decide_composite=lambda *args, **kwargs: [],
    )
    planner.calendar = (PREV, DAY)
    planner.replay = replay
    planner.provenance = []
    planner.current_snapshots = {}

    def resolve_one(day, previous_day, cutoff, selector, catalogs):
        if selector.endswith("%2"):
            replay.inputs.prepare_snapshot(
                day,
                previous_day,
                cutoff,
                "CFFEX.IF%1",
                _SelectorPlugin({"CFFEX.IF%1": "CFFEX.IF2502"}),
                {},
                {},
            )
            raise WeightStrategyError("synthetic second selector failure")

    planner._resolve_one = resolve_one
    with pytest.raises(WeightStrategyError, match="synthetic second selector failure"):
        planner.before_day(DAY, CUTOFF)
    assert not replay.inputs._daily_snapshots and not replay.inputs._selector_snapshots
    assert not planner.current_snapshots and not planner.provenance


def _shfe_data():
    data = _canonical_rows()
    for capability in ("future-bar", "future-bar-minute"):
        for row in data[capability]:
            row["symbol"] = row["symbol"].replace("CFFEX.IF", "SHFE.rb")
            row["subject"] = "SHFE.rb"
            row["product"] = "SHFE.rb"
    return data


@pytest.mark.parametrize(
    ("first", "second", "same_contract"),
    [
        ("SHFE.rb%1", "SHFE.rb*1", True),
        ("SHFE.rb@1", "SHFE.rb*1", False),
        ("SHFE.rb2503", "SHFE.rb*1", True),
        ("SHFE.rb2502", "SHFE.rb2503", False),
    ],
)
def test_explicit_duplicate_products_resolve_and_net(tmp_path, first, second, same_contract):
    mappings = {
        "SHFE.rb%1": "SHFE.rb2503",
        "SHFE.rb*1": "SHFE.rb2503",
        "SHFE.rb@1": "SHFE.rb2502",
    }
    plugin = _SelectorPlugin(mappings)
    catalogs = _catalogs(
        tmp_path,
        product="SHFE.rb",
        symbols=("SHFE.rb2502", "SHFE.rb2503"),
    )
    replay = FuturesDayPlanner(
        FuturesInputs(("SHFE.rb",), "Asia/Shanghai", "s1", instance="s1"),
        EpisodeSizing(3000000),
        CompositeWeightStrategy(),
    )
    replay.allocation.share(1)
    bars = replay.inputs.load(_shfe_data(), [DAY])
    replay.inputs.retain_bar_window(DAY, 0, [DAY], bars)
    for name in (first, second):
        inputs = (
            {"fixed_catalogs": catalogs}
            if "%" not in name and "*" not in name and "@" not in name
            else {}
        )
        replay.inputs.prepare_snapshot(DAY, PREV, CUTOFF, name, plugin, inputs, {})

    plan = replay.plan(
        DAY,
        [WeightDecision(CUTOFF, (), _signals((first, 0.3), (second, 0.2)))],
        (),
    )
    opened = list(plan.opportunities)
    if same_contract:
        assert {item[0] for item in opened} == {"SHFE.rb2503"} and len(opened) == 1
    else:
        assert {item[0] for item in opened} == {"SHFE.rb2502", "SHFE.rb2503"} and len(opened) == 2
    quantities = {item[0]: item[1] for item in opened}
    if same_contract:
        assert quantities["SHFE.rb2503"] == pytest.approx(5 / 3)
    else:
        assert quantities["SHFE.rb2502"] == pytest.approx(1.0)
        assert quantities["SHFE.rb2503"] == pytest.approx(2 / 3)
