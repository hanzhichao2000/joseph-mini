from datetime import UTC, date, datetime, timedelta

import pytest
from joseph_alpha._composite_strategy import CompositeWeightStrategy
from joseph_dal.universe_filter import NormalNull, Receipt, Resolved
from test_batch_weights import rows

from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weight_types import WeightDecision, WeightStrategyError

DAY = date(2025, 1, 2)
PREVIOUS = date(2024, 12, 31)
CUTOFF = datetime(2025, 1, 2, 1, 30, tzinfo=UTC)
STAMP = CUTOFF + timedelta(minutes=5)


class Plugin:
    def __init__(self, mappings):
        self.mappings = mappings
        self.calls = []

    def resolve(self, day, previous, inputs, selector, instance, config):
        self.calls.append(selector)
        receipt = Receipt(
            "futures", "rule", selector, instance, (), (), day, previous, inputs["cutoff"], "1"
        )
        contract = self.mappings[selector]
        return NormalNull("empty", receipt) if contract is None else Resolved(contract, receipt)


def prepared(mappings, calendar=(DAY,)):
    replay = FuturesDayPlanner(
        FuturesInputs(("IF",), "Asia/Shanghai", "instance", instance="instance"),
        EpisodeSizing(3000000),
        CompositeWeightStrategy(),
    )
    replay.allocation.share(1)
    bars = replay.inputs.load(rows(), calendar)
    replay.inputs.retain_bar_window(DAY, 0, calendar, bars)
    plugin = Plugin(mappings)
    for selector in mappings:
        replay.inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, selector, plugin, {}, {})
    return replay


def signal(name, selector, weight):
    return {"signal": name, "selector": selector, "as_of": STAMP, "weight": weight}


def test_two_selectors_and_aliases_resolve_before_one_portfolio_allocation():
    r = prepared(
        {"CFFEX.IF*1": "CFFEX.IF2502", "CFFEX.IF*2": "CFFEX.IF2503", "CFFEX.IF@1": "CFFEX.IF2502"}
    )
    decision = WeightDecision(
        STAMP,
        (),
        (
            signal("a", "CFFEX.IF*1", 0.4),
            signal("b", "CFFEX.IF@1", -0.1),
            signal("c", "CFFEX.IF*2", 0.2),
        ),
    )
    plan = r.plan(DAY, [decision], ())
    assert [entry[0] for entry in plan.opportunities] == ["CFFEX.IF2502", "CFFEX.IF2503"]
    assert [entry[1] for entry in plan.opportunities] == pytest.approx([1, 2 / 3])
    assert [[v["signal"] for v in u["contributions"]] for u in r.universe] == [["a", "b"], ["c"]]
    assert [len(u["receipts"]) for u in r.universe] == [2, 1]


def test_cached_snapshot_cutoff_must_not_change():
    r = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    with pytest.raises(WeightStrategyError):
        r.inputs.prepare_snapshot(
            DAY, PREVIOUS, CUTOFF + timedelta(minutes=1), "CFFEX.IF*1", Plugin({}), {}, {}
        )


def test_selector_observation_cutoff_cannot_exceed_decision():
    r = prepared({"CFFEX.IF*1": "CFFEX.IF2502"})
    with pytest.raises(WeightStrategyError, match="observation cutoff"):
        r.inputs.prepare_snapshot(
            DAY,
            PREVIOUS,
            CUTOFF,
            "CFFEX.IF*2",
            Plugin({}),
            {"_observation_cutoff": CUTOFF + timedelta(seconds=1)},
            {},
        )


def test_receipt_conflict_is_rejected_before_allocation():
    from dataclasses import replace

    selector = "CFFEX.IF*1"
    r = prepared({selector: "CFFEX.IF2502"})
    snapshot = r.inputs._selector_snapshots[(DAY, selector)]
    r.inputs._selector_snapshots[(DAY, selector)] = replace(
        snapshot, receipt=replace(snapshot.receipt, selector="CFFEX.IF*2")
    )
    with pytest.raises(WeightStrategyError, match="receipt"):
        r.plan(DAY, [WeightDecision(STAMP, (), (signal("a", selector, 0.3),))], ())
    assert not r.allocation.sizings


def test_selector_receipt_binds_observation_cutoff_separately_from_decision():
    from dataclasses import replace

    selector = "CFFEX.IF*1"
    r = prepared({selector: "CFFEX.IF2502"})
    snapshot = r.inputs._selector_snapshots[(DAY, selector)]
    observed = snapshot.cutoff - timedelta(hours=1)
    earlier = replace(snapshot, observation_cutoff=observed)
    r.inputs._selector_snapshots[(DAY, selector)] = earlier
    plan = r.plan(DAY, [WeightDecision(STAMP, (), (signal("a", selector, 0.3),))], ())
    assert plan.opportunities

    r = prepared({selector: "CFFEX.IF2502"})
    snapshot = r.inputs._selector_snapshots[(DAY, selector)]
    r.inputs._selector_snapshots[(DAY, selector)] = replace(
        snapshot,
        receipt=replace(snapshot.receipt, cutoff=snapshot.cutoff - timedelta(hours=1)),
        observation_cutoff=snapshot.cutoff - timedelta(hours=1),
    )
    with pytest.raises(WeightStrategyError, match="receipt"):
        r.plan(DAY, [WeightDecision(STAMP, (), (signal("a", selector, 0.3),))], ())


def test_rolling_one_selector_does_not_close_another_current_contract():
    from joseph_mini.trading.models import Position

    s1, s2 = "CFFEX.IF*1", "CFFEX.IF*2"
    r = prepared({s1: "CFFEX.IF2502", s2: "CFFEX.IF2503"})
    previous_cutoff = CUTOFF - timedelta(days=1)
    r.inputs.prepare_snapshot(
        PREVIOUS,
        PREVIOUS - timedelta(days=1),
        previous_cutoff,
        s1,
        Plugin({s1: "CFFEX.IF2503"}),
        {},
        {},
    )
    position = Position(
        symbol="CFFEX.IF2503",
        direction="LONG",
        quantity=1,
        yd_quantity=1,
        avg_price=3000,
        open_trading_date=PREVIOUS,
        margin=90000,
    )
    plan = r.plan(
        DAY, [WeightDecision(STAMP, (), (signal("a", s1, 0.3), signal("b", s2, 0.2)))], (position,)
    )
    assert plan.opportunities[0][2] == {"CFFEX.IF2502"}
    assert plan.opportunities[1][2] == {"CFFEX.IF2503"}


def test_an_ambiguous_product_alias_and_wrong_timestamp_fail():
    from joseph_mini.futures_targets import TargetContext

    s1, s2 = "CFFEX.IF*1", "CFFEX.IF*2"
    r = prepared({s1: "CFFEX.IF2502", s2: "CFFEX.IF2503"})
    context = TargetContext(r.inputs, DAY, STAMP, r.inputs._daily_snapshots[DAY])
    with pytest.raises(WeightStrategyError):
        context.composite_identity("IF", STAMP)
    with pytest.raises(WeightStrategyError):
        context.composite_identity(s1, STAMP + timedelta(minutes=1))


def test_two_contracts_use_one_account_and_charge_each_fill_once():
    from cost_stub import Costs
    from gateway_stub import gateway_engine

    s1, s2 = "CFFEX.IF*1", "CFFEX.IF*2"
    r = prepared({s1: "CFFEX.IF2502", s2: "CFFEX.IF2503"})
    plan = r.plan(
        DAY, [WeightDecision(STAMP, (), (signal("a", s1, 0.3), signal("b", s2, 0.2)))], ()
    )
    engine = gateway_engine(
        initial_capital=3_000_000,
        multiplier=300,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001, multiplier=300),
    )
    result = engine.replay_target_day(
        trading_date=DAY,
        opportunities=plan.opportunities,
        settlement_price=plan.settlement_price,
        settlement_timestamp=plan.settlement_timestamp,
        margin_rates=plan.margin_rates,
    )
    assert len(result.fills) == 2
    assert sum(fill.fee for fill in result.fills) == pytest.approx(150)
    assert result.capital == pytest.approx(3_000_000 - 150)
    assert sum(
        fill.fill_quantity * fill.fill_price * 300 for fill in result.fills
    ) == pytest.approx(1_500_000)


def test_roll_closes_old_and_opens_new_once_with_costs():
    from cost_stub import Costs
    from gateway_stub import gateway_engine

    next_day = date(2025, 1, 3)
    next_cutoff = CUTOFF + timedelta(days=1)
    next_stamp = STAMP + timedelta(days=1)
    s1, s2 = "CFFEX.IF*1", "CFFEX.IF*2"
    r = FuturesDayPlanner(
        FuturesInputs(("IF",), "Asia/Shanghai", "instance", instance="instance"),
        EpisodeSizing(3000000),
        CompositeWeightStrategy(),
    )
    r.allocation.share(1)
    bars = r.inputs.load(rows(), [DAY, next_day])
    r.inputs.retain_bar_window(DAY, 0, [DAY, next_day], bars)
    r.inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, s1, Plugin({s1: "CFFEX.IF2502"}), {}, {})
    first = r.plan(DAY, [WeightDecision(STAMP, (), (signal("a", s1, 0.3),))], ())
    engine = gateway_engine(
        initial_capital=3_000_000,
        multiplier=300,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001, multiplier=300),
    )
    result1 = engine.replay_target_day(
        trading_date=DAY,
        opportunities=first.opportunities,
        settlement_price=first.settlement_price,
        settlement_timestamp=first.settlement_timestamp,
        margin_rates=first.margin_rates,
    )
    bars = r.inputs.load_bars(rows()["future-bar-minute"])
    r.inputs.retain_bar_window(next_day, 0, [DAY, next_day], bars)
    for selector in (s1, s2):
        r.inputs.prepare_snapshot(
            next_day, DAY, next_cutoff, selector, Plugin({selector: "CFFEX.IF2503"}), {}, {}
        )
    signals = (
        {"signal": "a", "selector": s1, "as_of": next_stamp, "weight": 0.3},
        {"signal": "b", "selector": s2, "as_of": next_stamp, "weight": 0.2},
    )
    second = r.plan(next_day, [WeightDecision(next_stamp, (), signals)], result1.positions)
    assert second.opportunities[0][2] == {"CFFEX.IF2502", "CFFEX.IF2503"}
    result2 = engine.replay_target_day(
        trading_date=next_day,
        opportunities=second.opportunities,
        settlement_price=second.settlement_price,
        settlement_timestamp=second.settlement_timestamp,
        margin_rates=second.margin_rates,
    )
    assert [(f.symbol, f.offset) for f in result2.fills] == [
        ("CFFEX.IF2502", "CLOSE"),
        ("CFFEX.IF2503", "OPEN"),
    ]
    assert sum(f.fee for f in (*result1.fills, *result2.fills)) == pytest.approx(330)
    assert result2.capital == pytest.approx(3_000_000 - 330)


@pytest.mark.parametrize("replacement", ["CFFEX.IF2503", None], ids=["roll", "null"])
def test_next_open_exits_contract_filled_after_overnight_plan(replacement):
    from cost_stub import Costs
    from gateway_stub import gateway_engine

    old = "CFFEX.IF2502"
    selectors = ("CFFEX.IF*1", "CFFEX.IF@1")
    next_day = DAY + timedelta(days=1)
    calendar = [DAY, next_day]
    replay = prepared(dict.fromkeys(selectors, old), calendar)
    engine = gateway_engine(
        initial_capital=3_000_000,
        multiplier=300,
        margin_rate=0.1,
        cost_inputs=Costs(rate=0.0001, multiplier=300),
        gateway_inputs={"fill_timing": "next_open"},
    )

    def run(day, stamp, positions):
        signals = tuple(
            dict(signal(name, selector, 0.15), as_of=stamp)
            for name, selector in zip(("a", "b"), selectors, strict=True)
        )
        plan = replay.plan(
            day,
            [WeightDecision(stamp, (), signals)] if stamp is not None else [],
            positions,
            unfinished_contracts=engine.unfinished_contracts,
        )
        return engine.replay_target_day(
            trading_date=day,
            opportunities=plan.opportunities,
            contract_bars=plan.bars,
            settlement_price=plan.settlement_price,
            settlement_timestamp=plan.settlement_timestamp,
            margin_rates=plan.margin_rates,
            next_open=True,
        )

    first = run(DAY, STAMP.replace(hour=7, minute=0), ())
    assert not first.positions and not first.fills
    assert engine.unfinished_contracts == {old}
    bars = replay.inputs.load_bars(rows()["future-bar-minute"])
    replay.inputs.retain_bar_window(next_day, 0, calendar, bars)
    plugin = Plugin(dict.fromkeys(selectors, replacement))
    for selector in selectors:
        replay.inputs.prepare_snapshot(
            next_day, DAY, CUTOFF + timedelta(days=1), selector, plugin, {}, {}
        )
    second = run(next_day, STAMP + timedelta(days=1) if replacement else None, first.positions)
    expected = [(old, "OPEN"), (old, "CLOSE")]
    if replacement:
        expected.append((replacement, "OPEN"))
    assert [(fill.symbol, fill.offset) for fill in second.fills] == expected
    assert [(p.symbol, p.quantity) for p in second.positions] == (
        [(replacement, 1)] if replacement else []
    )
    assert not engine.unfinished_contracts


def test_fixed_contract_without_catalog_authority_fails_closed():
    r = prepared({"CFFEX.IF2502": "CFFEX.IF2502"})
    with pytest.raises(WeightStrategyError, match="authority receipt"):
        r.plan(DAY, [WeightDecision(STAMP, (), (signal("a", "CFFEX.IF2502", 0.3),))], ())
    assert not r.allocation.sizings


def replay_two_stamps(order="ab", *, cross_product=False, close_second=False, listed=False):
    events = rows()
    later = STAMP.replace(hour=7, minute=0)
    for row in events["future-bar-minute"]:
        if datetime.fromisoformat(row["timestamp"]) == later:
            row.update(open=3300.0, high=3300.0, low=3300.0, close=3300.0)
    if cross_product:
        for capability in ("future-bar-minute", "future-bar"):
            for row in events[capability]:
                if row["symbol"] == "CFFEX.IF2503":
                    row.update(symbol="CFFEX.IH2503", subject="IH")
                    if capability == "future-bar":
                        row["product"] = "IH"
    replay = FuturesDayPlanner(
        FuturesInputs(
            ("IF", "IH") if cross_product else ("IF",),
            "Asia/Shanghai",
            "instance",
            instance="instance",
        ),
        EpisodeSizing(3000000),
        CompositeWeightStrategy(),
    )
    replay.allocation.share(1)
    bars = replay.inputs.load(events, [DAY])
    replay.inputs.retain_bar_window(DAY, 0, [DAY], bars)
    selectors = {"a": "CFFEX.IF*1", "b": "CFFEX.IH*1" if cross_product else "CFFEX.IF*2"}
    contracts = {"a": "CFFEX.IF2502", "b": "CFFEX.IH2503" if cross_product else "CFFEX.IF2503"}
    plugin = Plugin({selectors[key]: contracts[key] for key in "ab"})
    for selector in selectors.values():
        replay.inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, selector, plugin, {}, {})

    def decide(stamp, keys):
        signals = tuple(
            {
                "signal": key,
                "as_of": stamp,
                "selector": selectors[key],
                "weight": 0.0 if close_second and stamp == later and key == "b" else 0.3,
            }
            for key in keys
        )
        return WeightDecision(stamp, (), signals)

    plan = replay.plan(DAY, [decide(STAMP, "ab"), decide(later, order)], ())
    assert len(plan.opportunities) == 4
    symbols = [[symbol for symbol, *_ in plan.opportunities[start : start + 2]] for start in (0, 2)]
    quantities = tuple(
        {symbol: quantity for symbol, quantity, *_ in plan.opportunities[start : start + 2]}
        for start in (0, 2)
    )
    return (*quantities, symbols) if listed else quantities


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_futures_slice_is_listed_in_product_order_whatever_the_strategy_order(order):
    # The engine admits in the order it is given, so the futures producer, not
    # the engine, fixes the stable product priority of one slice.
    _, _, listed = replay_two_stamps(order, cross_product=True, listed=True)
    assert listed == [["CFFEX.IF2502", "CFFEX.IH2503"]] * 2
    assert replay_two_stamps("ba", listed=True)[2] == [["CFFEX.IF2502", "CFFEX.IF2503"]] * 2


@pytest.mark.parametrize("order", ["ab", "ba"])
@pytest.mark.parametrize("cross_product", [False, True])
def test_unchanged_legs_keep_quantity(order, cross_product):
    initial, later = replay_two_stamps(order, cross_product=cross_product)
    assert sorted(initial.values()) == pytest.approx([1.0, 1.0])
    assert later == pytest.approx(initial)


def test_closing_a_leg_does_not_reprice_the_other():
    initial, later = replay_two_stamps("ba", close_second=True)
    assert later == pytest.approx({"CFFEX.IF2502": initial["CFFEX.IF2502"], "CFFEX.IF2503": 0.0})


@pytest.mark.parametrize("portfolio", ["fixed", "equal"])
@pytest.mark.parametrize("mode", ["null", "empty", "silent", "flat", "invalid"])
def test_composite_normal_null_exits_only_authorized_held_contract(
    tmp_path, monkeypatch, portfolio, mode
):
    import yaml
    from joseph_alpha._composite_strategy import CompositeWeightStrategy
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.exposure import FixedBudget
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot
    from test_batch_universe_wiring import _selector_config, _selector_data_with_null_on
    from test_batch_weights import env_builder, run
    from weight_stub import WeightStub

    data = _selector_data_with_null_on(None)
    for row in data["example-bars"]:
        row.update(known_at=row["timestamp"], subject="CFFEX.IF", symbol="CFFEX.IF")
    for capability in ("future-bar", "future-bar-minute"):
        for row in data[capability]:
            if "IF" not in row["symbol"]:
                continue
            row["subject"] = "CFFEX.IF"
            if capability == "future-bar":
                row["product"] = "CFFEX.IF"
                null_day = row["day"] == "2025-01-02" and mode in (
                    "null",
                    "empty",
                    "silent",
                    "invalid",
                )
                row["volume"] = 1 if mode == "flat" or null_day else 100
    path = _selector_config(env_builder(tmp_path, monkeypatch), data)
    config = yaml.safe_load(path.read_text())
    config["universe"] = {
        "symbols": [{"symbol": "CFFEX.IF*1"}],
        "filters": {"futures": {"min_volume": 5}},
    }
    config["strategies"][0]["params"] = {}
    config["accounts"][0]["fractional_diagnostic"] = False
    cls = FixedBudget if portfolio == "fixed" else EqualWeight
    config["portfolios"][0].update(klass=cls.__module__ + "." + cls.__name__, params={"gross": 0.6})
    config["strategies"].append(dict(config["strategies"][0], id="s2"))
    path.write_text(yaml.safe_dump(config))

    def publish(self, as_of, view, *, strategy_id):
        if as_of.day == 3 and mode == "silent":
            return None
        if strategy_id == "s2" or (as_of.day == 3 and mode == "empty"):
            return StrategySnapshot(strategy_id, as_of, ())
        return StrategySnapshot(
            strategy_id,
            as_of,
            (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 0.5, as_of),),
        )

    monkeypatch.setattr(WeightStub, "publish", publish, raising=False)
    monkeypatch.setattr(
        WeightStub,
        "build_composite_targets",
        CompositeWeightStrategy.build_composite_targets,
        raising=False,
    )
    monkeypatch.setattr(
        WeightStub, "describe", lambda self: {"name": "s", "parameters": {}}, raising=False
    )
    if mode == "invalid":
        from joseph_dal.futures_universe import FuturesUniverseFilter
        from joseph_dal.universe_filter import NormalNull, Resolved

        from joseph_mini.batch import BatchError

        original_resolve = FuturesUniverseFilter.resolve

        def invalid_resolved(self, *args, **kwargs):
            result = original_resolve(self, *args, **kwargs)
            return Resolved(None, result.receipt) if isinstance(result, NormalNull) else result

        monkeypatch.setattr(FuturesUniverseFilter, "resolve", invalid_resolved)
        with pytest.raises(BatchError, match="resolved selector requires"):
            run(tmp_path, path)
        assert not (tmp_path / "out" / "manifest.json").exists()
        return
    result = run(tmp_path, path)
    tables = result.instances["equal"].tables
    fills = tables["fills"].to_pylist()
    if mode == "flat":
        assert not fills
    else:
        assert [fill["offset"] for fill in fills] == ["OPEN", "CLOSE"]
        assert fills[0]["symbol"] == fills[1]["symbol"] == "CFFEX.IF2502"
        assert fills[0]["fill_quantity"] == fills[1]["fill_quantity"]
        assert not [
            p
            for p in tables["positions"].to_pylist()
            if p["trading_date"] == DAY + timedelta(days=1)
        ]


@pytest.mark.parametrize("field", ["selector", "instance", "day", "previous_day", "cutoff"])
def test_normal_null_rejects_mismatched_receipt_before_snapshot(field):
    from dataclasses import replace

    from joseph_mini.futures_inputs import FuturesInputs

    selector = "CFFEX.IF*1"

    class WrongReceipt:
        def resolve(self, day, previous, inputs, name, instance, config):
            receipt = Receipt(
                "futures", "rule", name, instance, (), (), day, previous, inputs["cutoff"], "1"
            )
            wrong = {
                "selector": "CFFEX.IF*2",
                "instance": "other",
                "day": day + timedelta(days=1),
                "previous_day": previous - timedelta(days=1),
                "cutoff": inputs["cutoff"] + timedelta(seconds=1),
            }
            return NormalNull("empty", replace(receipt, **{field: wrong[field]}))

    inputs = FuturesInputs(("IF",), "Asia/Shanghai", "instance", instance="instance")
    with pytest.raises(WeightStrategyError, match="receipt"):
        inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, selector, WrongReceipt(), {}, {})
    assert not inputs.selector_history()
