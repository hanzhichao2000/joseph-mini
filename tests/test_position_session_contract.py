from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest
from joseph_dal import CoverageCell

from joseph_mini.as_of import AsOfView, decision_view
from joseph_mini.daily_futures import _physical_matches_product
from joseph_mini.futures_host import FuturesHost

DAY = date(2025, 1, 3)


def test_verified_view_retains_trading_day_across_night_and_projection():
    at = datetime(2025, 1, 2, 13, 5, tzinfo=UTC)
    view = AsOfView(
        {},
        capabilities=set(),
        dated_capabilities=set(),
        as_of=at,
        day=DAY,
        calendar=(DAY,),
        lookback_sessions=0,
        verified_clock="future-bar-minute",
    )
    assert view.session_day == DAY
    assert decision_view(view, lambda *_: None).session_day == DAY


def test_shared_clock_preserves_separate_products_and_night_session():
    host = object.__new__(FuturesHost)
    host.sessions = [DAY]
    host.warmup_dates = []
    host.timezone = "Asia/Shanghai"
    host.clock = "spot-bar-minute"
    first = CoverageCell("spot-bar-minute", DAY, "CFFEX.IF", 5)
    second = CoverageCell("spot-bar-minute", DAY, "CFFEX.IC", 5)
    night = datetime(2025, 1, 2, 13, 5, tzinfo=UTC)
    later = datetime(2025, 1, 3, 2, 0, tzinfo=UTC)
    host.children = {
        "if": SimpleNamespace(
            products=("CFFEX.IF",), incremental_clock_request=lambda: ({first: (night,)}, {"close"})
        ),
        "ic": SimpleNamespace(
            products=("CFFEX.IC",),
            incremental_clock_request=lambda: ({second: (later,)}, {"close"}),
        ),
    }
    assert host.incremental_clock_request() == ({first: (night,), second: (later,)}, {"close"})
    host.children["if"].incremental_clock_request = lambda: (
        {first: (night.replace(tzinfo=None),)},
        {"close"},
    )
    with pytest.raises(ValueError, match="clocks do not align"):
        host.incremental_clock_request()


def test_physical_obligation_matches_product_without_selector_history():
    assert _physical_matches_product("CFFEX.IF2502", "CFFEX.IF")
    assert not _physical_matches_product("CFFEX.IC2502", "CFFEX.IF")
    assert not _physical_matches_product("CFFEX.IF%1", "CFFEX.IF")


def test_shared_host_checks_verified_session_instead_of_local_date():
    host = object.__new__(FuturesHost)
    host.clock = "spot-bar-minute"
    host.timezone = "Asia/Shanghai"
    host.sessions = [DAY]
    host._budget_from = {}
    host.children = {}
    host.held_selectors = set()
    host.selector_evidence = {}
    at = datetime(2025, 1, 2, 13, 5, tzinfo=UTC)
    view = SimpleNamespace(verified_clock=host.clock, session_day=DAY, rows=lambda _: [])
    assert host.decide_composite(at, view) == []
    with pytest.raises(ValueError, match="verified clock"):
        host.decide_composite(at, SimpleNamespace(verified_clock="other", session_day=DAY))
    with pytest.raises(ValueError, match="timezone-aware"):
        host.decide_composite(at.replace(tzinfo=None), view)
    with pytest.raises(ValueError, match="verified session day"):
        host.decide_composite(at, SimpleNamespace(verified_clock=host.clock))
    with pytest.raises(ValueError, match="verified session day"):
        host.decide_composite(
            at, SimpleNamespace(verified_clock=host.clock, session_day=date(2025, 1, 2))
        )


def test_physical_obligations_survive_two_sessions_without_selector_history():
    from joseph_mini.daily_futures import reconcile_held_selectors

    strategy = SimpleNamespace(
        universe=("CFFEX.IF%1", "CFFEX.IC%1"),
        products=("CFFEX.IF", "CFFEX.IC"),
        held_selectors={"CFFEX.IF%1", "CFFEX.IC%1"},
    )
    positions = [SimpleNamespace(symbol="CFFEX.IF2502", direction="LONG", quantity=1.0)]
    for day in (date(2025, 1, 3), date(2025, 1, 6)):
        reconcile_held_selectors(
            strategy, [], positions, {"CFFEX.IF2502"}, [], snapshot_history={}, day=day
        )
        assert strategy.held_selectors == {"CFFEX.IF%1"}
    reconcile_held_selectors(strategy, [], [], set(), [], snapshot_history={}, day=date(2025, 1, 7))
    assert strategy.held_selectors == set()


def test_unknown_physical_obligation_is_rejected():
    from joseph_mini.daily_futures import reconcile_held_selectors

    strategy = SimpleNamespace(
        universe=("CFFEX.IF%1",), products=("CFFEX.IF",), held_selectors=set()
    )
    with pytest.raises(ValueError, match="no declared product"):
        reconcile_held_selectors(
            strategy, [], [], {"CFFEX.IC2502"}, [], snapshot_history={}, day=DAY
        )


def test_each_opening_obligation_uses_its_own_bar_time():
    from joseph_mini.futures_plan import _opening_cutoffs

    first = datetime(2025, 1, 3, 1, 35, tzinfo=UTC)
    second = datetime(2025, 1, 3, 2, 0, tzinfo=UTC)
    early = SimpleNamespace(open_time=first)
    late = SimpleNamespace(open_time=second)
    opportunities = [
        ("CFFEX.IF2502", 1.0, {"CFFEX.IF2502"}, {"CFFEX.IF2502": early}),
        ("CFFEX.IC2502", 1.0, {"CFFEX.IC2502"}, {"CFFEX.IC2502": late}),
    ]
    cutoffs = _opening_cutoffs(DAY, opportunities, (), {}, lambda value: value)
    assert cutoffs == {"CFFEX.IF2502": first, "CFFEX.IC2502": second}
    with pytest.raises(ValueError, match="missing opening bar"):
        _opening_cutoffs(DAY, opportunities, ("CFFEX.IM2502",), {}, lambda value: value)


def test_same_product_obligation_requires_explicit_owner():
    from joseph_mini.daily_futures import reconcile_held_selectors

    strategy = SimpleNamespace(
        universe=("CFFEX.IF%1", "CFFEX.IF*1"),
        products=("CFFEX.IF", "CFFEX.IF"),
        held_selectors={"CFFEX.IF%1", "CFFEX.IF*1"},
    )
    position = SimpleNamespace(symbol="CFFEX.IF2502", direction="LONG", quantity=1.0)
    with pytest.raises(ValueError, match="explicit physical ownership"):
        reconcile_held_selectors(strategy, [], [position], set(), [], snapshot_history={}, day=DAY)


def test_only_current_declared_clock_row_triggers_its_leg():
    host = object.__new__(FuturesHost)
    host.clock = "spot-bar-minute"
    host.timezone = "Asia/Shanghai"
    host.sessions = [DAY]
    host._budget_from = {}
    host.held_selectors = set()
    host.selector_evidence = {}
    seen = []
    at = datetime(2025, 1, 3, 1, 35, tzinfo=UTC)
    later = datetime(2025, 1, 3, 2, 0, tzinfo=UTC)
    first = CoverageCell(host.clock, DAY, "CFFEX.IF-INDEX", 5)
    second = CoverageCell(host.clock, DAY, "CFFEX.IC-INDEX", 5)

    def child(product):
        def publish(stamp, view, *, strategy_id):
            seen.append((strategy_id, tuple(row["subject"] for row in view.rows(host.clock))))

        return SimpleNamespace(products=(product,), primary_instrument=product, publish=publish)

    host.children = {"if": child("CFFEX.IF"), "ic": child("CFFEX.IC")}
    host._clock_grids = {"if": {first: (at,)}, "ic": {second: (later,)}}
    rows = [
        {"day": DAY.isoformat(), "subject": "CFFEX.IF-INDEX", "timestamp": at},
        {"day": DAY.isoformat(), "subject": "CFFEX.IC-INDEX", "timestamp": at},
        {"day": DAY.isoformat(), "subject": "CFFEX.UNKNOWN", "timestamp": at},
        {"day": DAY.isoformat(), "subject": "CFFEX.IC-INDEX"},
    ]
    view = SimpleNamespace(verified_clock=host.clock, session_day=DAY, rows=lambda _: rows)
    assert host.decide_composite(at, view) == []
    assert seen == [("if", ("CFFEX.IF-INDEX",))]
    seen.clear()
    host.held_selectors = {"CFFEX.IF*1"}
    view.rows = lambda _: [{"day": DAY.isoformat(), "subject": "CFFEX.IF-INDEX"}]
    assert host.decide_composite(at, view) == []
    assert seen == []


def test_partial_roll_executes_over_two_sessions_until_old_position_clears():
    from test_batch_next_open import engine_bar, engine_day, make_engine

    old, new = "CFFEX.IF2502", "CFFEX.IF2503"
    engine = make_engine(capital=1000, gateway_inputs={"participation": 0.5})

    def pair(day, clock):
        return {symbol: engine_bar(day, clock, symbol) for symbol in (old, new)}

    initial = engine_day(
        engine,
        1,
        [
            (old, 3, {old}, {old: engine_bar(1, "10:00", old)}),
            (old, 3, {old}, {old: engine_bar(1, "11:00", old)}),
        ],
        [],
        symbols=(old, new),
    )
    assert next(p.quantity for p in initial.positions if p.symbol == old) == 3
    remaining = []
    results = []
    for day in (2, 3):
        close = engine_bar(day, "10:00", old).model_copy(update={"volume": 2.0})
        result = engine_day(
            engine,
            day,
            [
                (new, 3, {old, new}, pair(day, "09:35")),
                (new, 3, {old, new}, {old: close, new: engine_bar(day, "10:00", new)}),
            ],
            [],
            symbols=(old, new),
        )
        results.append(result)
        remaining.append(next((p.quantity for p in result.positions if p.symbol == old), 0))
    assert remaining == [2, 0]
    assert (
        sum(fill.fill_quantity for result in results for fill in result.fills if fill.symbol == old)
        == 3
    )


def test_shared_host_reuses_only_untouched_leg_evidence_in_same_session():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    first = datetime(2025, 1, 3, 1, 35, tzinfo=UTC)
    second = datetime(2025, 1, 3, 1, 40, tzinfo=UTC)
    following = date(2025, 1, 6)
    third = datetime(2025, 1, 6, 1, 35, tzinfo=UTC)
    called = []

    def leg(product):
        selector = f"CFFEX.{product}*1"

        def publish(at, view, *, strategy_id):
            called.append((strategy_id, at))
            return StrategySnapshot(
                strategy_id, at, (StrategyIntent(strategy_id, selector, 1, 1, 1, at),)
            )

        return SimpleNamespace(
            products=(f"CFFEX.{product}",),
            primary_instrument=selector,
            clock="spot-bar-minute",
            timezone="Asia/Shanghai",
            decision_timing="next_close",
            lookback_sessions=0,
            warmup_sessions=0,
            planning="calendar",
            session_admission=False,
            target_kind="weights",
            build_targets=None,
            build_composite_targets=None,
            plan=lambda *_: None,
            publish=publish,
            selection_evidence=lambda at, view: {selector: {"selector": selector}},
        )

    host = FuturesHost({"if": leg("IF"), "ic": leg("IC")}, EqualWeight(gross=1))
    host.plan([DAY, following], [])
    if_cell = CoverageCell(host.clock, DAY, "CFFEX.IF-index", 5)
    ic_cell = CoverageCell(host.clock, DAY, "CFFEX.IC-index", 5)
    if_next = CoverageCell(host.clock, following, "CFFEX.IF-index", 5)
    host._clock_grids = {
        "if": {if_cell: (first, second), if_next: (third,)},
        "ic": {ic_cell: (first,)},
    }

    def view(day, at, subjects):
        return SimpleNamespace(
            verified_clock=host.clock,
            session_day=day,
            rows=lambda _: [
                {"day": day.isoformat(), "timestamp": at, "subject": subject}
                for subject in subjects
            ],
        )

    assert (
        len(host.decide_composite(first, view(DAY, first, (if_cell.symbol, ic_cell.symbol)))) == 2
    )
    second_result = host.decide_composite(second, view(DAY, second, (if_cell.symbol,)))
    assert [item["selector"] for item in second_result] == ["CFFEX.IF*1"]
    assert called == [("if", first), ("ic", first), ("if", second)]
    assert set(host.selector_evidence) == {"CFFEX.IF*1", "CFFEX.IC*1"}
    third_result = host.decide_composite(third, view(following, third, (if_next.symbol,)))
    assert [item["selector"] for item in third_result] == ["CFFEX.IF*1"]
    assert set(host.selector_evidence) == {"CFFEX.IF*1"}


def _selection_with_old_physical_contract(*, evidence=True):
    from types import SimpleNamespace

    previous, day = date(2025, 1, 2), date(2025, 1, 3)
    cutoff = datetime.fromisoformat("2025-01-03T07:00:00+00:00")
    selector = "SHFE.ag%1"
    strategy = SimpleNamespace(
        products=("SHFE.ag",),
        universe=(selector,),
        selector_evidence=(
            {
                selector: {
                    "selector": selector,
                    "product": "SHFE.ag",
                    "physical_symbol": "SHFE.ag2503",
                }
            }
            if evidence
            else {}
        ),
    )
    from joseph_mini.futures_inputs import FuturesInputs

    replay = FuturesInputs((), "UTC", "fixture")
    return previous, day, cutoff, selector, strategy, replay


def test_old_physical_position_does_not_require_historical_selector_snapshot():
    from joseph_mini.daily_futures import selection_day_decisions
    from joseph_mini.weight_types import WeightDecision

    previous, day, cutoff, selector, strategy, replay = _selection_with_old_physical_contract()
    decision = WeightDecision(cutoff, (), ({"selector": selector},))
    carried = {"SHFE.ag2502"}
    snapshots = {}
    selected = selection_day_decisions(
        day, (previous, day), cutoff, strategy, replay, ([decision], {}), carried, snapshots
    )
    assert selected.selector == selector and selected.contract == "SHFE.ag2503"
    assert carried == {"SHFE.ag2502"}
    assert snapshots[day] == (selected,)
    assert replay._selector_snapshots[(day, selector)] == selected


def test_no_decision_with_old_physical_position_needs_no_selector_history():
    from joseph_mini.daily_futures import selection_day_decisions

    previous, day, cutoff, _, strategy, replay = _selection_with_old_physical_contract(
        evidence=False
    )
    carried = {"SHFE.ag2502"}
    snapshots = {}
    assert (
        selection_day_decisions(
            day, (previous, day), cutoff, strategy, replay, ([], {}), carried, snapshots
        )
        is None
    )
    assert carried == {"SHFE.ag2502"}
    assert not snapshots and not replay._selector_snapshots and not replay._daily_snapshots


@pytest.mark.parametrize("contract", ["SHFE.au2502", "SHFE.ag2513", "SHFE.ag"])
def test_unknown_or_invalid_physical_position_rejected(contract):
    from joseph_mini.daily_futures import selection_day_decisions

    previous, day, cutoff, _, strategy, replay = _selection_with_old_physical_contract()
    with pytest.raises(ValueError, match="held contract .* has no declared product"):
        selection_day_decisions(
            day, (previous, day), cutoff, strategy, replay, ([], {}), {contract}, {}
        )


def test_new_target_still_requires_named_selector_evidence_with_old_position():
    from joseph_mini.daily_futures import selection_day_decisions
    from joseph_mini.weight_types import WeightDecision

    previous, day, cutoff, selector, strategy, replay = _selection_with_old_physical_contract(
        evidence=False
    )
    decision = WeightDecision(cutoff, (), ({"selector": selector},))
    with pytest.raises(ValueError, match=r"SHFE\.ag%1"):
        selection_day_decisions(
            day, (previous, day), cutoff, strategy, replay, ([decision], {}), {"SHFE.ag2502"}, {}
        )
