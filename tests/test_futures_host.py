"""Exercise the shared portfolio through physical futures sizing."""

from datetime import UTC, date, datetime
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from joseph_alpha import WeightStrategy
from joseph_dal import FUTURE_BAR, FUTURE_CONTRACT_CATALOG, SPOT_BAR_MINUTE
from test_batch_weights import rows
from test_composite_multiselector import CUTOFF, DAY, PREVIOUS, STAMP, Plugin

from joseph_mini.futures_host import FuturesHost
from joseph_mini.futures_inputs import FuturesInputs
from joseph_mini.futures_plan import FuturesDayPlanner
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weight_types import WeightDecision


@pytest.fixture(autouse=True)
def explicit_clock_rows_for_legacy_host_unit_views(monkeypatch):
    """These composition tests model one shared event for every declared leg."""
    from zoneinfo import ZoneInfo

    from joseph_dal import CoverageCell

    original = FuturesHost.decide_composite

    def decide(host, as_of, view):
        if isinstance(view, SimpleNamespace):
            session_day = as_of.astimezone(ZoneInfo(host.timezone)).date()
            view.session_day = session_day
            rows_fn = getattr(view, "rows", lambda _: [])
            source_rows = list(rows_fn(host.clock))
            rows = [dict(row, day=session_day.isoformat(), timestamp=as_of) for row in source_rows]
            subjects = {row.get("subject") for row in rows}
            host._clock_grids = {}
            for key, child in host.children.items():
                grid = {}
                for product in child.products:
                    if product not in subjects:
                        rows.append(
                            {"day": session_day.isoformat(), "timestamp": as_of, "subject": product}
                        )
                        subjects.add(product)
                    interval = 5 if host.clock in ("spot-bar-minute", "future-bar-minute") else None
                    cell = CoverageCell(host.clock, session_day, product, interval)
                    grid[cell] = (as_of,)
                host._clock_grids[key] = grid, {session_day: list(grid)}
            view.rows = lambda capability: rows if capability == host.clock else rows_fn(capability)
        return original(host, as_of, view)

    monkeypatch.setattr(FuturesHost, "decide_composite", decide)


@pytest.mark.parametrize("same_product", [True, False])
def test_ordinary_host_composes_one_cross_product_snapshot(same_product):
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot
    from joseph_dal import CoverageCell

    class Strategy(WeightStrategy):
        products = ("SHFE.ag", "SHFE.au")
        primary_instrument = "SHFE.ag%1"
        additional_instruments = ("SHFE.au%1",)
        timezone = "Asia/Shanghai"
        clock = FUTURE_BAR
        planning = "calendar"
        decision_timing = "next_close"

        def demands(self, start, end):
            return [CoverageCell(FUTURE_BAR, start, product) for product in self.products]

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, as_of, view, *, strategy_id):
            return StrategySnapshot(
                strategy_id,
                as_of,
                (
                    StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),
                    StrategyIntent(strategy_id, self.additional_instruments[0], 2, -1, 1, as_of),
                ),
            )

    from joseph_mini.batch_config import BatchConfig
    from joseph_mini.futures_host import bind_futures

    config = BatchConfig.model_validate(
        {
            "start": "2025-01-02",
            "end": "2025-01-03",
            "portfolios": [{"id": "p", "klass": "joseph_alpha.components.EqualWeight"}],
            "accounts": [{"id": "main", "initial_capital": 3_000_000}],
            "strategies": [
                {"id": "s", "portfolio": "p", "accounts": ["main"], "klass": "Strategy"}
            ],
            "dal": {"cache_dir": "cache", "sources": {FUTURE_BAR: ["fixture"]}},
            "trading_gateway": {"params": {"fill_timing": "next_close", "bar_class": "daily"}},
        }
    )
    second = "SHFE.ag*1" if same_product else "SHFE.au%1"
    if same_product:
        config = BatchConfig.model_validate(
            {
                **config.model_dump(exclude_unset=True),
                "universe": {
                    "symbols": [{"symbol": "SHFE.ag%1"}, {"symbol": second}],
                    "allow_duplicate_products": True,
                },
            }
        )
    bound, hosts = bind_futures(config, [], {"Strategy": Strategy})
    host = hosts["p"]
    assert bound.strategies[0].klass == "joseph_mini.futures_host.FuturesHost"
    assert isinstance(host.portfolio, EqualWeight)
    assert {cell.capability_id for cell in host.demands(DAY, DAY)} == {FUTURE_BAR}
    host.plan([DAY], [])
    view = SimpleNamespace(verified_clock=host.clock, session_day=DAY, rows=lambda clock: [])
    assert [(item["selector"], item["weight"]) for item in host.decide_composite(STAMP, view)] == [
        ("SHFE.ag%1", 0.5),
        (second, -0.5),
    ]
    assert [record["inputs"]["rank"] for record in host.decisions] == [1, 2]
    assert [record["inputs"]["contributions"][0]["source"] for record in host.decisions] == [
        "s",
        "s",
    ]


def test_native_host_composes_one_cross_product_snapshot():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.composition import Contribution, LogicalTarget, PortfolioDecision
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class NativeRole(WeightStrategy):
        products = ("SHFE.ag", "SHFE.au")
        primary_instrument = "SHFE.ag%1"
        additional_instruments = ("SHFE.au%1",)
        timezone = "Asia/Shanghai"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"

        def decide(self, as_of, view):
            raise AssertionError("must consume published snapshots")

        def selection_evidence(self, as_of, view):
            return {
                name: {"selector": name}
                for name in (self.primary_instrument, *self.additional_instruments)
            }

        def publish(self, as_of, view, *, strategy_id):
            assert {r["subject"] for r in view.rows("future-bar")} == set(self.products)
            if getattr(self, "mode", "positions") == "no_update":
                return None
            if getattr(self, "mode", "positions") == "exit":
                return StrategySnapshot(strategy_id, as_of, ())
            return StrategySnapshot(
                strategy_id,
                as_of,
                (
                    StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),
                    StrategyIntent(strategy_id, self.additional_instruments[0], 2, -1, 1, as_of),
                ),
            )

    strategy = NativeRole()
    host = FuturesHost({"native": strategy}, EqualWeight(gross=1))
    host.plan([DAY], [])
    view = SimpleNamespace(
        verified_clock=host.clock,
        session_day=DAY,
        rows=lambda clock: [{"subject": "SHFE.ag"}, {"subject": "SHFE.au"}, {"subject": "DCE.i"}],
    )
    result = host.decide_composite(STAMP, view)
    assert [(item["selector"], item["weight"]) for item in result] == [
        ("SHFE.ag%1", 0.5),
        ("SHFE.au%1", -0.5),
    ]
    assert set(host.selector_evidence) == set(host.universe)
    valid_portfolio = host.portfolio
    latest, decisions = host.latest.copy(), host.decisions.copy()

    class ForgedPortfolio:
        def compose(self, snapshots, *, as_of, universe):
            return PortfolioDecision(
                as_of,
                0.5,
                (LogicalTarget(1, "SHFE.ag%1", 0.5, (Contribution("other", 1, 1, 1),)),),
            )

    host.portfolio = ForgedPortfolio()
    with pytest.raises(ValueError, match="invalid portfolio output"):
        host.decide_composite(STAMP, view)
    assert host.latest == latest and host.decisions == decisions
    host.portfolio = valid_portfolio
    strategy.mode = "no_update"
    assert host.decide_composite(STAMP, view) == []
    strategy.mode = "exit"
    host.held_selectors = set(host.universe)
    assert [item["weight"] for item in host.decide_composite(STAMP, view)] == [0, 0]
    assert host.incremental_clock_request() is None
    dated = NativeRole()
    dated.budget_from = DAY
    listed = FuturesHost({"native": dated}, EqualWeight(gross=1))
    listed.plan([DAY], [])
    assert listed.has_listing_budget
    assert listed._budget_from == {selector: DAY for selector in listed.universe}
    with pytest.raises(ValueError, match="missing current listing evidence"):
        listed.decide_composite(STAMP, view)


def test_native_failed_decision_preserves_all_host_state_and_retry():
    from copy import deepcopy

    from joseph_alpha.components import EqualWeight
    from joseph_alpha.composition import LogicalTarget
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class NativeRole(WeightStrategy):
        products = ("SHFE.ag", "SHFE.au")
        primary_instrument = "SHFE.ag%1"
        additional_instruments = ("SHFE.au%1",)
        timezone = "UTC"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"
        include_held = False

        def decide(self, as_of, view):
            raise AssertionError("must consume published snapshots")

        def publish(self, as_of, view, *, strategy_id):
            intent = StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of)
            return StrategySnapshot(strategy_id, as_of, (intent,))

        def selection_evidence(self, as_of, view):
            evidence = {self.primary_instrument: {"selector": self.primary_instrument}}
            if self.include_held:
                evidence[self.additional_instruments[0]] = {
                    "selector": self.additional_instruments[0]
                }
            return evidence

    first, second = date(2025, 1, 3), date(2025, 1, 10)
    strategy = NativeRole()
    host = FuturesHost({"native": strategy}, EqualWeight(gross=1))
    host.plan([first, second], [])

    def view(day, valid=True):
        return SimpleNamespace(
            verified_clock=host.clock,
            session_day=day,
            rows=lambda clock: [
                {
                    "day": day.isoformat(),
                    "subject": None,
                    "is_decision_day": valid,
                    "next_trading_day": "2025-01-06" if day == first else "2025-01-13",
                }
            ],
        )

    host.decide_composite(datetime(2025, 1, 3, 18, tzinfo=UTC), view(first))
    host.held_selectors = {strategy.additional_instruments[0]}
    before = deepcopy((host.latest, host.selector_evidence, host.decisions, host._day, host._index))
    stamp = datetime(2025, 1, 10, 18, tzinfo=UTC)
    with pytest.raises(ValueError, match="missing selection evidence"):
        host.decide_composite(stamp, view(second))
    assert (host.latest, host.selector_evidence, host.decisions, host._day, host._index) == before
    valid_portfolio = host.portfolio
    host.held_selectors = set()
    host.portfolio = SimpleNamespace(
        compose=lambda snapshots, *, as_of, universe: SimpleNamespace(
            as_of=as_of, targets=(LogicalTarget(1, "SHFE.au%1", 0, ()),)
        )
    )
    with pytest.raises(ValueError, match="missing selection evidence"):
        host.decide_composite(stamp, view(second))
    assert (host.latest, host.selector_evidence, host.decisions, host._day, host._index) == before
    host.portfolio = valid_portfolio
    host.held_selectors = {strategy.additional_instruments[0]}
    strategy.include_held = True
    targets = host.decide_composite(stamp, view(second, False))
    assert [(target["selector"], target["weight"]) for target in targets] == [
        ("SHFE.ag%1", 1.0),
        ("SHFE.au%1", 0.0),
    ]
    assert [row["decision_id"] for row in host.decisions[-2:]] == [
        "2025-01-10#0",
        "2025-01-10#1",
    ]


def test_native_mixed_updates_are_rejected_before_evidence_or_composition():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    as_of = datetime(2025, 1, 3, 18, tzinfo=UTC)
    evidence_calls = []

    def child(product):
        selector = f"SHFE.{product}%1"
        item = SimpleNamespace(
            products=(f"SHFE.{product}",),
            primary_instrument=selector,
            clock="future-bar",
            timezone="UTC",
            decision_timing="next_close",
            lookback_sessions=0,
            warmup_sessions=0,
            build_targets=None,
            build_composite_targets=None,
            planning="calendar",
            session_admission=False,
            target_kind="weights",
            update=True,
            plan=lambda *args: None,
        )

        def publish(stamp, view, *, strategy_id):
            if not item.update:
                return None
            return StrategySnapshot(
                strategy_id, stamp, (StrategyIntent(strategy_id, selector, 1, 1, 1, stamp),)
            )

        def selection_evidence(stamp, view):
            evidence_calls.append(selector)
            return {selector: {"selector": selector}}

        item.publish = publish
        item.selection_evidence = selection_evidence
        return item

    a, b = child("ag"), child("au")
    portfolio = EqualWeight(gross=1)
    portfolio.compose = Mock(wraps=portfolio.compose)
    host = FuturesHost({"a": a, "b": b}, portfolio)
    host.plan([as_of.date(), date(2025, 1, 10)], [])
    view = SimpleNamespace(
        verified_clock=host.clock,
        session_day=as_of.date(),
        rows=lambda clock: [
            {
                "day": "2025-01-03",
                "subject": None,
                "is_decision_day": True,
                "next_trading_day": "2025-01-06",
            }
        ],
    )
    b.update = False
    with pytest.raises(ValueError, match="synchronized updates"):
        host.decide_composite(as_of, view)
    assert not evidence_calls and portfolio.compose.call_count == 0
    assert host.latest == {} and host.selector_evidence == {} and host.decisions == []
    assert host._day is None and host._index == 0
    a.update = False
    assert host.decide_composite(as_of, view) == []
    assert not evidence_calls and portfolio.compose.call_count == 0
    a.update = b.update = True
    assert len(host.decide_composite(as_of, view)) == 2
    assert len(evidence_calls) == 2 and portfolio.compose.call_count == 1
    from copy import deepcopy
    from datetime import timedelta

    before = deepcopy((host.latest, host.selector_evidence, host.decisions, host._day, host._index))
    b.update = False
    next_view = SimpleNamespace(
        verified_clock=host.clock,
        session_day=as_of.date(),
        rows=lambda clock: [
            {
                "day": "2025-01-10",
                "subject": None,
                "is_decision_day": True,
                "next_trading_day": "2025-01-13",
            }
        ],
    )
    with pytest.raises(ValueError, match="synchronized updates"):
        host.decide_composite(as_of + timedelta(days=7), next_view)
    assert (host.latest, host.selector_evidence, host.decisions, host._day, host._index) == before
    assert len(evidence_calls) == 2 and portfolio.compose.call_count == 1
    b.update = True
    assert len(host.decide_composite(as_of + timedelta(days=7), next_view)) == 2
    assert [record["decision_id"] for record in host.decisions[-2:]] == [
        "2025-01-10#0",
        "2025-01-10#1",
    ]


@pytest.mark.skipif(find_spec("joseph_alpha.exposure") is None, reason="requires Alpha portfolios")
@pytest.mark.parametrize(
    "policy, weights",
    [
        ("FixedBudget", [0.06, -0.03, 0.06, 0.0]),
        ("EqualWeight", [0.3, -0.3, 0.6, 0.0]),
    ],
)
def test_shared_portfolio_sizes_both_legs_once_and_releases_the_short(policy, weights):
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.exposure import FixedBudget
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class Leg(WeightStrategy):
        name = "leg"
        products = ("IF",)
        timezone = "Asia/Shanghai"
        clock = SPOT_BAR_MINUTE
        planning = "calendar"

        def __init__(self, product):
            super().__init__()
            self.products = (product,)
            self.primary_instrument = f"CFFEX.{product}*1"

        def decide(self, as_of, view):
            raise AssertionError("must consume published snapshots")

        def publish(self, as_of, view, *, strategy_id):
            (row,) = view.rows(self.clock)
            assert row["subject"] == self.products[0]
            if as_of != STAMP:
                return None if strategy_id == "a" else StrategySnapshot(strategy_id, as_of, ())
            direction, strength = (1, 0.2) if strategy_id == "a" else (-1, 0.1)
            intent = StrategyIntent(
                strategy_id, self.primary_instrument, 1, direction, strength, as_of
            )
            return StrategySnapshot(strategy_id, as_of, (intent,))

    portfolio = (FixedBudget if policy == "FixedBudget" else EqualWeight)(gross=0.6)
    portfolio.compose = Mock(wraps=portfolio.compose)
    host = FuturesHost({"a": Leg("IF"), "b": Leg("IH")}, portfolio)
    host.plan([DAY], [])
    view = SimpleNamespace(
        verified_clock=host.clock,
        session_day=DAY,
        rows=lambda clock: [{"subject": "IF"}, {"subject": "IH"}],
    )
    decisions = []
    for stamp in (STAMP, STAMP.replace(hour=7, minute=0)):
        signals = host.decide_composite(stamp, view)
        assert [s["signal"] for s in signals] == ["a", "b"]
        decisions.append(WeightDecision(stamp, (), tuple(signals)))
        assert portfolio.compose.call_count == len(decisions)
    assert [d["weight"] for d in host.decisions] == pytest.approx(weights)
    assert host.decisions[2]["inputs"]["contributions"] == [
        {"source": "a", "rank": 1, "direction": 1, "strength": 0.2}
    ]
    assert not host.decisions[3]["inputs"]["contributions"]

    events = rows()
    for capability in ("future-bar-minute", "future-bar"):
        for row in events[capability]:
            if row["symbol"] == "CFFEX.IF2503":
                row.update(symbol="CFFEX.IH2503", subject="IH")
                if capability == "future-bar":
                    row["product"] = "IH"
    replay = FuturesDayPlanner(
        FuturesInputs(host.products, host.timezone, "main", instance="main"),
        EpisodeSizing(3000000),
        host,
    )
    replay.allocation.share(1)
    replay.inputs.retain_bar_window(DAY, 0, [DAY], replay.inputs.load(events, [DAY]))
    contracts = ["CFFEX.IF2502", "CFFEX.IH2503"]
    plugin = Plugin(dict(zip(host.universe, contracts, strict=True)))
    for selector in host.universe:
        replay.inputs.prepare_snapshot(DAY, PREVIOUS, CUTOFF, selector, plugin, {}, {})
    plan = replay.plan(DAY, decisions, ())
    assert [o[0] for o in plan.opportunities] == contracts * 2
    assert [o[1] for o in plan.opportunities] == pytest.approx(
        [weight * 3_000_000 / (3000 * 300) for weight in weights]
    )
    assert portfolio.compose.call_count == 2


def test_shared_account_checks_both_source_ids_and_the_single_ledger():
    from joseph_mini.batch_results import _validate_account_details

    sources = {"a": {}, "b": {}}
    record = {
        "instance_id": "combined",
        "portfolio": "combined",
        "execution_scope": "shared_portfolio",
        "identity": {"parameters": sources},
        "account": "main",
    }
    config = {
        "accounts": [{"id": "main"}],
        "portfolios": [{"id": "combined", "klass": "joseph_alpha.exposure.FixedBudget"}],
        "strategies": [
            {"id": key, "portfolio": "combined", "accounts": ["main"]} for key in sources
        ],
    }
    day = DAY.isoformat()
    run = {
        "configuration": config,
        "strategies": [record],
        "account_daily": [{"account": "main", "trading_date": day}],
    }
    daily = {"combined": [day]}
    _validate_account_details(run, daily)
    del sources["a"]
    with pytest.raises(ValueError, match="shared portfolio sources"):
        _validate_account_details(run, daily)
    sources["a"] = {}
    run["account_daily"] = []
    with pytest.raises(ValueError):
        _validate_account_details(run, daily)


def test_listed_budget_changes_weights_and_preserves_normal_exit(monkeypatch):
    from datetime import date, datetime, timedelta

    from joseph_alpha.exposure import FixedBudget
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class Leg(WeightStrategy):
        products = ("IF",)
        clock = SPOT_BAR_MINUTE
        timezone = "UTC"
        planning = "calendar"

        def decide(self, as_of, view):
            raise AssertionError

        def __init__(self, product, start=None):
            super().__init__()
            self.products = (product,)
            self.primary_instrument = f"CFFEX.{product}*1"
            self.budget_from = start
            self.direction = 1

        def publish(self, as_of, view, *, strategy_id):
            if self.direction is None:
                return None
            intents = (
                ()
                if self.direction == 0
                else (
                    StrategyIntent(
                        strategy_id, self.primary_instrument, 1, self.direction, 1, as_of
                    ),
                )
            )
            return StrategySnapshot(strategy_id, as_of, intents)

    start = date(2022, 7, 22)
    legs = {p: Leg(p, start if p == "IM" else None) for p in ("IF", "IC", "IM")}
    host = FuturesHost(legs, FixedBudget(gross=1.0))
    host.plan([date(2022, 7, 21), start, date(2022, 7, 25)], [])
    view = SimpleNamespace(verified_clock=host.clock, session_day=DAY)
    known = datetime(2022, 7, 19, 9, tzinfo=UTC)
    row = {
        "product": "CFFEX.IM",
        "symbol": "IM2208.CFE",
        "listing_date": start,
        "maturity_date": date(2022, 8, 19),
        "known_at": known,
        "field_known_at": dict.fromkeys(
            ("product", "symbol", "listing_date", "maturity_date"), known
        ),
    }
    monkeypatch.setattr(
        "joseph_dal.universe_filter.admitted_catalog",
        lambda catalog, cell, cutoff: ([row], ["catalog-id"]),
    )

    def bind(day, im_contract):
        receipt = SimpleNamespace(plugin="futures", input_identities=["catalog-id"])
        snapshots = tuple(
            SimpleNamespace(
                selector=legs[p].primary_instrument,
                contract=("contract" if p != "IM" or im_contract else None),
                day=day,
                previous_day=day - timedelta(days=1),
                cutoff=datetime(day.year, day.month, day.day, 1, tzinfo=UTC),
                receipt=receipt,
                reason="no eligible contracts",
            )
            for p in legs
        )
        cell = SimpleNamespace(
            capability_id=FUTURE_CONTRACT_CATALOG, day=day - timedelta(days=1), symbol="CFFEX.IM"
        )
        host.bind_members(snapshots, {"CFFEX.IM*1": (object(), (cell,))})
        return datetime(day.year, day.month, day.day, 1, tzinfo=UTC)

    before = bind(date(2022, 7, 21), False)
    assert [s["weight"] for s in host.decide_composite(before, view)] == pytest.approx([0.5, 0.5])
    first = bind(start, False)
    assert [s["weight"] for s in host.decide_composite(first, view)] == pytest.approx(
        [1 / 3, 1 / 3]
    )
    after = bind(date(2022, 7, 25), True)
    legs["IM"].direction = 0
    assert [s["weight"] for s in host.decide_composite(after, view)] == pytest.approx(
        [1 / 3, 1 / 3, 0]
    )
    legs["IM"].direction = -1
    assert [s["weight"] for s in host.decide_composite(after, view)] == pytest.approx(
        [1 / 3, 1 / 3, -1 / 3]
    )
    legs["IM"].direction = 0
    assert [s["weight"] for s in host.decide_composite(after, view)] == pytest.approx(
        [1 / 3, 1 / 3, 0]
    )
    for leg in legs.values():
        leg.direction = None
    assert host.decide_composite(after, view) == []


def test_listed_budget_rejects_invalid_dates_and_missing_evidence():
    from datetime import date

    from joseph_alpha import WeightStrategy

    from joseph_mini.batch_config import ConfigError
    from joseph_mini.batch_providers import BatchError

    class Leg(WeightStrategy):
        products = ("IF",)
        primary_instrument = "IF"
        clock = SPOT_BAR_MINUTE
        timezone = "UTC"
        planning = "calendar"

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, *args, **kwargs):
            return None

    leg = Leg()
    leg.budget_from = "2022-07-22"
    with pytest.raises(ConfigError, match="budget_from requires a date"):
        FuturesHost({"a": leg}, object())
    leg.budget_from = date(2022, 7, 22)
    host = FuturesHost({"a": leg}, object())
    with pytest.raises(BatchError, match="missing composite instrument resolution"):
        host.bind_members((SimpleNamespace(selector="IF", contract=None, day=leg.budget_from),), {})
    with pytest.raises(BatchError, match="ranked contract conflicts"):
        host.bind_members(
            (SimpleNamespace(selector="IF", contract="IF2207", day=leg.budget_from),), {}
        )
    other = Leg()
    other.budget_from = date(2022, 7, 23)
    with pytest.raises(ConfigError, match="conflicting budget_from dates"):
        FuturesHost({"a": leg, "b": other}, object())


@pytest.mark.parametrize("listing", [None, date(2022, 7, 25)])
def test_unranked_member_reserves_cash_without_claiming_a_listed_contract(monkeypatch, listing):
    from datetime import datetime

    from joseph_alpha.exposure import FixedBudget
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot
    from joseph_dal.coverage import CoverageCell

    class Leg(WeightStrategy):
        products = ("IF",)
        clock = SPOT_BAR_MINUTE
        timezone = "UTC"
        planning = "calendar"

        def __init__(self, product):
            super().__init__()
            self.products = (product,)
            self.primary_instrument = f"CFFEX.{product}*1"
            self.budget_from = date(2022, 7, 22) if product == "IM" else None

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, as_of, view, *, strategy_id):
            return StrategySnapshot(
                strategy_id,
                as_of,
                (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),),
            )

    day, previous = date(2022, 7, 22), date(2022, 7, 21)
    cutoff = datetime(2022, 7, 22, 1, tzinfo=UTC)
    known = datetime(2022, 7, 21, 9, tzinfo=UTC)
    legs = {p: Leg(p) for p in ("IF", "IC", "IM")}
    host = FuturesHost(legs, FixedBudget(gross=1))
    host.plan([day], [])
    receipt = SimpleNamespace(plugin="futures", input_identities=("catalog-id",))
    snapshots = tuple(
        SimpleNamespace(
            selector=leg.primary_instrument,
            day=day,
            previous_day=previous,
            cutoff=cutoff,
            contract=None if product == "IM" else product + "2208",
            reason="no eligible contracts",
            receipt=receipt,
        )
        for product, leg in legs.items()
    )
    catalog = []
    if listing is not None:
        catalog.append(
            {
                "product": "CFFEX.IM",
                "symbol": "IM2208.CFE",
                "listing_date": listing,
                "maturity_date": date(2022, 8, 19),
                "known_at": known,
                "field_known_at": dict.fromkeys(
                    ("product", "symbol", "listing_date", "maturity_date"), known
                ),
            }
        )
    monkeypatch.setattr(
        "joseph_dal.universe_filter.admitted_catalog",
        lambda *args: (catalog, ("catalog-id",)),
    )
    cell = CoverageCell(FUTURE_CONTRACT_CATALOG, previous, "CFFEX.IM")
    host.bind_members(snapshots, {"CFFEX.IM*1": (object(), (cell,))})
    decisions = host.decide_composite(
        cutoff, SimpleNamespace(verified_clock=host.clock, session_day=DAY)
    )
    assert [item["selector"] for item in decisions] == ["CFFEX.IF*1", "CFFEX.IC*1"]
    assert [item["weight"] for item in decisions] == pytest.approx([1 / 3, 1 / 3])
    assert host._budget == ("CFFEX.IF*1", "CFFEX.IC*1", "CFFEX.IM*1")
    assert "IM" not in host.latest

    from joseph_mini.batch_providers import BatchError

    malformed = "CFFEX.IM*1*1"
    legs["IM"].primary_instrument = malformed
    malformed_host = FuturesHost(legs, FixedBudget(gross=1))
    malformed_host.plan([day], [])
    malformed_snapshots = (
        *snapshots[:2],
        SimpleNamespace(**{**vars(snapshots[2]), "selector": malformed}),
    )
    malformed_cell = CoverageCell(FUTURE_CONTRACT_CATALOG, previous, "CFFEX.IM*1")
    with pytest.raises(BatchError, match="missing composite instrument resolution"):
        malformed_host.bind_members(malformed_snapshots, {malformed: (object(), (malformed_cell,))})

    legacy = CoverageCell("contract-catalog", previous, "CFFEX.IM")
    with pytest.raises(BatchError, match="missing composite instrument resolution"):
        host.bind_members(snapshots, {"CFFEX.IM*1": (object(), (legacy,))})
    assert host._budget == ("CFFEX.IF*1", "CFFEX.IC*1", "CFFEX.IM*1")

    if catalog:
        catalog[0]["field_known_at"]["listing_date"] = datetime(2022, 7, 22, 9, tzinfo=UTC)
        with pytest.raises(BatchError, match="missing composite instrument resolution"):
            host.bind_members(snapshots, {"CFFEX.IM*1": (object(), (cell,))})

    def incomplete(*args):
        raise ValueError("incomplete admitted catalog")

    monkeypatch.setattr("joseph_dal.universe_filter.admitted_catalog", incomplete)
    from joseph_mini.batch_providers import BatchError

    with pytest.raises(BatchError, match="missing composite instrument resolution"):
        host.bind_members(snapshots, {"CFFEX.IM*1": (object(), (cell,))})


def test_native_snapshot_evidence_uses_published_decision_view():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class Native(WeightStrategy):
        products = ("SHFE.ag",)
        primary_instrument = "SHFE.ag%1"
        timezone = "Asia/Shanghai"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, as_of, view, *, strategy_id):
            self.view = view
            self.snapshot = StrategySnapshot(
                strategy_id,
                as_of,
                (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),),
            )
            return self.snapshot

        def selection_evidence(self, as_of, view):
            assert view is self.view
            return {
                self.primary_instrument: {
                    "selector": self.primary_instrument,
                    "product": self.products[0],
                    "physical_symbol": "SHFE.ag2502",
                }
            }

    strategy = Native()
    host = FuturesHost({"native": strategy}, EqualWeight(gross=1))
    host.plan([DAY], [])
    view = SimpleNamespace(verified_clock=host.clock, session_day=DAY, rows=lambda clock: [])
    host.decide_composite(STAMP, view)
    assert host.latest["native"] is strategy.snapshot
    assert host.selector_evidence[strategy.primary_instrument]["physical_symbol"] == "SHFE.ag2502"
    assert host.decisions[0]["inputs"]["contributions"][0]["source"] == "native"


def test_snapshot_evidence_cannot_mutate_the_published_snapshot():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class Native(WeightStrategy):
        products = ("SHFE.ag",)
        primary_instrument = "SHFE.ag%1"
        timezone = "Asia/Shanghai"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, as_of, view, *, strategy_id):
            self.snapshot = StrategySnapshot(
                strategy_id,
                as_of,
                (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),),
            )
            return self.snapshot

        def selection_evidence(self, as_of, view):
            object.__setattr__(self.snapshot, "intents", ())
            return {self.primary_instrument: {"selector": self.primary_instrument}}

    host = FuturesHost({"native": Native()}, EqualWeight(gross=1))
    host.plan([DAY], [])
    with pytest.raises(ValueError, match="mutat"):
        host.decide_composite(
            STAMP,
            SimpleNamespace(verified_clock=host.clock, session_day=DAY, rows=lambda clock: []),
        )
    assert host.latest == {} and host.decisions == []


def test_native_host_without_incremental_clock_uses_common_admission():
    from joseph_alpha.components import EqualWeight

    class Native(WeightStrategy):
        products = ("SHFE.ag",)
        primary_instrument = "SHFE.ag%1"
        timezone = "Asia/Shanghai"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, as_of, view, *, strategy_id):
            return None

    host = FuturesHost({"native": Native()}, EqualWeight(gross=1))
    host.plan([DAY], [])
    assert host.incremental_clock_request() is None


def test_snapshot_evidence_cannot_mutate_strategy_state():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class Native(WeightStrategy):
        products = ("SHFE.ag",)
        primary_instrument = "SHFE.ag%1"
        timezone = "Asia/Shanghai"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"

        def __init__(self):
            super().__init__()
            self.counter = 0

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, as_of, view, *, strategy_id):
            return StrategySnapshot(
                strategy_id,
                as_of,
                (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),),
            )

        def selection_evidence(self, as_of, view):
            self.counter += 1
            return {self.primary_instrument: {"selector": self.primary_instrument}}

    strategy = Native()
    host = FuturesHost({"native": strategy}, EqualWeight(gross=1))
    host.plan([DAY], [])
    with pytest.raises(ValueError, match="mutat"):
        host.decide_composite(
            STAMP,
            SimpleNamespace(verified_clock=host.clock, session_day=DAY, rows=lambda clock: []),
        )
    assert strategy.counter == 0
    assert host.latest == {} and host.decisions == []


def test_missing_selector_evidence_error_names_selector_through_batch():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    from joseph_mini.batch import BatchError, _call_weight_decision

    class Native(WeightStrategy):
        products = ("SHFE.ag",)
        primary_instrument = "SHFE.ag%1"
        timezone = "Asia/Shanghai"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, as_of, view, *, strategy_id):
            return StrategySnapshot(
                strategy_id,
                as_of,
                (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),),
            )

        def selection_evidence(self, as_of, view):
            return {}

    host = FuturesHost({"native": Native()}, EqualWeight(gross=1))
    host.plan([DAY], [])
    with pytest.raises(BatchError, match=r"SHFE\.ag%1"):
        _call_weight_decision(
            host,
            STAMP,
            SimpleNamespace(verified_clock=host.clock, session_day=DAY, rows=lambda clock: []),
        )


def test_native_two_roles_keep_contributions_with_matching_selector_evidence():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class Role(WeightStrategy):
        products = ("SHFE.ag",)
        primary_instrument = "SHFE.ag%1"
        timezone = "Asia/Shanghai"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"

        def __init__(self, rank):
            super().__init__()
            self.rank = rank

        def decide(self, as_of, view):
            raise AssertionError

        def publish(self, as_of, view, *, strategy_id):
            self._published_view = view
            return StrategySnapshot(
                strategy_id,
                as_of,
                (StrategyIntent(strategy_id, self.primary_instrument, self.rank, 1, 1, as_of),),
            )

        def selection_evidence(self, as_of, view):
            assert view is self._published_view
            return {
                self.primary_instrument: {
                    "selector": self.primary_instrument,
                    "product": self.products[0],
                    "physical_symbol": "SHFE.ag2502",
                }
            }

    host = FuturesHost({"a": Role(1), "b": Role(1)}, EqualWeight(gross=1))
    host.plan([DAY], [])
    result = host.decide_composite(
        STAMP,
        SimpleNamespace(verified_clock=host.clock, session_day=DAY, rows=lambda capability: []),
    )
    assert len(result) == 1 and result[0]["weight"] > 0
    contributions = host.decisions[0]["inputs"]["contributions"]
    assert [(item["source"], item["rank"]) for item in contributions] == [("a", 1), ("b", 1)]


def test_daily_product_weight_cannot_choose_between_selectors():
    from joseph_mini.daily_futures import selection_day_decisions

    strategy = SimpleNamespace(universe=("SHFE.ag%1", "SHFE.ag*1"), products=("SHFE.ag", "SHFE.ag"))
    decision = SimpleNamespace(composite=None, weights=(("SHFE.ag", 1.0),))
    with pytest.raises(ValueError, match="ambiguous product SHFE.ag"):
        selection_day_decisions(DAY, (DAY,), STAMP, strategy, None, ([decision], None), set(), {})


def test_carried_contract_alone_never_requires_a_current_mapping():
    from joseph_mini.daily_futures import selection_day_decisions

    single = SimpleNamespace(
        universe=("SHFE.ag%1",), products=("SHFE.ag",), selector_evidence={}, held_selectors=set()
    )
    from joseph_mini.futures_inputs import FuturesInputs

    replay = FuturesInputs((), "UTC", "fixture")
    # A real account position with no target and no evidence today exits without a mapping.
    assert (
        selection_day_decisions(
            DAY, (PREVIOUS, DAY), STAMP, single, replay, ([], {}), {"SHFE.ag2502"}, {}
        )
        is None
    )
    assert not replay._selector_snapshots

    first, second = "CFFEX.IF%1", "CFFEX.IF*1"
    host = SimpleNamespace(
        universe=(first, second),
        products=("CFFEX.IF", "CFFEX.IF"),
        selector_evidence={},
        held_selectors={second},
    )
    assert (
        selection_day_decisions(
            DAY, (PREVIOUS, DAY), STAMP, host, replay, ([], {}), {"CFFEX.IF2502"}, {}
        )
        is None
    )
    # Only a retained leg with explicit current evidence gets a verified mapping.
    host.selector_evidence = {
        second: {"selector": second, "product": "CFFEX.IF", "physical_symbol": "CFFEX.IF2503"}
    }
    snapshot = selection_day_decisions(
        DAY, (PREVIOUS, DAY), STAMP, host, replay, ([], {}), {"CFFEX.IF2502"}, {}
    )
    assert snapshot.contract == "CFFEX.IF2503"
    assert set(replay._selector_snapshots) == {(DAY, second)}
    with pytest.raises(ValueError, match="no declared product"):
        selection_day_decisions(
            DAY, (PREVIOUS, DAY), STAMP, host, replay, ([], {}), {"SHFE.ag2502"}, {}
        )


def run_contribution_roll(omit_exit_evidence=False, unfinished_exit=False, empty_day=False):
    from joseph_alpha import WeightStrategy
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    from joseph_mini.daily_futures import reconcile_held_selectors, selection_day_decisions
    from joseph_mini.weight_types import WeightDecision

    first, second = "CFFEX.IF%1", "CFFEX.IF*1"
    active_days = {date(2025, 1, 2), date(2025, 1, 3)}
    all_days = (*sorted(active_days), date(2025, 1, 6), date(2025, 1, 7))
    evidence_calls = []

    class Role(WeightStrategy):
        products = ("CFFEX.IF",)
        timezone = "UTC"
        clock = "future-bar"
        planning = "calendar"
        decision_timing = "next_close"

        def __init__(self, selector, active):
            super().__init__()
            self.primary_instrument = selector
            self.additional_instruments = ()
            self.active = active

        def decide(self, as_of, view):
            raise AssertionError("native strategy uses publish")

        def publish(self, as_of, view, *, strategy_id):
            if empty_day and as_of.date() == date(2025, 1, 7):
                return None
            intents = ()
            if self.active or as_of.date() in active_days:
                intents = (StrategyIntent(strategy_id, self.primary_instrument, 1, 1, 1, as_of),)
            return StrategySnapshot(strategy_id, as_of, intents)

        def selection_evidence(self, as_of, view):
            evidence_calls.append((self.primary_instrument, as_of.date()))
            if not self.active and as_of.date() > date(2025, 1, 6):
                return {}
            if not self.active and as_of.date() == date(2025, 1, 6) and omit_exit_evidence:
                return {}
            return {
                self.primary_instrument: {
                    "selector": self.primary_instrument,
                    "product": self.products[0],
                    "physical_symbol": "CFFEX.IF2502"
                    if as_of.date() < date(2025, 1, 6)
                    else "CFFEX.IF2503",
                }
            }

    first_role = Role(first, active=False)
    second_role = Role(second, active=True)
    host = FuturesHost(
        {"a": first_role, "b": second_role}, EqualWeight(gross=1), allow_duplicate_products=True
    )
    host.plan(list(all_days), [date(2024, 12, 31)])
    from joseph_mini.futures_inputs import FuturesInputs

    replay = FuturesInputs((), "UTC", "fixture")
    snapshots = {}
    calendar = (date(2024, 12, 31), *all_days)
    for day in all_days:
        cutoff = datetime.fromisoformat(f"{day.isoformat()}T07:00:00+00:00")
        view = SimpleNamespace(verified_clock=host.clock, session_day=day, rows=lambda clock: [])
        rows = host.decide_composite(cutoff, view)
        carried = set()
        if day > date(2025, 1, 2):
            carried = {"CFFEX.IF2502" if day < date(2025, 1, 7) else "CFFEX.IF2503"}
            if unfinished_exit and day == date(2025, 1, 7):
                carried.add("CFFEX.IF2502")
        decisions = [WeightDecision(cutoff, (), tuple(rows))]
        selection_day_decisions(
            day,
            calendar,
            cutoff,
            host,
            replay,
            (decisions, {}),
            carried,
            snapshots,
        )
        contract = "CFFEX.IF2502" if day < date(2025, 1, 6) else "CFFEX.IF2503"
        positions = (SimpleNamespace(symbol=contract, direction="LONG", quantity=1.0),)
        opportunities = [] if empty_day and day == date(2025, 1, 7) else [(contract, 1.0)]
        unfinished = set()
        if unfinished_exit and day == date(2025, 1, 6):
            positions = (SimpleNamespace(symbol="CFFEX.IF2502", direction="LONG", quantity=1.0),)
            unfinished.add("CFFEX.IF2502")
        reconcile_held_selectors(
            host,
            decisions,
            positions,
            unfinished,
            opportunities,
            snapshot_history=replay._selector_snapshots,
            day=day,
        )
    return host, evidence_calls, replay


def test_contribution_roll_drops_only_exited_selector_from_held_evidence():
    host, evidence_calls, replay = run_contribution_roll()
    assert host.held_selectors == {"CFFEX.IF*1"}
    assert [day for selector, day in evidence_calls if selector == "CFFEX.IF%1"] == [
        date(2025, 1, 2),
        date(2025, 1, 3),
        date(2025, 1, 6),
        date(2025, 1, 7),
    ]
    assert replay._selector_snapshots[(date(2025, 1, 7), "CFFEX.IF*1")].contract == "CFFEX.IF2503"


def test_contribution_roll_still_requires_exit_day_evidence():
    with pytest.raises(ValueError, match=r"CFFEX\.IF%1"):
        run_contribution_roll(omit_exit_evidence=True)


def test_contribution_roll_keeps_unfinished_exit_evidence():
    with pytest.raises(ValueError, match=r"CFFEX\.IF%1"):
        run_contribution_roll(unfinished_exit=True)


def test_contribution_roll_empty_decision_reads_current_held_evidence():
    host, evidence_calls, replay = run_contribution_roll(empty_day=True)
    assert host.held_selectors == {"CFFEX.IF*1"}
    assert ("CFFEX.IF*1", date(2025, 1, 7)) in evidence_calls
    assert replay._selector_snapshots[(date(2025, 1, 7), "CFFEX.IF*1")].contract == "CFFEX.IF2503"


def test_reconciliation_uses_signed_short_targets():
    from joseph_mini.daily_futures import reconcile_held_selectors
    from joseph_mini.trading.models import Position

    selector = "CFFEX.IF*1"
    cutoff = datetime.fromisoformat("2025-01-07T07:00:00+00:00")
    decisions = [WeightDecision(cutoff, (), ({"selector": selector, "weight": -0.2},))]
    position = Position(
        symbol="CFFEX.IF2503",
        direction="SHORT",
        quantity=2,
        yd_quantity=2,
        avg_price=3000,
        open_trading_date=date(2025, 1, 7),
        margin=0,
        unrealized_pnl=0,
    )
    strategy = SimpleNamespace(held_selectors={"CFFEX.IF%1"})
    reconcile_held_selectors(
        strategy,
        decisions,
        (position,),
        frozenset(),
        [("CFFEX.IF2503", -2.0)],
        snapshot_history={
            (date(2025, 1, 6), "CFFEX.IF%1"): SimpleNamespace(contract="CFFEX.IF2503"),
            (date(2025, 1, 7), selector): SimpleNamespace(contract="CFFEX.IF2503"),
        },
        day=date(2025, 1, 7),
    )
    assert strategy.held_selectors == {selector}


def test_reconciliation_uses_final_selector_weight_and_zero_target():
    from joseph_mini.daily_futures import reconcile_held_selectors

    selector = "CFFEX.IF%1"
    cutoff = datetime.fromisoformat("2025-01-07T07:00:00+00:00")
    decisions = [
        WeightDecision(cutoff, (), ({"selector": selector, "weight": 0.2},)),
        WeightDecision(cutoff, (), ({"selector": selector, "weight": 0.0},)),
    ]
    strategy = SimpleNamespace(held_selectors={selector})
    reconcile_held_selectors(
        strategy,
        decisions,
        (),
        frozenset(),
        [("CFFEX.IF2503", 2.0), ("CFFEX.IF2503", 0.0)],
        snapshot_history={(date(2025, 1, 7), selector): SimpleNamespace(contract="CFFEX.IF2503")},
        day=date(2025, 1, 7),
    )
    assert strategy.held_selectors == set()


def test_reconciliation_retains_only_selectors_with_unfinished_contracts():
    from joseph_mini.daily_futures import reconcile_held_selectors

    first, second = "CFFEX.IF%1", "CFFEX.IF*1"
    cutoff = datetime.fromisoformat("2025-01-07T07:00:00+00:00")
    decisions = [
        WeightDecision(
            cutoff,
            (),
            ({"selector": first, "weight": 0.0}, {"selector": second, "weight": 0.2}),
        )
    ]
    strategy = SimpleNamespace(held_selectors={first, second})
    reconcile_held_selectors(
        strategy,
        decisions,
        (SimpleNamespace(symbol="CFFEX.IF2503", direction="LONG", quantity=1.0),),
        frozenset({"CFFEX.IF2503"}),
        [("CFFEX.IF2502", 0.0), ("CFFEX.IF2503", 1.0)],
        snapshot_history={
            (date(2025, 1, 6), first): SimpleNamespace(contract="CFFEX.IF2502"),
            (date(2025, 1, 7), first): SimpleNamespace(contract="CFFEX.IF2502"),
            (date(2025, 1, 7), second): SimpleNamespace(contract="CFFEX.IF2503"),
        },
        day=date(2025, 1, 7),
    )
    assert strategy.held_selectors == {second}
