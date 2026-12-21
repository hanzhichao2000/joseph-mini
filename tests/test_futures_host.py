"""Exercise the shared portfolio through physical futures sizing."""

from datetime import UTC, date, datetime
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from joseph_alpha import WeightStrategy
from test_batch_weights import rows
from test_composite_multiselector import CUTOFF, DAY, PREVIOUS, STAMP, Plugin

from joseph_mini.futures_host import FuturesHost
from joseph_mini.portfolio import EpisodeSizing
from joseph_mini.weights import WeightDecision, WeightReplay


def test_ordinary_host_composes_one_cross_product_snapshot():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot
    from joseph_dal import CoverageCell

    class Strategy(WeightStrategy):
        products = ("SHFE.ag", "SHFE.au")
        primary_instrument = "SHFE.ag%1"
        additional_instruments = ("SHFE.au%1",)
        timezone = "Asia/Shanghai"
        clock = "futures_bars"
        planning = "calendar"
        decision_timing = "next_close"

        def demands(self, start, end):
            return [CoverageCell("futures_bars", start, product) for product in self.products]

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
            "dal": {"cache_dir": "cache", "sources": {"futures_bars": ["fixture"]}},
        }
    )
    bound, hosts = bind_futures(config, [], {"Strategy": Strategy})
    host = hosts["p"]
    assert bound.strategies[0].klass == "joseph_mini.futures_host.FuturesHost"
    assert isinstance(host.portfolio, EqualWeight)
    assert {cell.capability_id for cell in host.demands(DAY, DAY)} == {"futures_bars"}
    host.plan([DAY], [])
    view = SimpleNamespace(verified_clock=host.clock, rows=lambda clock: [])
    assert [(item["selector"], item["weight"]) for item in host.decide_composite(STAMP, view)] == [
        ("SHFE.ag%1", 0.5),
        ("SHFE.au%1", -0.5),
    ]
    assert [record["inputs"]["rank"] for record in host.decisions] == [1, 2]
    assert [record["inputs"]["contributions"][0]["source"] for record in host.decisions] == [
        "s",
        "s",
    ]


def test_research_host_composes_one_cross_product_snapshot():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.composition import Contribution, LogicalTarget, PortfolioDecision
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class Research(WeightStrategy):
        products = ("SHFE.ag", "SHFE.au")
        primary_instrument = "SHFE.ag%1"
        additional_instruments = ("SHFE.au%1",)
        timezone = "Asia/Shanghai"
        clock = "research-decision-clock"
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
            assert {r["subject"] for r in view.rows("research-futures-day")} == set(self.products)
            assert view.rows(self.clock) == ()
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

    strategy = Research()
    host = FuturesHost({"research": strategy}, EqualWeight(gross=1))
    host.plan([DAY], [])
    view = SimpleNamespace(
        verified_clock=host.clock,
        rows=lambda clock: (
            [
                {
                    "subject": None,
                    "day": DAY.isoformat(),
                    "next_trading_day": "2025-01-03",
                    "is_decision_day": True,
                }
            ]
            if clock == host.clock
            else [{"subject": "SHFE.ag"}, {"subject": "SHFE.au"}, {"subject": "DCE.i"}]
        ),
    )
    result = host.decide_composite(STAMP, view)
    assert [(item["selector"], item["weight"]) for item in result] == [
        ("SHFE.ag%1", 0.5),
        ("SHFE.au%1", -0.5),
    ]
    assert set(host.research_evidence) == set(host.universe)
    assert [record["execution_date"].isoformat() for record in host.decisions] == [
        "2025-01-03",
        "2025-01-03",
    ]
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
    host.research_held_selectors = set(host.universe)
    assert [item["weight"] for item in host.decide_composite(STAMP, view)] == [0, 0]
    assert host.incremental_clock_request() is None
    dated = Research()
    dated.budget_from = DAY
    listed = FuturesHost({"research": dated}, EqualWeight(gross=1))
    listed.plan([DAY], [])
    assert listed.has_listing_budget
    assert listed._budget_from == {selector: DAY for selector in listed.universe}
    with pytest.raises(ValueError, match="missing current listing evidence"):
        listed.decide_composite(STAMP, view)


def test_research_failed_decision_preserves_all_host_state_and_retry():
    from copy import deepcopy

    from joseph_alpha.components import EqualWeight
    from joseph_alpha.composition import LogicalTarget
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    class Research(WeightStrategy):
        products = ("SHFE.ag", "SHFE.au")
        primary_instrument = "SHFE.ag%1"
        additional_instruments = ("SHFE.au%1",)
        timezone = "UTC"
        clock = "research-decision-clock"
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
    strategy = Research()
    host = FuturesHost({"research": strategy}, EqualWeight(gross=1))
    host.plan([first, second], [])

    def view(day, valid=True):
        return SimpleNamespace(
            verified_clock=host.clock,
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
    host.research_held_selectors = {strategy.additional_instruments[0]}
    before = deepcopy((host.latest, host.research_evidence, host.decisions, host._day, host._index))
    stamp = datetime(2025, 1, 10, 18, tzinfo=UTC)
    with pytest.raises(ValueError, match="missing research evidence"):
        host.decide_composite(stamp, view(second))
    assert (host.latest, host.research_evidence, host.decisions, host._day, host._index) == before
    valid_portfolio = host.portfolio
    host.research_held_selectors = set()
    host.portfolio = SimpleNamespace(
        compose=lambda snapshots, *, as_of, universe: SimpleNamespace(
            as_of=as_of, targets=(LogicalTarget(1, "SHFE.au%1", 0, ()),)
        )
    )
    with pytest.raises(ValueError, match="missing research evidence"):
        host.decide_composite(stamp, view(second))
    assert (host.latest, host.research_evidence, host.decisions, host._day, host._index) == before
    host.portfolio = valid_portfolio
    host.research_held_selectors = {strategy.additional_instruments[0]}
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


def test_research_mixed_updates_are_rejected_before_evidence_or_composition():
    from joseph_alpha.components import EqualWeight
    from joseph_alpha.signals import StrategyIntent, StrategySnapshot

    as_of = datetime(2025, 1, 3, 18, tzinfo=UTC)
    evidence_calls = []

    def child(product):
        selector = f"SHFE.{product}%1"
        item = SimpleNamespace(
            products=(f"SHFE.{product}",),
            primary_instrument=selector,
            clock="research-decision-clock",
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
    host.plan([as_of.date()], [])
    view = SimpleNamespace(
        verified_clock=host.clock,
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
    assert host.latest == {} and host.research_evidence == {} and host.decisions == []
    assert host._day is None and host._index == 0
    a.update = False
    assert host.decide_composite(as_of, view) == []
    assert not evidence_calls and portfolio.compose.call_count == 0
    a.update = b.update = True
    assert len(host.decide_composite(as_of, view)) == 2
    assert len(evidence_calls) == 2 and portfolio.compose.call_count == 1
    from copy import deepcopy
    from datetime import timedelta

    before = deepcopy((host.latest, host.research_evidence, host.decisions, host._day, host._index))
    b.update = False
    next_view = SimpleNamespace(
        verified_clock=host.clock,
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
    assert (host.latest, host.research_evidence, host.decisions, host._day, host._index) == before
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
        clock = "index-bars-5m"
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
        verified_clock=host.clock, rows=lambda clock: [{"subject": "IF"}, {"subject": "IH"}]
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
    for capability in ("contract-bars-5m", "contract-day"):
        for row in events[capability]:
            if row["symbol"] == "CFFEX.IF2503":
                row.update(symbol="CFFEX.IH2503", subject="IH")
                if capability == "contract-day":
                    row["product"] = "IH"
    replay = WeightReplay(
        host.products,
        host.timezone,
        EpisodeSizing(3_000_000),
        3_000_000,
        "main",
        host,
        instance="main",
    )
    replay.allocation.share(1)
    replay.retain_bar_window(DAY, 0, [DAY], replay.load(events, [DAY]))
    contracts = ["CFFEX.IF2502", "CFFEX.IH2503"]
    plugin = Plugin(dict(zip(host.universe, contracts, strict=True)))
    for selector in host.universe:
        replay.prepare_snapshot(DAY, PREVIOUS, CUTOFF, selector, plugin, {}, {})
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
        clock = "index-bars-5m"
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
    view = SimpleNamespace(verified_clock=host.clock)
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
            capability_id="contract-catalog", day=day - timedelta(days=1), symbol="CFFEX.IM"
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
        clock = "index-bars-5m"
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
        clock = "index-bars-5m"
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
    cell = CoverageCell("contract-catalog", previous, "CFFEX.IM")
    host.bind_members(snapshots, {"CFFEX.IM*1": (object(), (cell,))})
    decisions = host.decide_composite(cutoff, SimpleNamespace(verified_clock=host.clock))
    assert [item["selector"] for item in decisions] == ["CFFEX.IF*1", "CFFEX.IC*1"]
    assert [item["weight"] for item in decisions] == pytest.approx([1 / 3, 1 / 3])
    assert host._budget == ("CFFEX.IF*1", "CFFEX.IC*1", "CFFEX.IM*1")
    assert "IM" not in host.latest

    if catalog:
        catalog[0]["field_known_at"]["listing_date"] = datetime(2022, 7, 22, 9, tzinfo=UTC)
        from joseph_mini.batch_providers import BatchError

        with pytest.raises(BatchError, match="missing composite instrument resolution"):
            host.bind_members(snapshots, {"CFFEX.IM*1": (object(), (cell,))})

    def incomplete(*args):
        raise ValueError("incomplete admitted catalog")

    monkeypatch.setattr("joseph_dal.universe_filter.admitted_catalog", incomplete)
    from joseph_mini.batch_providers import BatchError

    with pytest.raises(BatchError, match="missing composite instrument resolution"):
        host.bind_members(snapshots, {"CFFEX.IM*1": (object(), (cell,))})
