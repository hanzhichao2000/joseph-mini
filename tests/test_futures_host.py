"""Exercise the shared portfolio through physical futures sizing."""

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
