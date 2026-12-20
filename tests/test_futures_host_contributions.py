from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from joseph_alpha.composition import Contribution, LogicalTarget, PortfolioDecision
from joseph_alpha.exposure import FixedBudget
from joseph_alpha.signals import StrategyIntent, StrategySnapshot

from joseph_mini.futures_host import FuturesHost

NOW = datetime(2022, 7, 25, 1, 35, tzinfo=UTC)


def child(key, product):
    selector = f"CFFEX.{product}*1"
    intents = () if product != "IF" else (StrategyIntent(key, selector, 1, 1, 1.0, NOW),)
    return SimpleNamespace(
        clock="index-bars-5m",
        timezone="Asia/Shanghai",
        decision_timing="next_open",
        lookback_sessions=29,
        warmup_sessions=20,
        products=(product,),
        build_targets=None,
        build_composite_targets=None,
        planning="calendar",
        session_admission=False,
        target_kind="weights",
        primary_instrument=selector,
        budget_from=None,
        publish=lambda *args, **kwargs: StrategySnapshot(key, NOW, intents),
    )


def host(portfolio):
    children = {product.lower(): child(product.lower(), product) for product in ("IF", "IC", "IH")}
    return FuturesHost(children, portfolio)


def test_rejects_contributions_absent_from_current_snapshots():
    class EmptySourceForgery:
        def compose(self, snapshots, *, as_of, universe, risk=None):
            assert snapshots["ic"].intents == ()
            return PortfolioDecision(
                NOW,
                1.0,
                (
                    LogicalTarget(1, "CFFEX.IF*1", 0.7, (Contribution("if", 1, 1, 1.0),)),
                    LogicalTarget(2, "CFFEX.IH*1", 0.3, (Contribution("ic", 1, 1, 1.0),)),
                ),
            )

    instance = host(FixedBudget())
    view = SimpleNamespace(verified_clock="index-bars-5m")
    instance.decide_composite(NOW, view)
    latest = instance.latest.copy()
    decisions = instance.decisions.copy()
    instance.portfolio = EmptySourceForgery()

    with pytest.raises(ValueError, match="invalid portfolio output"):
        instance.decide_composite(NOW, view)

    assert instance.latest == latest
    assert instance.decisions == decisions


def test_accepts_contributions_from_current_snapshots():
    rows = host(FixedBudget()).decide_composite(
        NOW, SimpleNamespace(verified_clock="index-bars-5m")
    )

    assert [row["weight"] for row in rows] == [1 / 3, 0.0, 0.0]


@pytest.mark.parametrize("weight", [1.0, -1.0])
def test_rejects_unattributed_nonzero_target_without_advancing_state(weight):
    class Unattributed:
        def compose(self, snapshots, *, as_of, universe, risk=None):
            return SimpleNamespace(
                as_of=as_of, targets=(LogicalTarget(1, "CFFEX.IH*1", weight, ()),)
            )

    instance = host(FixedBudget())
    view = SimpleNamespace(verified_clock="index-bars-5m")
    instance.decide_composite(NOW, view)
    latest = instance.latest.copy()
    decisions = instance.decisions.copy()
    instance.portfolio = Unattributed()

    with pytest.raises(ValueError, match="invalid portfolio output"):
        instance.decide_composite(NOW, view)

    assert instance.latest == latest
    assert instance.decisions == decisions


def test_accepts_unattributed_zero_target_for_exit():
    class Exit:
        def compose(self, snapshots, *, as_of, universe, risk=None):
            return SimpleNamespace(as_of=as_of, targets=(LogicalTarget(1, "CFFEX.IF*1", 0, ()),))

    instance = host(FixedBudget())
    view = SimpleNamespace(verified_clock="index-bars-5m")
    assert instance.decide_composite(NOW, view)[0]["weight"] > 0
    instance.children["if"].publish = lambda *args, **kwargs: StrategySnapshot("if", NOW, ())
    instance.portfolio = Exit()
    assert instance.decide_composite(NOW, view)[0]["weight"] == 0


def test_accepts_multiple_sources_for_one_asset():
    instance = FuturesHost({"z": child("z", "IF"), "a": child("a", "IF")}, FixedBudget())
    instance.decide_composite(NOW, SimpleNamespace(verified_clock="index-bars-5m"))
    assert [item["source"] for item in instance.decisions[0]["inputs"]["contributions"]] == [
        "a",
        "z",
    ]
