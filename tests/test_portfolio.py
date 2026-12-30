import math

import pytest

from joseph_mini.portfolio import EpisodeSizing


def test_equal_notional_sticky_sizing_and_top_up():
    policy = EpisodeSizing(9_000_000)
    assert policy.share(3) == 3_000_000
    assert policy.target("A", "A1", 0.6, 3000, 300) == 2
    admitted = 1
    target = policy.target("A", "A1", 0.6, 4000, 300)
    assert target == 2
    assert target - admitted == 1
    assert policy.target("A", "A1", -0.6, 3000, 300) == -2
    assert policy.target("A", "A1", 0.3, 3000, 300) == 1
    assert policy.target("A", "A2", 0.3, 6000, 300) == 0.5
    assert policy.share(3) == 3_000_000
    assert policy.target("B", "B1", 0.6, 3000, 300) == 2


def test_opening_shares_remain_locked_until_episode_released():
    policy = EpisodeSizing(9_000_000)
    policy.share(1)
    assert policy.target("A", "A1", 0.6, 3000, 300) == 6
    policy.share(2)
    assert policy.target("A", "A1", 0.3, 3000, 300) == 3
    assert policy.target("B", "B1", 0.6, 3000, 300) == 3
    policy.release("A")
    assert policy.target("A", "A1", 0.6, 3000, 300) == 3


def test_zero_weight_does_not_lock_a_future_opening_share():
    policy = EpisodeSizing(9_000_000)
    policy.share(1)
    assert policy.target("A", "A1", 0, 3000, 300) == 0
    policy.share(2)
    assert policy.target("A", "A1", 0.6, 3000, 300) == 3


def test_same_product_instances_lock_independently():
    policy = EpisodeSizing(9_000_000)
    policy.share(1)
    assert policy.target("IF", "IF1", 0.6, 3000, 300, instance="first") == 6
    policy.share(2)
    assert policy.target("IF", "IF1", 0.6, 3000, 300, instance="second") == 3
    policy.release("first")
    assert policy.target("IF", "IF1", 0.3, 3000, 300, instance="second") == 1.5


def test_share_uses_settled_equity_after_wins_and_losses():
    policy = EpisodeSizing(1000)
    assert policy.share(2) == 500
    policy.at_equity(800)
    assert policy.share(2) == 400
    policy.at_equity(1200)
    assert policy.share(2) == 600


def test_negative_weight():
    policy = EpisodeSizing(9_000_000)
    policy.share(3)
    assert policy.target("A", "A1", -0.6, 3000, 300) == -2


def test_release_clears_only_this_instances_legs():
    policy = EpisodeSizing(3000)
    policy.share(1)
    for instance in ("one", "two"):
        for leg in ("A1", "A2"):
            assert policy.target("A", leg, 0.3, 100, 1, instance=instance) == 9
    policy.release("one")
    policy.share(2)
    for leg in ("A1", "A2"):
        assert policy.target("A", leg, 0.3, 150, 1, instance="one") == 3
        assert policy.target("A", leg, 0.3, 150, 1, instance="two") == 9


@pytest.mark.parametrize(
    "bad",
    [None, 0, -1, float("nan"), float("inf"), -float("inf"), True, False],
)
def test_multiplier_fails_closed_before_cache_and_zero_weight(bad):
    policy = EpisodeSizing(900_000)
    policy.share(3)
    expected = policy.target("AU", "AU2506", 0.3, 4000, 300)
    assert expected == pytest.approx(0.075)

    with pytest.raises(ValueError, match="multiplier"):
        policy.target("AU", "AU2506", 0.3, 9999, bad, instance=None)
    with pytest.raises(ValueError, match="multiplier"):
        policy.target("AU", "AU2506", 0.0, 4000, bad)
    with pytest.raises(ValueError, match="multiplier"):
        policy.target("RB", "RB2510", 0.2, 3500, bad)

    # The prior sticky cache entry is untouched and still used for a valid multiplier.
    assert policy.target("AU", "AU2506", 0.3, 1234, 300) == expected
    assert policy.sizings[("AU", "AU")].contract == "AU2506"


@pytest.mark.parametrize(
    "bad",
    [None, 0, -1, float("nan"), float("inf"), -float("inf"), True, False],
)
def test_sized_routes_reject_invalid_multiplier(bad):
    policy = EpisodeSizing(900_000)
    policy.share(1)
    assert math.isclose(policy.sized("AU", "AU2506", 0.3, 4000, 300), 0.225)
    with pytest.raises(ValueError, match="multiplier"):
        policy.sized("AU", "AU2506", 0.3, 4000, bad)
    with pytest.raises(ValueError, match="multiplier"):
        policy.sized("AU", "AU2506", 0.0, 4000, bad)
    with pytest.raises(ValueError, match="multiplier"):
        policy.sized_at_equity("RB2510", 0.3, 3500, bad)


def test_invalid_multiplier_never_reaches_sizer_or_populates_cache():
    calls = []

    class SpySizer:
        def size(self, targets, **kwargs):
            calls.append((targets, kwargs))
            return (1.0,)

    policy = EpisodeSizing(1_000_000, sizer=SpySizer())
    policy.share(1)
    with pytest.raises(ValueError, match="multiplier"):
        policy.target("AU", "AU2506", 0.5, 4000, 0)
    assert calls == []
    assert policy.sizings == {}


@pytest.mark.parametrize("weight", [0.35, -0.35])
@pytest.mark.parametrize(
    "equity, magnitude", [(89_999_999, 34), (90_000_000, 35), (90_000_001, 35)]
)
def test_settled_sizing_uses_decimal_lot_boundary(weight, equity, magnitude):
    from dataclasses import FrozenInstanceError

    from joseph_mini.portfolio import SettledSizing

    sizing = SettledSizing()
    result = sizing.decide(0, "IF", "CFFEX.IF2502", weight, 3000, 300, equity)
    assert result.quantity == (magnitude if weight > 0 else -magnitude)
    assert sizing.result(0) is result
    with pytest.raises(FrozenInstanceError):
        result.quantity = 0
    with pytest.raises(ValueError, match="already sized"):
        sizing.decide(0, "IF", "CFFEX.IF2502", weight, 3000, 300, equity)


def test_settled_sizing_uses_each_already_funded_subaccount():
    from joseph_mini.portfolio import SettledSizing

    results = [
        SettledSizing().decide(0, "IF", "CFFEX.IF2502", 0.36, 3000, 300, 45_000_000)
        for _ in range(2)
    ]
    assert [result.quantity for result in results] == [18, 18]
