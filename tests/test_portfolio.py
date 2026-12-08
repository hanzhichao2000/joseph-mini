from joseph_mini.portfolio import EqualNotionalAllocation


def test_equal_notional_sticky_sizing_and_top_up():
    policy = EqualNotionalAllocation(9_000_000)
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
    policy = EqualNotionalAllocation(9_000_000)
    policy.share(1)
    assert policy.target("A", "A1", 0.6, 3000, 300) == 6
    policy.share(2)
    assert policy.target("A", "A1", 0.3, 3000, 300) == 3
    assert policy.target("B", "B1", 0.6, 3000, 300) == 3
    policy.release("A")
    assert policy.target("A", "A1", 0.6, 3000, 300) == 3


def test_zero_weight_does_not_lock_a_future_opening_share():
    policy = EqualNotionalAllocation(9_000_000)
    policy.share(1)
    assert policy.target("A", "A1", 0, 3000, 300) == 0
    policy.share(2)
    assert policy.target("A", "A1", 0.6, 3000, 300) == 3


def test_same_product_instances_lock_independently():
    policy = EqualNotionalAllocation(9_000_000)
    policy.share(1)
    assert policy.target("IF", "IF1", 0.6, 3000, 300, instance="first") == 6
    policy.share(2)
    assert policy.target("IF", "IF1", 0.6, 3000, 300, instance="second") == 3
    policy.release("first")
    assert policy.target("IF", "IF1", 0.3, 3000, 300, instance="second") == 1.5


def test_negative_weight():
    policy = EqualNotionalAllocation(9_000_000)
    policy.share(3)
    assert policy.target("A", "A1", -0.6, 3000, 300) == -2
