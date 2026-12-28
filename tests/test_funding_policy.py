import pytest
from pydantic import ValidationError

from joseph_mini.batch_config import AccountConfig


def test_account_funding_policy_defaults_and_explicit_values():
    assert AccountConfig(id="demo", initial_capital=100000).funding_policy is None
    assert (
        AccountConfig(
            id="demo", initial_capital=100000, lot_size=1, funding_policy="sell_then_buy"
        ).funding_policy
        == "sell_then_buy"
    )


@pytest.mark.parametrize("value", ["cash_only", "sell-and-buy", "sell_then_buy_open", None, True])
def test_account_funding_policy_rejects_aliases(value):
    with pytest.raises(ValidationError):
        AccountConfig(id="demo", initial_capital=100000, funding_policy=value)


@pytest.mark.parametrize(
    "session,supports",
    [
        (object(), False),
        (
            type(
                "NoSupport",
                (),
                {
                    "supports_linked_open": lambda self: False,
                    "submit_linked_open": lambda self, *a, **k: None,
                },
            )(),
            False,
        ),
        (
            type(
                "FutureSupport",
                (),
                {
                    "supports_linked_open": lambda self: True,
                    "submit_linked_open": lambda self, *a, **k: None,
                },
            )(),
            True,
        ),
    ],
)
def test_linked_open_fails_before_replay_until_owner_is_ready(monkeypatch, session, supports):
    from types import SimpleNamespace

    import joseph_mini.batch_replay as replay
    from joseph_mini.batch_providers import BatchError

    config = SimpleNamespace(
        gateway="fixture", order_owner=None, trading_gateway=SimpleNamespace(params={})
    )
    account = AccountConfig(
        id="demo", initial_capital=100000, lot_size=1, funding_policy="sell_then_buy"
    )
    monkeypatch.setattr(
        replay, "gateway_execution_params", lambda config, bar_class: {"fill_timing": "next_open"}
    )
    monkeypatch.setattr(replay.joseph_trading_gw, "open_session", lambda *a, **k: session)

    def forbidden(**kwargs):
        raise AssertionError("replay engine must not be constructed")

    monkeypatch.setattr(replay, "TradingDayEngine", forbidden)
    with pytest.raises(
        BatchError, match="order-owner integration" if supports else "gateway support"
    ):
        replay.create_replay_engine(
            initial_capital=100000,
            cost_inputs=object(),
            config=config,
            account=account,
            session_admission=False,
            execution_bar_class="daily",
            funded_security=True,
        )


def test_historical_opening_purchase_cannot_spend_sale_proceeds():
    from datetime import date, datetime
    from types import SimpleNamespace

    from cost_stub import Costs
    from test_experimental_hard_risk import _recording_session_with_estimates
    from test_margin_release_points import A, engine_bar

    from joseph_mini.experimental.hard_risk import ExperimentalMiniReferenceOrderOwner
    from joseph_mini.trading.models import Order

    at = datetime(2025, 1, 3, 9, 30)
    owner = ExperimentalMiniReferenceOrderOwner(
        session=_recording_session_with_estimates(Costs(multiplier=1))
    )
    owner._day = SimpleNamespace(
        funded=True,
        next_open=True,
        trading_date=at.date(),
        ledger=SimpleNamespace(balance=lambda: 1000.0),
        multipliers={A: 1.0},
        fill_rates={A: 0.0},
        integer_lots=True,
        leverage_limit=None,
        margin_basis="gross",
        cost_inputs=Costs(multiplier=1),
        cost=lambda symbol, at: Costs(multiplier=1).cost(symbol, at.date(), at),
        actions=[],
    )
    for index in range(2):
        order = Order(
            order_id=str(index),
            timestamp=at,
            symbol=A,
            side="BUY",
            offset="OPEN",
            order_type="MARKET",
            quantity=4,
        )
        owner._known_orders[order.order_id] = order
        owner._cash_holds[order.order_id] = 40.0
        owner._held_orders[order.order_id] = (
            order,
            engine_bar(2, "15:00", A, 10),
            (date(2025, 1, 2), index),
        )
    owner._cash_batches[at] = 80.0
    owner._cash_batch_spent[at] = 0.0
    owner._cash_order_batches = {"0": at, "1": at}
    assert (
        owner.review_purchase(order_id="0", at=at, price=12.5, quantity=4, fee=0)
        == "insufficient cash at execution"
    )
    assert (
        owner.review_purchase(order_id="1", at=at, price=12.5, quantity=4, fee=0)
        == "insufficient cash at execution"
    )
    # The first order may use the ten unallocated units, but not both buys.
    owner._cash_batches[at] = 90.0
    assert owner.review_purchase(order_id="0", at=at, price=12.5, quantity=4, fee=0) is None
    owner._cash_batch_spent[at] = 50.0
    owner._cash_holds.pop("0")
    owner._cash_order_batches.pop("0")
    assert (
        owner.review_purchase(order_id="1", at=at, price=12.5, quantity=4, fee=0)
        == "insufficient cash at execution"
    )
    # An opening order with no snapshot cannot fall back to post-sale cash.
    owner._cash_order_batches.pop("1")
    assert (
        owner.review_purchase(order_id="1", at=at, price=10, quantity=4, fee=0)
        == "insufficient cash at execution"
    )


@pytest.mark.parametrize("policy", [None, "sell_then_buy"])
def test_daily_cash_next_open_default_and_explicit_do_not_fallback(monkeypatch, policy):
    from types import SimpleNamespace

    import joseph_mini.batch_replay as replay
    from joseph_mini.batch_providers import BatchError

    kwargs = {} if policy is None else {"funding_policy": policy}
    account = AccountConfig(id="demo", initial_capital=100000, **kwargs)
    config = SimpleNamespace(
        gateway="fixture", order_owner=None, trading_gateway=SimpleNamespace(params={})
    )
    monkeypatch.setattr(replay, "gateway_execution_params", lambda *a: {"fill_timing": "next_open"})
    monkeypatch.setattr(replay.joseph_trading_gw, "open_session", lambda *a, **k: object())
    with pytest.raises(BatchError, match="gateway support"):
        replay.create_replay_engine(
            initial_capital=100000,
            cost_inputs=object(),
            config=config,
            account=account,
            session_admission=False,
            execution_bar_class="daily",
            funded_security=True,
        )
    with pytest.raises(BatchError, match="verified daily"):
        replay.create_replay_engine(
            initial_capital=100000,
            cost_inputs=object(),
            config=config,
            account=account,
            session_admission=False,
            execution_bar_class=None,
            funded_security=True,
        )


def test_same_close_and_explicit_historical_do_not_require_linked_capability(monkeypatch):
    from types import SimpleNamespace

    import joseph_mini.batch_replay as replay

    config = SimpleNamespace(
        gateway="fixture", order_owner=None, trading_gateway=SimpleNamespace(params={})
    )
    monkeypatch.setattr(replay.joseph_trading_gw, "open_session", lambda *a, **k: object())
    monkeypatch.setattr(replay, "TradingDayEngine", lambda **kw: kw)
    for timing, policy in (("same_close", None), ("next_open", "sell_and_buy")):
        account = AccountConfig(
            id="demo", initial_capital=100000, **({"funding_policy": policy} if policy else {})
        )
        monkeypatch.setattr(
            replay,
            "gateway_execution_params",
            lambda *a, selected=timing: {"fill_timing": selected},
        )
        engine, _, _ = replay.create_replay_engine(
            initial_capital=100000,
            cost_inputs=object(),
            config=config,
            account=account,
            session_admission=False,
            execution_bar_class="daily",
            funded_security=True,
        )
        assert engine["gateway"] is not None
