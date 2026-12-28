from types import SimpleNamespace

import pytest
from joseph_trading_gw_bar import BarGateway

from joseph_mini.trading.execution_capability import validate_execution_capability


def check(params, *, bar_class="daily", **kwargs):
    return validate_execution_capability(
        BarGateway,
        params,
        bar_class=bar_class,
        declared_capabilities=("future-bar", "execution-costs"),
        required_capabilities=("future-bar", "execution-costs"),
        **kwargs,
    )


@pytest.mark.parametrize("timing", ["same_close", "next_open", "next_close"])
def test_daily_plugin_validation(timing):
    assert check({"fill_timing": timing})["fill_timing"] == timing


def test_minute_next_close_rejected():
    with pytest.raises(ValueError, match="minute next_close"):
        check({"fill_timing": "next_close"}, bar_class="minute")


def test_missing_required_capability_rejected():
    with pytest.raises(ValueError, match="execution-costs"):
        validate_execution_capability(
            BarGateway,
            {"fill_timing": "same_close"},
            bar_class="daily",
            declared_capabilities=("future-bar",),
            required_capabilities=("execution-costs",),
        )


def test_missing_plugin_validation_fails_closed():
    with pytest.raises(TypeError, match="declare execution validation"):
        validate_execution_capability(
            object(),
            {},
            bar_class="daily",
            declared_capabilities=(),
            required_capabilities=(),
        )


def test_open_and_fee_support_require_explicit_session_hooks():
    with pytest.raises(ValueError, match="linked-open"):
        check({"fill_timing": "next_open"}, require_linked_open=True)
    with pytest.raises(ValueError, match="opening fee"):
        check({"fill_timing": "next_open"}, require_opening_fee=True)
    session = SimpleNamespace(
        supports_linked_open=lambda: True,
        submit_linked_open=lambda: None,
        supports_purchase_review=lambda: True,
        estimate_opening_fee=lambda **_: 0,
    )
    assert (
        check(
            {"fill_timing": "next_open"},
            session=session,
            require_linked_open=True,
            require_opening_fee=True,
        )["bar_class"]
        == "daily"
    )


def test_plugin_rejects_unsupported_open_configuration():
    with pytest.raises(ValueError):
        check({"fill_timing": "next_open", "participation": 0.5})


def test_linked_open_rejects_wrong_timing_even_if_session_claims_support():
    session = SimpleNamespace(supports_linked_open=lambda: True, submit_linked_open=lambda: None)
    with pytest.raises(ValueError, match="daily next_open"):
        check({"fill_timing": "same_close"}, session=session, require_linked_open=True)


def test_batch_gateway_preflight_requires_declared_validation(monkeypatch):
    import joseph_trading_gw

    from joseph_mini.batch_providers import BatchError
    from joseph_mini.batch_replay import gateway_execution_params

    config = SimpleNamespace(
        gateway="test",
        trading_gateway=SimpleNamespace(params={"fill_timing": "next_open"}),
        dal=SimpleNamespace(sources={"future-bar-minute": ["bars"]}),
    )
    factories = {"test": object()}
    monkeypatch.setattr(joseph_trading_gw, "discover_gateways", lambda: factories)
    with pytest.raises(BatchError, match="invalid trading gateway execution"):
        gateway_execution_params(config, "daily")
    factories["test"] = BarGateway
    with pytest.raises(BatchError, match="invalid trading gateway execution"):
        gateway_execution_params(config, "daily", required=("future-bar",))
    assert (
        gateway_execution_params(config, "minute", required=("future-bar-minute",))["fill_timing"]
        == "next_open"
    )


def test_missing_opening_fee_rejected_before_engine(monkeypatch):
    import joseph_mini.batch_replay as replay
    from joseph_mini.batch_config import AccountConfig
    from joseph_mini.batch_providers import BatchError

    session = SimpleNamespace(
        supports_linked_open=lambda: True,
        submit_linked_open=lambda: None,
        supports_purchase_review=lambda: True,
    )
    config = SimpleNamespace(gateway="test", order_owner="mini-reference")
    monkeypatch.setattr(replay, "gateway_execution_params", lambda *a: {"fill_timing": "next_open"})
    monkeypatch.setattr(replay.joseph_trading_gw, "open_session", lambda *a, **kw: session)
    monkeypatch.setattr(
        replay, "TradingDayEngine", lambda **kw: pytest.fail("engine constructed before preflight")
    )
    with pytest.raises(BatchError, match="purchase review"):
        replay.create_replay_engine(
            initial_capital=1000,
            cost_inputs=object(),
            config=config,
            account=AccountConfig(id="demo", initial_capital=1000),
            session_admission=False,
            execution_bar_class="daily",
            funded_security=True,
        )
