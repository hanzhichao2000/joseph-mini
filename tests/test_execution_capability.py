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


@pytest.mark.parametrize("flag", [False, None, 1, "yes"])
def test_opening_binding_requires_effective_capacity(monkeypatch, flag):
    from joseph_mini.batch_config import GatewayConfig
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.batch_replay import gateway_execution_params

    gateway = GatewayConfig(params={"fill_timing": "next_open", "participation": 0.5})
    config = SimpleNamespace(
        gateway=gateway.klass,
        trading_gateway=gateway,
        dal=SimpleNamespace(sources={"futures_open": ["points"], "execution-terms": ["terms"]}),
    )

    class Point:
        @staticmethod
        def validate_execution(params, *, bar_class):
            return dict(params, bar_class=bar_class)

        @staticmethod
        def validate_params(params):
            return dict(params, accepts_opening_capacity=flag)

    monkeypatch.setattr("joseph_trading_gw.discover_gateways", lambda: {gateway.klass: Point})
    with pytest.raises(BatchError, match="explicit opening capacity"):
        gateway_execution_params(config, "opening_point")
    assert gateway.effective == {}


@pytest.mark.parametrize(
    "override", [{"bar_class": "opening_point"}, {"accepts_opening_capacity": True}]
)
def test_opening_binding_cannot_be_supplied_as_pricing(override):
    from joseph_mini.batch_config import ConfigError, GatewayConfig

    with pytest.raises(ConfigError, match="established by the host"):
        GatewayConfig(params=override).validate_pricing()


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


def test_opening_adapter_and_legacy_refusal(monkeypatch):
    import joseph_trading_gw as core

    params = {"fill_timing": "next_open", "participation": 0.5}
    assert check(params, bar_class="opening_point") == check(params, observation="open")
    monkeypatch.delattr(core, "resolve_gateway_execution")
    with pytest.raises(ValueError, match="lacks opening"):
        check(params, observation="open")


@pytest.mark.parametrize("bar_class", ["daily", "minute"])
def test_factory_cannot_upgrade_ordinary_bars(bar_class):
    import joseph_trading_gw as core

    class Substitute:
        validate_params = staticmethod(dict)

        @staticmethod
        def validate_execution(params, *, bar_class):
            return dict(params, bar_class="opening_point")

    with pytest.raises(core.GatewayError, match="unexpected execution class"):
        validate_execution_capability(
            Substitute, {}, bar_class=bar_class, declared_capabilities=(), required_capabilities=()
        )


def test_single_receipt_rejects_incompatible_bindings():
    from joseph_mini.batch_config import ConfigError, GatewayConfig

    gateway = GatewayConfig()
    settings = {"participation": 0.5}
    gateway.record_execution(True, settings)
    with pytest.raises(ConfigError, match="mixed opening"):
        gateway.record_execution(False, {})
    with pytest.raises(ConfigError, match="mixed opening"):
        gateway.record_execution(True, {"participation": 1})
    assert gateway.effective == settings
