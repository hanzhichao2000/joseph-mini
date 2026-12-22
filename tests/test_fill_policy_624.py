import pytest

from joseph_mini.batch_config import ConfigError, GatewayConfig


def test_gateway_fill_policy_is_explicit_and_recorded() -> None:
    with pytest.raises(ConfigError, match="trading_gateway.params"):
        GatewayConfig().validate_pricing()
    with pytest.raises(ConfigError, match="trading_gateway.params"):
        GatewayConfig(params={"fill_timing": "tomorrow"}).validate_pricing()

    configured = GatewayConfig(
        params={"fill_timing": "next_open", "bar_class": "minute", "participation": 1}
    )
    configured.validate_pricing()
    assert configured.effective["fill_timing"] == "next_open"
    assert configured.effective["bar_class"] == "minute"
