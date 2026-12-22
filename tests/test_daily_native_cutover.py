from datetime import date

import pytest
from joseph_dal.exceptions import ProviderDiscoveryError
from joseph_dal.host import _check_capability_ids

from joseph_mini.batch import CALENDAR
from joseph_mini.batch_config import BatchConfig
from joseph_mini.decision_host import ComposedDecision


def config(bar, calendar):
    return {
        "start": "2025-01-02",
        "end": "2025-01-03",
        "portfolios": [{"id": "p", "klass": "EqualNotional"}],
        "accounts": [{"id": "a", "initial_capital": 1000}],
        "strategies": [{"id": "s", "klass": "Example", "portfolio": "p", "accounts": ["a"]}],
        "universe": [{"symbol": "NYSE_ARCA.SPY", "name": "ETF"}],
        "dal": {"sources": {bar: ["fixture"], calendar: ["fixture"]}},
        "trading_gateway": {
            "klass": "NaiveBarGateway",
            "params": {"commission_bp": 5, "fill_timing": "same_close", "bar_class": "daily"},
        },
    }


def test_daily_capability_cutover_requires_native_configuration():
    _check_capability_ids("fixture", ("spot-bar", "trading-calendar"))
    with pytest.raises(ProviderDiscoveryError, match="retired capability"):
        _check_capability_ids("fixture", ("daily_bars", "trading_calendar"))
    BatchConfig.model_validate(config("spot-bar", "trading-calendar"))
    with pytest.raises(ValueError, match="retired capability 'daily_bars'; use 'spot-bar'"):
        BatchConfig.model_validate(config("daily_bars", "trading_calendar"))
    assert CALENDAR == "trading-calendar"
    assert ComposedDecision.clock == "spot-bar"


def test_fixture_keeps_both_minute_capabilities_with_explicit_interval(monkeypatch):
    from test_batch_weights import FIXTURE

    monkeypatch.syspath_prepend(str(FIXTURE))
    from batch_fixture import FixtureProvider, _cell

    caps = {item.capability_id for item in FixtureProvider.capabilities}
    assert {"spot-bar-minute", "future-bar-minute", "future-bar", "trading-calendar"} <= caps
    row = {"day": "2025-01-02", "subject": "NYSE_ARCA.SPY"}
    for capability in ("spot-bar-minute", "future-bar-minute"):
        cell = _cell(capability, row)
        assert cell.interval == 5 and cell.day == date(2025, 1, 2)


def test_daily_terms_accept_only_declared_canonical_legacy_identity():
    from types import SimpleNamespace

    from joseph_dal import CapabilityDeclaration

    from joseph_mini.daily_securities import _daily_terms

    day = date(2025, 1, 2)
    pin = SimpleNamespace(capability_id="daily_bars", window=SimpleNamespace(start=day, end=day))
    config = SimpleNamespace(universe=[SimpleNamespace(symbol="NYSE_ARCA.SPY")], model_dump=dict)
    provider = SimpleNamespace(
        verified_daily_terms=lambda _: ({"NYSE_ARCA.SPY": day}, {}, pin),
        legacy_capability_id="daily_bars",
        legacy_adapter={"id": "trusted-local"},
        capabilities=(
            CapabilityDeclaration(
                capability_id="spot-bar",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        ),
    )
    assert _daily_terms(provider, config, pin) == ({"NYSE_ARCA.SPY": day}, {})
    provider.legacy_capability_id = "other"
    with pytest.raises(ValueError, match="revision mismatch"):
        _daily_terms(provider, config, pin)
    provider.legacy_capability_id = "daily_bars"
    provider.legacy_adapter = None
    with pytest.raises(ValueError, match="revision mismatch"):
        _daily_terms(provider, config, pin)
    provider.legacy_adapter = {"id": "trusted-local"}
    provider.verified_daily_terms = lambda _: ({"NYSE_ARCA.SPY": day}, {}, None)
    with pytest.raises(ValueError, match="revision mismatch"):
        _daily_terms(provider, config, pin)


def test_unverified_daily_terms_preserve_listings_and_halts_without_corporate_actions():
    from types import SimpleNamespace

    from joseph_mini.daily_securities import _daily_terms

    day = date(2025, 1, 2)
    symbol = "NYSE_ARCA.SPY"
    provider = SimpleNamespace(
        daily_terms=lambda _: (
            {symbol: day},
            {(day, symbol): {"tradable": False, "dividend": 1, "payment": "2025-01-03"}},
        )
    )
    assert _daily_terms(provider, SimpleNamespace(model_dump=dict)) == (
        {symbol: day},
        {(day, symbol): {"tradable": False}},
    )
