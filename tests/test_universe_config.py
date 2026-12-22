import json

import pytest
from pydantic import ValidationError

from joseph_mini.batch_config import ConfigError, load_config


@pytest.fixture
def config():
    return {
        "plugins": ["example"],
        "start": "2025-01-02",
        "end": "2025-01-03",
        "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 1}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "Example",
                "params": {"primary_instrument": "CFFEX.IF*1"},
            }
        ],
        "dal": {"sources": {"spot-bar": ["example"]}},
        "trading_gateway": {"params": {"fill_timing": "next_open"}},
    }


def load(tmp_path, data):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    return load_config(path)


def test_legacy_account_commission_is_rejected_with_execution_cost_guidance(tmp_path, config):
    config["accounts"][0]["commission"] = {}
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    with pytest.raises(ConfigError, match="(?i)commission.*execution-costs"):
        load(tmp_path, config)


def test_dx_universe_filters_are_preserved(tmp_path, config):
    config["universe"] = {
        "plugins": ["futures"],
        "filters": {
            "futures": {
                "min_volume": 0,
                "min_open_interest": 0,
                "min_days_before_expiry": 0,
            }
        },
    }
    universe = load(tmp_path, config).universe
    assert universe is not None
    assert universe.plugins == ["futures"]
    assert universe.filters == {
        "futures": {
            "min_volume": 0,
            "min_open_interest": 0,
            "min_days_before_expiry": 0,
        }
    }


def test_selector_requires_explicit_activation(tmp_path, config):
    with pytest.raises((ValidationError, ConfigError), match="(?i)universe.*plugin"):
        load(tmp_path, config)


def test_fixed_contract_needs_no_universe_plugin(tmp_path, config):
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    assert load(tmp_path, config).universe is None


@pytest.mark.parametrize("legacy", ["product", "rule", "initial"])
def test_reject_legacy_universe_declarations(tmp_path, config, legacy):
    config["universe"] = {"plugins": ["futures"]}
    if legacy == "product":
        config["strategies"][0]["params"]["product"] = "IF"
    else:
        config["universe"][legacy] = {}
    with pytest.raises((ValidationError, ConfigError)):
        load(tmp_path, config)


def test_reject_filters_for_inactive_plugin(tmp_path, config):
    config["universe"] = {"plugins": ["futures"], "filters": {"other": {}}}
    with pytest.raises((ValidationError, ConfigError)):
        load(tmp_path, config)


def test_reject_duplicate_universe_plugins(tmp_path, config):
    config["universe"] = {"plugins": ["futures", "futures"]}
    with pytest.raises((ValidationError, ConfigError)):
        load(tmp_path, config)


@pytest.mark.parametrize(
    "suffix,text",
    [
        ("json", '{"plugins": [], "plugins": []}'),
        ("yaml", "plugins: []\nplugins: []\n"),
    ],
)
def test_reject_duplicate_mapping_keys(tmp_path, suffix, text):
    path = tmp_path / f"config.{suffix}"
    path.write_text(text)
    with pytest.raises(ValueError, match="(?i)duplicate"):
        load_config(path)


def test_reject_legacy_product_even_for_fixed_contract(tmp_path, config):
    config["strategies"][0]["params"] = {"primary_instrument": "CFFEX.IF2502", "product": "IF"}
    with pytest.raises((ValidationError, ConfigError)):
        load(tmp_path, config)


def test_unspecified_filters_remain_absent(tmp_path, config):
    config["universe"] = {"plugins": ["futures"]}
    assert load(tmp_path, config).universe.filters == {}


def test_reject_invalid_filter_threshold(tmp_path, config):
    config["universe"] = {"plugins": ["futures"], "filters": {"futures": {"min_volume": -1}}}
    with pytest.raises((ValidationError, ConfigError)):
        load(tmp_path, config)


def test_universe_symbols_accept_candidates_selectors_fixed_and_optional_names(tmp_path, config):
    config["strategies"][0]["params"] = {}
    config["universe"] = {
        "symbols": [
            {"symbol": "SHFE.rb@1"},
            {"symbol": "SHFE.cu*1", "name": "铜"},
            {"symbol": "SHFE.ag2505"},
        ],
        "filters": {"futures": {"min_volume": 0, "min_sessions_before_expiry": 2}},
    }
    loaded = load(tmp_path, config)
    assert [item.symbol for item in loaded.universe.symbols] == [
        "SHFE.rb@1",
        "SHFE.cu*1",
        "SHFE.ag2505",
    ]
    assert loaded.universe.symbols[0].name is None
    assert loaded.universe.symbols[1].name == "铜"
    assert loaded.universe.filters == {
        "futures": {"min_volume": 0, "min_sessions_before_expiry": 2}
    }
    assert loaded.filters is loaded.universe


def test_universe_symbols_keep_external_plugins_explicit(tmp_path, config):
    config["strategies"][0]["params"] = {}
    config["universe"] = {
        "symbols": [{"symbol": "SHFE.rb@1"}],
        "filters": {"custom": {}},
    }
    with pytest.raises((ValidationError, ConfigError), match="(?i)filters require"):
        load(tmp_path, config)
    config["universe"]["plugins"] = ["custom"]
    loaded = load(tmp_path, config)
    assert loaded.universe.plugins == ["custom"]


def test_universe_symbols_reject_nonempty_spot_filters(tmp_path, config):
    config["strategies"][0]["params"] = {}
    config["universe"] = {
        "symbols": [{"symbol": "SHFE.rb@1"}],
        "filters": {"spot": {"bad": 123}},
    }
    with pytest.raises((ValidationError, ConfigError), match="(?i)spot.*not implemented"):
        load(tmp_path, config)
    config["universe"]["filters"] = {"spot": {}}
    assert load(tmp_path, config).universe.filters == {"spot": {}}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("primary_instrument", "SHFE.rb*1"),
        ("additional_instruments", ["SHFE.rb*1"]),
        ("products", ["SHFE.rb"]),
    ],
)
def test_universe_symbols_reject_repeated_strategy_instrument_fields(tmp_path, config, key, value):
    config["universe"] = {"symbols": [{"symbol": "SHFE.rb@1"}]}
    config["strategies"][0]["params"] = {key: value}
    with pytest.raises((ValidationError, ConfigError), match=key):
        load(tmp_path, config)


def test_duplicate_products_never_allow_duplicate_symbols(tmp_path, config):
    config["strategies"][0]["params"] = {}
    config["universe"] = {
        "allow_duplicate_products": True,
        "symbols": [{"symbol": "SHFE.ag%1"}, {"symbol": "SHFE.ag%1"}],
    }
    with pytest.raises((ValidationError, ConfigError), match="duplicate Universe symbol"):
        load(tmp_path, config)
