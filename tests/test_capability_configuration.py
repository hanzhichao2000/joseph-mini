"""DAL-registry configuration validation and explicit capability declarations."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import joseph_dal
import pytest
from joseph_dal import (
    FUTURE_CONTRACT_AUTHORITY,
    FUTURES_OPEN,
    SPOT_BAR,
    TRADING_CALENDAR,
    CapabilityDeclaration,
    capability_descriptor,
)
from pydantic import ValidationError

from joseph_mini import capabilities as mini_capabilities
from joseph_mini.batch_config import ConfigError, load_config, validate_batch_config


def _data(**dal):
    return {
        "start": "2025-01-02",
        "end": "2025-01-03",
        "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 200000}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "Example",
                "params": {},
            }
        ],
        "dal": dal or {"sources": {SPOT_BAR: ["fixture"]}},
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
    }


def _declaration(capability):
    return CapabilityDeclaration(
        capability_id=capability,
        schema_version="1",
        source="fixture",
        history_mode="by_date",
    )


def test_canonical_configuration_is_admitted():
    config = validate_batch_config(
        _data(sources={SPOT_BAR: ["fixture"], TRADING_CALENDAR: ["fixture"]})
    )
    assert set(config.dal.sources) == {SPOT_BAR, TRADING_CALENDAR}
    assert capability_descriptor(SPOT_BAR).capability_id == SPOT_BAR
    assert capability_descriptor(FUTURES_OPEN).schema_version == "1"
    futures_open = validate_batch_config(_data(sources={FUTURES_OPEN: ["fixture"]}))
    assert futures_open.dal.sources == {FUTURES_OPEN: ["fixture"]}


@pytest.mark.parametrize(
    ("dal", "alias", "replacement"),
    [
        (
            {"sources": {"contract-catalog": ["fixture"]}},
            "contract-catalog",
            "future-contract-catalog",
        ),
        (
            {"sources": {SPOT_BAR: ["fixture"]}, "revisions": {"daily_bars": ["revision"]}},
            "daily_bars",
            "spot-bar",
        ),
        (
            {
                "sources": {SPOT_BAR: ["fixture"]},
                "replay_manifests": {"trading_calendar": "manifest.json"},
            },
            "trading_calendar",
            "trading-calendar",
        ),
        (
            {
                "sources": {SPOT_BAR: ["fixture"]},
                "revisions": {SPOT_BAR: ["revision"]},
                "expected_records": {"contract-authority": "record.json"},
            },
            "contract-authority",
            "future-contract-authority",
        ),
    ],
)
def test_known_retired_aliases_fail_naming_the_canonical_replacement(dal, alias, replacement):
    with pytest.raises((ConfigError, ValidationError, ValueError)) as caught:
        validate_batch_config(_data(**dal))
    message = str(caught.value)
    assert alias in message
    assert replacement in message


@pytest.mark.parametrize("retired_id", sorted(joseph_dal.RETIRED_CAPABILITY_IDS))
def test_retired_capability_without_replacement_is_rejected_without_a_replacement(retired_id):
    with pytest.raises((ConfigError, ValidationError, ValueError)) as caught:
        validate_batch_config(_data(sources={retired_id: ["fixture"]}))
    message = str(caught.value)
    assert retired_id in message
    assert "retired capability" in message
    assert "use " not in message


def test_unknown_capability_fails_naming_the_rejected_value_only():
    with pytest.raises((ConfigError, ValidationError, ValueError)) as caught:
        validate_batch_config(_data(sources={"mystery-bars": ["fixture"]}))
    message = str(caught.value)
    assert "mystery-bars" in message
    assert "unknown capability" in message
    assert "use " not in message.split("unknown capability", 1)[1].split("\n", 1)[0]


@pytest.mark.parametrize(
    ("dal", "expected"),
    [
        (
            {"sources": {SPOT_BAR: ["fixture"]}, "expected_records": {SPOT_BAR: "record.json"}},
            "expected record for capability 'spot-bar' requires exactly one pinned revision",
        ),
        (
            {
                "sources": {SPOT_BAR: ["fixture"]},
                "revisions": {SPOT_BAR: ["first", "second"]},
                "expected_records": {SPOT_BAR: "record.json"},
            },
            "expected record for capability 'spot-bar' requires exactly one pinned revision",
        ),
        (
            {
                "sources": {SPOT_BAR: ["fixture"]},
                "revisions": {SPOT_BAR: ["revision"]},
                "replay_manifests": {SPOT_BAR: "manifest.json"},
            },
            "capability 'spot-bar' appears in both revisions and replay manifests",
        ),
        (
            {
                "sources": {SPOT_BAR: ["fixture"]},
                "revisions": {SPOT_BAR: ["revision"]},
                "cache_dir": "cache",
            },
            "explicit pinned replay for capability 'spot-bar' cannot combine with cache_dir",
        ),
        (
            {
                "sources": {TRADING_CALENDAR: ["fixture"]},
                "revisions": {SPOT_BAR: ["revision"], TRADING_CALENDAR: ["revision"]},
            },
            "pinned revision for capability",
        ),
        (
            {
                "sources": {SPOT_BAR: ["fixture"], TRADING_CALENDAR: ["fixture"]},
                "revisions": {SPOT_BAR: ["revision"]},
            },
            "capability 'trading-calendar' has no pinned revision or replay manifest",
        ),
        (
            {
                "sources": {FUTURE_CONTRACT_AUTHORITY: ["fixture"]},
                "replay_manifests": {FUTURE_CONTRACT_AUTHORITY: "manifest.json"},
            },
            "replay manifests cannot pin authority",
        ),
        (
            {
                "sources": {SPOT_BAR: ["fixture"], FUTURE_CONTRACT_AUTHORITY: ["a", "b"]},
            },
            f"{FUTURE_CONTRACT_AUTHORITY} requires one provider",
        ),
    ],
)
def test_invalid_replay_and_record_combinations_fail_before_data_access(dal, expected):
    with pytest.raises((ConfigError, ValidationError, ValueError)) as caught:
        validate_batch_config(_data(**dal))
    message = str(caught.value)
    assert expected in message


def test_corporate_actions_and_retired_source_validation():
    with pytest.raises((ConfigError, ValidationError, ValueError)) as caught:
        validate_batch_config(
            _data(
                sources={SPOT_BAR: ["fixture"]},
                revisions={SPOT_BAR: ["revision"]},
                corporate_actions={"source": SPOT_BAR},
            )
        )
    assert "corporate actions require one pinned spot-bar revision and expected record" in str(
        caught.value
    )
    with pytest.raises((ConfigError, ValidationError, ValueError)) as caught:
        validate_batch_config(
            _data(
                sources={SPOT_BAR: ["fixture"]},
                revisions={SPOT_BAR: ["revision"]},
                expected_records={SPOT_BAR: "record.json"},
                corporate_actions={"source": "daily_bars"},
            )
        )
    assert "daily_bars" in str(caught.value)
    assert "spot-bar" in str(caught.value)


def test_custom_capability_accepts_declaration_from_configured_plugin(monkeypatch):
    module = ModuleType("config_probe_plugin")
    module.DAL_PROVIDERS = {"fixture": SimpleNamespace(capabilities=(_declaration("daily_ticks"),))}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    data = _data(sources={"daily_ticks": ["fixture"]})
    data["plugins"] = [module.__name__]
    config = validate_batch_config(data)
    assert config.dal.sources == {"daily_ticks": ["fixture"]}

    module.DAL_PROVIDERS = {}
    with pytest.raises((ConfigError, ValidationError, ValueError), match="daily_ticks"):
        validate_batch_config(data)


def test_custom_capability_accepts_declaration_from_installed_provider(monkeypatch):
    class Installed:
        capabilities = (_declaration("etf_daily_inputs"),)

    entry = SimpleNamespace(load=lambda: Installed)
    monkeypatch.setattr(mini_capabilities, "entry_points", lambda **_: [entry])
    assert validate_batch_config(_data(sources={"etf_daily_inputs": ["fixture"]})).dal.sources


def test_example_batch_fixture_configuration_still_loads(monkeypatch):
    example = Path(__file__).resolve().parents[1] / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(example))
    config = load_config(example / "config.yaml", start="2025-01-02", end="2025-01-03")
    assert config.dal.sources["example-bars"] == ["fixture"]
    assert SPOT_BAR not in config.dal.sources


def _load_yaml_config(tmp_path, **dal):
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_data(**dal)), encoding="utf-8")
    return load_config(path)


def test_futures_execution_costs_config_names_execution_terms_fix(tmp_path):
    for sources in (
        {"future-bar": ["fixture"], "execution-costs": ["fixture"]},
        {
            "future-contract-catalog": ["fixture"],
            "execution-costs": ["fixture"],
        },
    ):
        with pytest.raises(ConfigError) as caught:
            _load_yaml_config(tmp_path, sources=sources)
        assert str(caught.value) == (
            "futures costs require execution-terms; migrate futures rate and directional "
            "margin to execution-terms (legacy replay: original lock SHA + original YAML)"
        )
    securities = validate_batch_config(
        _data(
            sources={
                SPOT_BAR: ["fixture"],
                TRADING_CALENDAR: ["fixture"],
                "execution-costs": ["fixture"],
            }
        )
    )
    assert "execution-costs" in securities.dal.sources


def test_contract_observation_source_config_names_future_bar_fix(tmp_path):
    with pytest.raises(ConfigError) as caught:
        _load_yaml_config(
            tmp_path,
            sources={"contract-observation": ["fixture"], "future-bar": ["fixture"]},
        )
    assert str(caught.value) == (
        "contract-observation is retired in V2; use future-bar daily rows for Universe "
        "selection (legacy replay: original lock SHA + original YAML)"
    )


def test_lake_snapshots_config_points_to_dal_manifest(tmp_path):
    with pytest.raises(ConfigError) as caught:
        _load_yaml_config(
            tmp_path,
            sources={"future-bar": ["fixture"]},
            lake_snapshots={"future-bar": {"root": "snap", "digest": "0" * 64}},
        )
    assert "dal.manifest" in str(caught.value)
    assert "lake_snapshots" in str(caught.value)


def test_futures_v2_config_points_to_dal_manifest(tmp_path):
    with pytest.raises(ConfigError) as caught:
        _load_yaml_config(
            tmp_path,
            sources={"future-bar": ["fixture"]},
            futures_v2=True,
        )
    assert "dal.manifest" in str(caught.value)
    assert "futures_v2" in str(caught.value)
