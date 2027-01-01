"""Synthetic pre-admission profiles; no market data is opened."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from joseph_mini.batch_config import ConfigError, load_config
from joseph_mini.batch_tick_admission import (
    TickHostCapabilities,
    TickReplayConfig,
    validate_tick_admission,
)


def profile(**updates):
    value = {
        "mode": "tick",
        "policy": "next_fresh_tick",
        "resolution": "microsecond",
        "capability": "example-ticks",
        "revision": "a" * 64,
        "contracts": ("CFFEX.IF2502", "CFFEX.IH2502"),
    }
    value.update(updates)
    return TickReplayConfig(**value)


def host():
    return TickHostCapabilities(
        tick_batch=True,
        callback=lambda decision: None,
        input_identity=True,
        checked_session=True,
        account_binding=True,
        report_reconciliation=lambda *, at, marks: None,
        clock_queue=True,
    )


def test_complete_synthetic_contract_passes_preflight_only():
    validate_tick_admission(profile(), host())
    validate_tick_admission(profile(resolution="nanosecond"), replace(host(), exact_clock=True))


@pytest.mark.parametrize("field", list(TickHostCapabilities.__dataclass_fields__))
def test_every_host_binding_is_required(field):
    with pytest.raises(ValueError, match=field):
        config = profile(resolution="nanosecond") if field == "exact_clock" else profile()
        validate_tick_admission(config, replace(host(), **{field: False}))


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"mode": "mixed"}, "mixed"),
        ({"resolution": "nanosecond"}, "exact_clock"),
        ({"contracts": ()}, "nonempty"),
        ({"contracts": ("CFFEX.IF2502", "CFFEX.IF2502")}, "unique"),
        ({"contracts": (" CFFEX.IF2502",)}, "canonical"),
    ],
)
def test_unsupported_profiles_fail(updates, message):
    with pytest.raises(ValueError, match=message):
        validate_tick_admission(profile(**updates), host())


@pytest.mark.parametrize(
    "updates",
    [
        {"revision": "bad"},
        {"capability": ""},
        {"policy": "same_close"},
    ],
)
def test_invalid_identity_or_policy_is_rejected(updates):
    with pytest.raises(ValidationError):
        profile(**updates)


def test_standard_config_fails_before_provider_access(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    data = yaml.safe_load((root / "examples/batch-fixture/config.yaml").read_text())
    data["tick_replay"] = profile().model_dump(mode="json")
    data["dal"] = {"sources": {"spot-bar": ["example"]}}
    data["checked_gateway_id"] = "example-checked"
    data["trading_gateway"] = {"klass": "example-checked"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(
        "joseph_mini.batch.discover_batch_providers",
        lambda *a, **k: pytest.fail("provider accessed"),
    )
    with pytest.raises(ConfigError, match="tick batch requires host tick_batch"):
        load_config(path, start="2025-01-02", end="2025-01-03")


@pytest.mark.parametrize("field", ["callback", "report_reconciliation"])
def test_host_hook_signature_is_checked(field):
    with pytest.raises(ValueError, match="incompatible host"):
        validate_tick_admission(profile(), replace(host(), **{field: lambda: None}))
