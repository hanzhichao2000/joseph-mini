import json
import pickle
from dataclasses import FrozenInstanceError

import pytest
from joseph_api.env import Declaration
from pydantic import ValidationError

from joseph_mini.runtime import bootstrap_context

CANARY = "secret-canary-287"
DECLARATIONS = [Declaration(owner="sample", name="JOSEPH_SAMPLE_SECRET", sensitive=True)]
RESERVATIONS = [("sample", "JOSEPH_SAMPLE_")]


def test_context_snapshots_values_and_exposes_only_redacted_serializable_view(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("JOSEPH_SAMPLE_SECRET", CANARY)
    monkeypatch.setenv("JOSEPH_MINI_MODE", "paper")
    monkeypatch.setenv("JOSEPH_PROGRESS", "off")
    context = bootstrap_context(declarations=DECLARATIONS, reservations=RESERVATIONS)
    monkeypatch.setenv("JOSEPH_SAMPLE_SECRET", "changed")
    assert context.values["JOSEPH_SAMPLE_SECRET"] == CANARY
    assert context.settings.mode == "paper"
    assert context.progress == "off"
    assert context.redacted_config()["JOSEPH_SAMPLE_SECRET"] == "***"
    assert CANARY not in repr(context)
    assert CANARY not in json.dumps(context.redacted_config())
    with pytest.raises(TypeError):
        context.values["JOSEPH_SAMPLE_SECRET"] = "changed"
    with pytest.raises((FrozenInstanceError, AttributeError)):
        context.progress = "changed"
    with pytest.raises(ValidationError):
        context.settings.mode = "normal"
    with pytest.raises(TypeError):
        json.dumps(context)
    with pytest.raises(TypeError):
        pickle.dumps(context)


def test_context_reports_missing_plugin_and_field_without_values(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("JOSEPH_MINI_ACCESS_KEY", CANARY)
    monkeypatch.delenv("JOSEPH_SAMPLE_SECRET", raising=False)
    declaration = Declaration(owner="sample", name="JOSEPH_SAMPLE_SECRET", required=True)
    with pytest.raises(ValueError) as error:
        bootstrap_context(declarations=[declaration], reservations=RESERVATIONS)
    assert "sample" in str(error.value)
    assert "JOSEPH_SAMPLE_SECRET" in str(error.value)
    assert CANARY not in str(error.value)


def test_context_rejects_conflicting_declarations(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="Conflicting declaration"):
        bootstrap_context(
            declarations=[Declaration(owner="mini", name="JOSEPH_MINI_MODE", sensitive=True)]
        )


def test_dal_declarations_are_composed_and_bound(tmp_path, monkeypatch, caplog):
    from joseph_dal import verify

    from joseph_mini.runtime import batch_verification, offline_values

    # Locked releases may predate the DAL verification interface.
    if not hasattr(verify, "VERIFICATION_DECLARATIONS"):
        pytest.skip("requires DAL verification declarations")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    directory = tmp_path / "joseph"
    directory.mkdir()
    path = directory / ".env"
    path.write_text(
        "JOSEPH_DAL_PERSONAL_RESEARCH=1\nJOSEPH_DAL_FULL_VERIFICATION=1\n"
        f"JOSEPH_DAL_VERIFY_CACHE={tmp_path / CANARY}\n"
    )
    path.chmod(0o600)
    monkeypatch.delenv("JOSEPH_DAL_VERIFY_CACHE", raising=False)
    monkeypatch.delenv("JOSEPH_DAL_PERSONAL_RESEARCH", raising=False)
    monkeypatch.setenv("JOSEPH_DAL_FULL_VERIFICATION", "0")
    runtime = bootstrap_context()
    assert runtime.redacted_config()["JOSEPH_DAL_VERIFY_CACHE"] == "***"
    assert not any(key.startswith("JOSEPH_DAL_") for key in offline_values(runtime))
    assert "JOSEPH_DAL_FULL_VERIFICATION file environment" in caplog.text
    assert CANARY not in caplog.text and CANARY not in repr(runtime)
    with pytest.raises(ValueError, match="Disallowed environment"):
        bootstrap_context(controlled=True)
    monkeypatch.setenv("JOSEPH_DAL_FULL_VERIFICATION", "1")
    forced = bootstrap_context()
    with batch_verification(runtime):
        assert verify.verification_settings().personal
        assert not verify._full_verification()
        with batch_verification(forced):
            assert verify._full_verification()
            assert not verify.verification_settings().personal
        assert not verify._full_verification()
    monkeypatch.setenv("JOSEPH_DAL_PERSONAL_RESEARCH", CANARY)
    with pytest.raises(ValueError, match="JOSEPH_DAL_PERSONAL_RESEARCH") as exc:
        bootstrap_context()
    assert CANARY not in str(exc.value)
    with pytest.raises(ValueError, match="Conflicting declaration"):
        bootstrap_context(declarations=[Declaration("dal", "JOSEPH_DAL_VERIFY_CACHE")])


def test_legacy_dal_has_no_new_configuration_dependency(tmp_path, monkeypatch):
    from joseph_dal import verify

    from joseph_mini.runtime import batch_verification

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    for attr in ("VERIFICATION_DECLARATIONS", "parse_verification", "verification_scope"):
        monkeypatch.delattr(verify, attr, raising=False)
    runtime = bootstrap_context()
    with batch_verification(runtime):
        assert runtime.verification is None
