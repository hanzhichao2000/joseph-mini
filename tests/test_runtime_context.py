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
