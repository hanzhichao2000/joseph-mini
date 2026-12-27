from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from joseph_mini.batch import _build_prepare_report
from joseph_mini.batch_config import DalConfig, ResearchInputsConfig

DIGEST = "a" * 64


def declaration(**overrides):
    return {
        "source": "synthetic",
        "reason": "missing clock",
        "scope": "events",
        "manifest_sha256": DIGEST,
        **overrides,
    }


def test_research_declaration_requires_matching_manifest():
    source = {"spot-bar": ["prices"]}
    with pytest.raises((ValueError, ValidationError)):
        DalConfig(sources=source, research_inputs=declaration())
    with pytest.raises((ValueError, ValidationError)):
        DalConfig(
            sources=source,
            manifest={"path": "input.json", "sha256": "b" * 64},
            research_inputs=declaration(),
        )
    with pytest.raises(ValidationError):
        ResearchInputsConfig(**declaration(reason=" "))


def test_prepare_report_carries_bound_warning():
    research = ResearchInputsConfig(**declaration())
    config = SimpleNamespace(dal=SimpleNamespace(sources={}, research_inputs=research))
    cache = SimpleNamespace(admitted_results=[], pinned={}, windows={})
    result = _build_prepare_report(
        config=config,
        start=date(2024, 1, 1),
        end=date(2024, 1, 2),
        admission_cache=cache,
        instances=[],
        stage_order=[],
        stage_statuses={},
        current_stage=None,
    )
    assert result["warnings"] == [
        {"code": "research_inputs_low_quality", "quality": "low", **declaration()}
    ]
