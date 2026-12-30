import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from joseph_trading_gw_bar import BarGateway

from joseph_mini.execution_metadata import observe_preflight, validate_extension

SOURCE = {
    "domain": "mini",
    "repository": "https://example.invalid/mini",
    "commit": "a" * 40,
    "version": "0.1",
    "schema_version": "1.0",
}


def observe(bar_class, timing, **kwargs):
    return observe_preflight(
        source=SOURCE,
        factory=BarGateway,
        gateway="bar",
        gateway_version="test",
        bar_class=bar_class,
        fill_timing=timing,
        declared_capabilities=("future-bar",),
        required_capabilities=("future-bar",),
        **kwargs,
    )


def hooks(support):
    return SimpleNamespace(
        supports_linked_open=support,
        submit_linked_open=lambda: None,
        supports_purchase_review=lambda: True,
        estimate_opening_fee=lambda **_: 0,
    )


def test_real_preflight_and_hooks_are_not_execution():
    doc = observe(
        "daily",
        "next_open",
        session=hooks(lambda: True),
        require_linked_open=True,
        require_opening_fee=True,
    )
    record = doc["records"][0]
    assert record["extensions"]["mini"]["data"]["preflight"] == "pass"
    assert record["status"] == "unknown"
    assert record["extensions"]["mini"]["data"]["settlement_feedback"] == "unknown"
    assert not doc["evidence"] and not record["evidence_refs"] and not doc["combinations"]
    rejected = observe("daily", "next_open", require_linked_open=True)
    assert rejected["records"][0]["extensions"]["mini"]["data"]["preflight"] == "fail"
    minute = observe("minute", "next_close")
    assert minute["records"][0]["extensions"]["mini"]["data"]["preflight"] == "fail"


def test_different_hook_implementations_never_create_verifiable_evidence():
    def another_support():
        return True

    first = observe("daily", "next_open", session=hooks(lambda: True), require_linked_open=True)
    second = observe("daily", "next_open", session=hooks(another_support), require_linked_open=True)
    for doc in (first, second):
        assert not doc["evidence"] and not doc["records"][0]["evidence_refs"]
        assert doc["records"][0]["status"] == "unknown"
        assert doc["records"][0]["extensions"]["mini"]["data"]["preflight"] == "pass"


def test_sample_is_one_source_document_with_unique_records():
    script = Path(__file__).resolve().parents[1] / "tools" / "execution_metadata_sample.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--repository",
            SOURCE["repository"],
            "--commit",
            SOURCE["commit"],
            "--version",
            SOURCE["version"],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    doc = json.loads(result.stdout)
    assert doc["source"] == SOURCE
    assert {r["id"] for r in doc["records"]} == {"daily-next-open", "minute-next-close"}
    assert len(doc["records"]) == 2 and not doc["evidence"] and not doc["combinations"]


def test_extension_is_strict():
    data = observe("minute", "next_close")["records"][0]["extensions"]["mini"]["data"]
    validate_extension(data)
    for changed in (
        {**data, "extra": 1},
        {**data, "linked_open_required": 1},
        {**data, "settlement_feedback": "pass"},
    ):
        with pytest.raises(ValueError):
            validate_extension(changed)
