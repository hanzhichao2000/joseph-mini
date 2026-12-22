"""Expected records must have independent file identity at the DAL admission boundary."""

import os
from hashlib import sha256
from types import SimpleNamespace

import pytest
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import SPOT_BAR, TRADING_CALENDAR, AdmissionError, resolve_expected_record

from joseph_mini import batch
from joseph_mini.batch_config import ConfigError


@pytest.mark.parametrize("capability", [SPOT_BAR, TRADING_CALENDAR])
@pytest.mark.parametrize("kind", ["outside_copy", "inside_copy", "symlink", "hardlink"])
def test_expected_record_must_be_independent(tmp_path, capability, kind):
    root = tmp_path / capability
    root.mkdir()
    payload = b"data"
    files = (RevisionFile(path="data", size=len(payload), digest=sha256(payload).hexdigest()),)
    record = RevisionRecord(
        capability_id=capability,
        schema_version="1",
        source="fixture",
        revision_id="revision",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(capability, "1", "fixture", files),
    )
    receipt = root / "custom-receipt.json"
    receipt.write_text(record.to_json())
    pin = (root if kind == "inside_copy" else tmp_path) / "expectation.json"
    if kind in ("outside_copy", "inside_copy"):
        pin.write_text(receipt.read_text())
    elif kind == "symlink":
        pin.symlink_to(receipt)
    else:
        os.link(receipt, pin)
    registration = SimpleNamespace(
        provider=SimpleNamespace(receipt_name=receipt.name),
        capabilities={
            capability: SimpleNamespace(source="fixture", schema_version="1"),
        },
    )
    providers = {"provider": registration}
    args = (capability, pin, [root], ["provider"], providers)
    if kind == "outside_copy":
        assert resolve_expected_record(*args, base_dir=tmp_path) == record
    else:
        with pytest.raises(AdmissionError, match=f"capability '{capability}'"):
            resolve_expected_record(*args, base_dir=tmp_path)


def test_explicit_revision_rejects_multiple_providers(tmp_path):
    data = {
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
                "params": {"quantity": 2},
            }
        ],
        "dal": {
            "sources": {SPOT_BAR: ["one", "two"]},
            "revisions": {SPOT_BAR: ["revision"]},
            "expected_records": {SPOT_BAR: "expected.json"},
        },
    }
    with pytest.raises(
        (ValueError, ConfigError),
        match="explicit replay for capability 'spot-bar' requires one provider",
    ):
        batch.BatchConfig.model_validate(data)
