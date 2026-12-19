"""Expected records must have independent file identity at the admission boundary."""

import os
from datetime import date
from hashlib import sha256
from types import SimpleNamespace

import pytest
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal.coverage import CoverageCell
from joseph_dal.preflight import PreflightResult
from test_batch_admit_errors import _config

from joseph_mini import batch


@pytest.mark.parametrize("capability", ["daily_bars", "trading_calendar"])
@pytest.mark.parametrize("kind", ["outside_copy", "inside_copy", "symlink", "hardlink"])
def test_expected_record_must_be_independent(tmp_path, monkeypatch, capability, kind):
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
    data = _config(tmp_path).model_dump(mode="json")
    data["dal"] = {
        "sources": {capability: ["provider"]},
        "revisions": {capability: [capability]},
        "expected_records": {capability: str(pin.relative_to(tmp_path))},
    }
    config = batch.BatchConfig.model_validate(data)
    providers = {"provider": SimpleNamespace(provider=SimpleNamespace(receipt_name=receipt.name))}
    calls = []

    def admit(*args, **kwargs):
        calls.append(kwargs["expected_record"])
        return "provider", PreflightResult((), [], {"revisions": []})

    monkeypatch.setattr(batch, "_admit", admit)
    cell = CoverageCell(capability, date(2025, 1, 2), "X")
    args = (config, capability, {cell})
    kwargs = {
        "required": {cell},
        "providers": providers,
        "work_dir": tmp_path,
        "base_dir": tmp_path,
    }
    if kind == "outside_copy":
        batch._admit_pinned(*args, **kwargs)
        assert calls == [record]
    else:
        with pytest.raises(batch.BatchError, match="invalid expected record"):
            batch._admit_pinned(*args, **kwargs)
        assert calls == []


def test_explicit_revision_rejects_multiple_providers(tmp_path):
    data = _config(tmp_path).model_dump(mode="json")
    data["dal"] = {
        "sources": {"daily_bars": ["one", "two"]},
        "revisions": {"daily_bars": ["revision"]},
        "expected_records": {"daily_bars": "expected.json"},
    }
    with pytest.raises(ValueError, match="explicit replay requires one provider per demand"):
        batch.BatchConfig.model_validate(data)
