import copy
import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256

import pytest
import yaml
from joseph_dal import AdmissionContext, AdmissionRequest
from joseph_dal.row_registration import register_row_provider
from joseph_dal.schemas import default_registry
from test_daily_securities import _build_controlled_manifest

from joseph_mini.fixed_securities import (
    FixedCandidate,
    FixedSelectionError,
    _scope,
    freeze_securities_inputs,
)


def inputs(tmp_path, monkeypatch):
    import joseph_dal

    manifests = {}
    original = joseph_dal.role_from_preflight_manifest

    def capture(manifest):
        manifests[manifest["capability_id"]] = copy.deepcopy(manifest)
        return original(manifest)

    monkeypatch.setattr(joseph_dal, "role_from_preflight_manifest", capture)
    cfg_path, _, calls = _build_controlled_manifest(tmp_path, monkeypatch)
    cfg = yaml.safe_load(cfg_path.read_text())
    factories = sys.modules["controlled_sec_manifest_plugin"].DAL_PROVIDERS
    providers = {
        name: register_row_provider(factory.create(), registry=default_registry())
        for name, factory in factories.items()
    }
    demands = {
        cap: frozenset().union(*(_scope(cap, item["scope"]) for item in manifest["revisions"]))
        for cap, manifest in manifests.items()
    }
    request = AdmissionRequest(
        demands=demands,
        sources=cfg["dal"]["sources"],
        providers=providers,
        work_dir=tmp_path / "selection-work",
        context=AdmissionContext(instrument_kind="etf", cutoff=datetime(2025, 1, 10, tzinfo=UTC)),
    )
    return request, FixedCandidate(manifests, providers, {}), calls


def test_successful_receipts_freeze_and_reject_ambiguity(tmp_path, monkeypatch):
    request, candidate, calls = inputs(tmp_path, monkeypatch)
    before = len(calls)
    result = freeze_securities_inputs(tmp_path / "fixed.json", request, [candidate])
    assert sha256(result.manifest.path.read_bytes()).hexdigest() == result.manifest.sha256
    doc = json.loads(result.manifest.path.read_text())
    assert set(doc["roles"]) == set(request.demands)
    assert all("revisions" in role for role in doc["roles"].values())
    assert len(calls) == before
    from joseph_mini.batch_cli import main
    from joseph_mini.batch_results import read_results

    config_path = tmp_path / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["dal"]["manifest"] = {
        "path": str(result.manifest.path),
        "sha256": result.manifest.sha256,
    }
    config_path.write_text(yaml.safe_dump(config))
    out = tmp_path / "output"
    assert main(["batch", "--path-config", str(config_path), "--dir-output", str(out)]) == 0
    tables = read_results(out).instances["strategy-1"].tables
    dividends = [r for r in tables["ledger"].to_pylist() if r["entry_type"] == "DIVIDEND"]
    assert len(dividends) == 1 and dividends[0]["amount"] > 0
    assert not any(
        str(r["trading_date"]) == "2025-01-07" and r["symbol"] == "NYSE_ARCA.B"
        for r in tables["fills"].to_pylist()
    )
    assert len(calls) == before
    with pytest.raises(FileExistsError):
        freeze_securities_inputs(tmp_path / "fixed.json", request, [candidate])
    with pytest.raises(FixedSelectionError, match="found 2"):
        freeze_securities_inputs(tmp_path / "ambiguous.json", request, [candidate, candidate])
    assert not (tmp_path / "ambiguous.json").exists()
    assert len(calls) == before


def test_missing_evidence_and_scope_fail_closed(tmp_path, monkeypatch):
    request, candidate, _ = inputs(tmp_path, monkeypatch)
    invalid = copy.deepcopy(candidate.roles)
    invalid["corporate-action"]["status"] = "partial"
    with pytest.raises(FixedSelectionError, match="successful receipt"):
        freeze_securities_inputs(
            tmp_path / "bad.json", request, [replace(candidate, roles=invalid)]
        )
    invalid = copy.deepcopy(candidate.roles)
    invalid["security-status"]["revisions"][0]["scope"].pop()
    with pytest.raises(FixedSelectionError, match="found 0"):
        freeze_securities_inputs(
            tmp_path / "short.json", request, [replace(candidate, roles=invalid)]
        )
    assert not (tmp_path / "bad.json").exists()
    assert not (tmp_path / "short.json").exists()


def test_requires_cutoff_and_verified_source(tmp_path, monkeypatch):
    request, candidate, _ = inputs(tmp_path, monkeypatch)
    with pytest.raises(FixedSelectionError, match="cutoff"):
        freeze_securities_inputs(
            tmp_path / "no-clock.json", replace(request, context=AdmissionContext()), [candidate]
        )
    early = AdmissionContext(instrument_kind="etf", cutoff=datetime(2025, 1, 1, tzinfo=UTC))
    with pytest.raises(FixedSelectionError, match="admission evidence"):
        freeze_securities_inputs(
            tmp_path / "late.json", replace(request, context=early), [candidate]
        )
    corrupt = copy.deepcopy(candidate.roles)
    corrupt["spot-bar"]["revisions"][0]["record"]["content_digest"] = "0" * 64
    with pytest.raises(FixedSelectionError, match="admission evidence"):
        freeze_securities_inputs(
            tmp_path / "bad-source.json", request, [replace(candidate, roles=corrupt)]
        )
    assert not (tmp_path / "no-clock.json").exists()
    assert not (tmp_path / "bad-source.json").exists()


def test_dal_rejects_existing_snapshot_before_admission(tmp_path, monkeypatch):
    from joseph_dal import ConfigError

    request, candidate, calls = inputs(tmp_path, monkeypatch)
    mixed = replace(request, lake_snapshots={"spot-bar": object()})
    target = tmp_path / "mixed.json"
    before = len(calls)
    with pytest.raises(FixedSelectionError) as error:
        freeze_securities_inputs(target, mixed, [candidate])
    assert isinstance(error.value.__cause__, ConfigError)
    assert "manifest cannot be combined" in str(error.value.__cause__)
    assert not target.exists() and len(calls) == before
