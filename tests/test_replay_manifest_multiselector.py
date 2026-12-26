import hashlib
import json
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml
from joseph_dal.universe_filter import Resolved, activate_filters
from test_batch_futures_v2 import (
    BAR,
    CAT,
    _selector_bundle,
    _write_bundle,
    configure_bundle,
    shanghai,
)
from test_batch_weights import run

from joseph_mini.batch import BatchError
from joseph_mini.batch_weight_replay import _admit_selector_inputs


def test_complete_cross_day_manifest_allows_two_selectors(tmp_path):
    state, days = _selector_bundle(tmp_path)
    plugins = activate_filters(["futures"])
    resolved = []
    for formal, previous in ((days[2], days[1]), (days[3], days[2])):
        cutoff = datetime.fromisoformat(shanghai(formal.isoformat(), "09:35"))
        for selector in ("CFFEX.IF%1", "CFFEX.IF%2"):
            plugin, inputs, options, _ = _admit_selector_inputs(
                selector,
                day=formal,
                previous_day=previous,
                cutoff=cutoff,
                config=_filter_config(),
                instance_id="s1",
                universe_plugins=plugins,
                admission_cache=state,
                work_dir=tmp_path / f"selector-{selector[-2:]}-{formal}",
                cache=None,
                manifests={},
                calendar=list(days),
                expiry_schedule={},
                provenance=[],
            )
            outcome = plugin.resolve(
                formal,
                previous,
                {**inputs, "cutoff": cutoff},
                selector,
                "s1",
                dict(options),
            )
            assert isinstance(outcome, Resolved), outcome
            assert outcome.receipt.input_identities
            resolved.append((selector, outcome.contract, outcome.receipt.day))
    assert {item[0] for item in resolved} == {"CFFEX.IF%1", "CFFEX.IF%2"}
    assert {item[1] for item in resolved} == {"CFFEX.IF2502", "CFFEX.IF2503"}
    assert {item[2] for item in resolved} == {date(2024, 12, 31), date(2025, 1, 2)}


def _filter_config():
    from types import SimpleNamespace

    return SimpleNamespace(filters=SimpleNamespace(filters={}))


def test_manifest_missing_daily_bar_fails_without_publish(tmp_path):
    from joseph_mini.batch_config import DalConfig

    state, days = _selector_bundle(tmp_path)
    original_manifest = Path(state.config.dal.manifest.path)
    doc = json.loads(original_manifest.read_text())
    target = days[2].isoformat()
    removed = 0
    for role in doc["roles"].get(BAR, {}).get("revisions", []):
        kept = []
        for cell in role["scope"]:
            if cell["day"] == target and cell.get("symbol") == "CFFEX.IF2503":
                removed += 1
            else:
                kept.append(cell)
        role["scope"] = kept
    assert removed
    narrowed_doc = {
        k: v for k, v in state.config.dal.model_dump(exclude_unset=True).items() if k != "manifest"
    }
    _ref, manifest_ref = _write_bundle(tmp_path / "narrowed-bundle.json", doc["roles"])
    narrowed_doc["manifest"] = manifest_ref
    state.config.dal = DalConfig.model_validate(narrowed_doc)

    plugins = activate_filters(["futures"])
    formal, previous = days[3], days[2]
    cutoff = datetime.fromisoformat(shanghai(formal.isoformat(), "09:35"))
    with pytest.raises(BatchError, match="future-bar"):
        plugin, inputs, options, _ = _admit_selector_inputs(
            "CFFEX.IF%1",
            day=formal,
            previous_day=previous,
            cutoff=cutoff,
            config=_filter_config(),
            instance_id="s1",
            universe_plugins=plugins,
            admission_cache=state,
            work_dir=tmp_path / "selector-gap",
            cache=None,
            manifests={},
            calendar=list(days),
            expiry_schedule={},
            provenance=[],
        )
        plugin.resolve(
            formal,
            previous,
            {**inputs, "cutoff": cutoff},
            "CFFEX.IF%1",
            "s1",
            dict(options),
        )
    assert not (tmp_path / "manifest-gap" / "manifest.json").exists()


@pytest.mark.parametrize("damage", ["wrong-pin", "missing-catalog-day", "bad-record"])
def test_manifest_identity_and_missing_catalog_fail_closed(tmp_path, monkeypatch, damage):
    path, ref, _pins = configure_bundle(tmp_path / "case", monkeypatch)
    bpath = Path(ref.path)
    doc = json.loads(bpath.read_text())
    cat = doc["roles"][CAT]
    if damage == "wrong-pin":
        cat["pin"] = "0" * 64
    elif damage == "missing-catalog-day":
        target = "2025-01-02"
        cat["scope"] = [s for s in cat["scope"] if s["day"] != target]
    else:
        doc["roles"]["future-bar-minute"]["revisions"][0]["content_digest"] = "0" * 64
    raw = json.dumps(doc, indent=1, sort_keys=True).encode() + b"\n"
    bpath.write_bytes(raw)
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["dal"]["manifest"]["sha256"] = hashlib.sha256(raw).hexdigest()
    Path(path).write_text(yaml.safe_dump(cfg))
    with pytest.raises(BatchError, match="future-contract-catalog|future-bar-minute"):
        run(tmp_path / "case", path, "invalid-manifest")
    assert not (tmp_path / "case" / "invalid-manifest" / "manifest.json").exists()
