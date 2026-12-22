import json
from datetime import date
from pathlib import Path

import pytest
import yaml
from joseph_dal import FUTURE_CONTRACT_AUTHORITY
from joseph_dal.universe_filter import Resolved
from test_batch_weights import run
from test_window_pinned_multi import build_case

from joseph_mini import batch


def manifest_case(tmp_path, monkeypatch, missing=False):
    path, calls, _entered = build_case(tmp_path, monkeypatch, "pinned", False)
    config = yaml.safe_load(path.read_text())
    roots = config["dal"].pop("revisions")
    config["dal"]["revisions"] = {FUTURE_CONTRACT_AUTHORITY: roots[FUTURE_CONTRACT_AUTHORITY]}
    manifest_paths = {}
    for capability, directories in roots.items():
        if capability == FUTURE_CONTRACT_AUTHORITY:
            continue
        manifest = {
            "status": "success",
            "source": "fixture",
            "schema_version": "1",
            "capability_id": capability,
            "revisions": [],
            "demand": {},
        }
        for root in directories:
            directory = Path(root)
            record = json.loads((directory / "receipt.json").read_text())
            filename = "coverage.json" if capability == "execution-costs" else "rows.json"
            rows = json.loads((directory / filename).read_text())
            cells = {
                (row["day"], row["subject"] or ""): {
                    "capability_id": capability,
                    "day": row["day"],
                    "symbol": row["subject"],
                    **({"interval": 5} if capability == "future-bar-minute" else {}),
                }
                for row in rows
            }
            if missing and capability == "contract-observation":
                cells = {k: v for k, v in cells.items() if k[1] != "CFFEX.IF2503"}
            if not cells:
                continue
            manifest["revisions"].append(
                {
                    "root": str(directory),
                    "record": record,
                    "scope": [cells[k] for k in sorted(cells)],
                }
            )
            manifest["demand"].update(cells)
        manifest["demand"] = [manifest["demand"][k] for k in sorted(manifest["demand"])]
        dest = tmp_path / f"{capability}.manifest.json"
        dest.write_text(json.dumps(manifest))
        manifest_paths[capability] = str(dest)
    config["dal"]["replay_manifests"] = manifest_paths
    path.write_text(yaml.safe_dump(config))
    return path, calls


def test_complete_cross_day_manifest_allows_two_selectors(tmp_path, monkeypatch):
    path, calls = manifest_case(tmp_path, monkeypatch)
    result = run(tmp_path, path, "manifest-run")
    assert {"CFFEX.IF2502", "CFFEX.IF2503"} <= {
        f["symbol"] for f in result.instances["strategy-1"].tables["fills"].to_pylist()
    }
    assert {v.receipt.day for _, v in calls if isinstance(v, Resolved)} == {
        date(2025, 1, 2),
        date(2025, 1, 3),
    }
    assert {s for s, v in calls if isinstance(v, Resolved)} == {"CFFEX.IF%1", "CFFEX.IF%2"}


def test_manifest_missing_observation_fails_without_publish(tmp_path, monkeypatch):
    path, _calls = manifest_case(tmp_path, monkeypatch, missing=True)
    with pytest.raises(batch.BatchError, match="contract-observation"):
        run(tmp_path, path, "manifest-gap")
    assert not (tmp_path / "manifest-gap" / "manifest.json").exists()


@pytest.mark.parametrize("damage", ["wrong-source", "missing-catalog-day", "bad-record"])
def test_manifest_identity_and_missing_catalog_fail_closed(tmp_path, monkeypatch, damage):
    path, _ = manifest_case(tmp_path, monkeypatch)
    cfg = yaml.safe_load(path.read_text())
    f = Path(cfg["dal"]["replay_manifests"]["future-contract-catalog"])
    manifest = json.loads(f.read_text())
    if damage == "wrong-source":
        manifest["source"] = "not-the-declared-source"
    elif damage == "missing-catalog-day":
        target = "2025-01-02"
        manifest["demand"] = [r for r in manifest["demand"] if r["day"] != target]
        for revision in manifest["revisions"]:
            revision["scope"] = [r for r in revision["scope"] if r["day"] != target]
        manifest["revisions"] = [r for r in manifest["revisions"] if r["scope"]]
    else:
        manifest["revisions"][-1]["record"]["content_digest"] = "0" * 64
    f.write_text(json.dumps(manifest))
    with pytest.raises(batch.BatchError, match="future-contract-catalog"):
        run(tmp_path, path, "invalid-manifest")
    assert not (tmp_path / "invalid-manifest" / "manifest.json").exists()
