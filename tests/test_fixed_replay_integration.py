import json
from datetime import date
from pathlib import Path

import pytest
import yaml
from test_batch_futures_v2 import BAR, CAT, _write_bundle, configure_bundle
from test_batch_weights import run

from joseph_mini.batch import BatchError


def test_fixed_bundle_replays_two_days_from_one_bundle(tmp_path, monkeypatch):
    path, ref, _pins = configure_bundle(tmp_path, monkeypatch)
    result = run(tmp_path, path, "fixed-bundle")
    assert result.instances["strategy-1"].tables["daily"]["trading_date"].to_pylist() == [
        date(2025, 1, 2),
        date(2025, 1, 3),
    ]
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert fills and {row["symbol"] for row in fills} == {"CFFEX.IF2502"}
    roles = json.loads(Path(ref.path).read_text())["roles"]
    assert {"2025-01-02", "2025-01-03"} <= {cell["day"] for cell in roles[CAT]["scope"]}


@pytest.mark.parametrize("damage", ["wrong-source", "missing-day", "bad-record"])
def test_fixed_catalog_replay_requires_unmodified_manifest_bundle(tmp_path, monkeypatch, damage):
    path, ref, _pins = configure_bundle(tmp_path, monkeypatch)
    config = yaml.safe_load(path.read_text())
    bpath = Path(ref.path)
    bdoc = json.loads(bpath.read_text())
    role = bdoc["roles"][CAT]
    if damage == "wrong-source":
        role["root"] = bdoc["roles"][BAR]["root"]
    elif damage == "bad-record":
        root = Path(role["root"])
        snapshot = json.loads((root / f"{role['pin']}.json").read_text())
        referenced_roots = sorted(
            {
                rev["root"]
                for batch in snapshot["batches"]
                for chunk in batch["manifest"]["chunks"]
                for rev in chunk["revisions"]
            }
        )
        target = next(
            parquet
            for rev_root in referenced_roots
            for parquet in sorted((root / rev_root).glob("partitions/*.parquet"))
        )
        target.write_bytes(target.read_bytes() + b"tamper")
    else:
        role["scope"] = [cell for cell in role["scope"] if cell["day"] != "2025-01-02"]
    _new_ref, new_pin = _write_bundle(tmp_path / f"{damage}-bundle.json", bdoc["roles"])
    config["dal"]["manifest"] = new_pin
    config_path = tmp_path / f"{damage}-config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="future-contract-catalog"):
        run(tmp_path, config_path, "invalid-bundle")
    assert not (tmp_path / "invalid-bundle" / "manifest.json").exists()


def test_fixed_catalog_bundle_scope_and_replay_provenance_cover_catalog_days(tmp_path, monkeypatch):
    path, ref, _pins = configure_bundle(tmp_path, monkeypatch)
    before = Path(ref.path).read_bytes()
    result = run(tmp_path, path, "bundle-provenance")
    assert Path(ref.path).read_bytes() == before

    roles = json.loads(before)["roles"]
    assert {"2024-12-31", "2025-01-02"} <= {cell["day"] for cell in roles[CAT]["scope"]}
    records = [
        p
        for p in result.manifest["instances"][0]["provenance"]
        if p.get("capability") == "future-contract-catalog"
    ]
    assert records
    assert all(rev["content_digest"] and rev["source"] for p in records for rev in p["revisions"])
    assert {"2025-01-02", "2025-01-03"} <= {
        cell["day"] for record in records for rev in record["revisions"] for cell in rev["scope"]
    }
