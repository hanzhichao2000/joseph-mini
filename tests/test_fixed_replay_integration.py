import json
from pathlib import Path

import pytest
import yaml
from test_batch_weights import run
from test_replay_manifest_multiselector import manifest_case

from joseph_mini.batch import BatchError


def fixed_manifest(tmp_path, monkeypatch, pure):
    import weight_stub

    path, _calls = manifest_case(tmp_path, monkeypatch)
    config = yaml.safe_load(path.read_text())
    if pure:
        config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
        monkeypatch.setattr(
            weight_stub.WeightStub, "catalog_products", ("CFFEX.IF",), raising=False
        )
    config["strategies"][0]["params"]["additional_instruments"] = ["CFFEX.IF2503"]
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize("pure", [False, True])
def test_fixed_catalog_replays_full_manifest_for_two_days(tmp_path, monkeypatch, pure):
    path = fixed_manifest(tmp_path, monkeypatch, pure)
    result = run(tmp_path, path, "fixed-manifest")
    assert {row["contract"] for row in result.run["strategies"][0]["universe"]} == {
        "CFFEX.IF2502",
        "CFFEX.IF2503",
    }
    assert result.run["account_daily"][0]["fees"] == pytest.approx(150)


@pytest.mark.parametrize("damage", ["wrong-source", "missing-day", "bad-record"])
def test_fixed_catalog_replay_requires_complete_unmodified_manifest(tmp_path, monkeypatch, damage):
    path = fixed_manifest(tmp_path, monkeypatch, True)
    config = yaml.safe_load(path.read_text())
    location = Path(config["dal"]["replay_manifests"]["future-contract-catalog"])
    manifest = json.loads(location.read_text())
    if damage == "wrong-source":
        manifest["source"] = "incorrect-source"
    elif damage == "bad-record":
        manifest["revisions"][-1]["record"]["content_digest"] = "0" * 64
    else:
        manifest["demand"] = [r for r in manifest["demand"] if r["day"] != "2025-01-02"]
        for revision in manifest["revisions"]:
            revision["scope"] = [r for r in revision["scope"] if r["day"] != "2025-01-02"]
        manifest["revisions"] = [r for r in manifest["revisions"] if r["scope"]]
    location.write_text(json.dumps(manifest))
    with pytest.raises(BatchError, match="future-contract-catalog"):
        run(tmp_path, path, "invalid-fixed-manifest")
    assert not (tmp_path / "invalid-fixed-manifest" / "manifest.json").exists()


def test_fixed_catalog_receipt_reads_only_requested_day_but_run_keeps_full_provenance(
    tmp_path, monkeypatch
):
    from joseph_dal.streaming import open_stream

    from joseph_mini import weights

    path = fixed_manifest(tmp_path, monkeypatch, True)
    original = weights._fixed_catalog_receipt
    days = []

    def checking(selector, day, previous, cutoff, instance, catalogs):
        for cell, result in catalogs:
            assert {d["day"] for d in result.manifest["demand"]} == {previous.isoformat()}
            assert all(part.day == previous for scoped in result.revisions for part in scoped.scope)
            stream = open_stream(result.revisions, "future-contract-catalog")
            try:
                rows = []
                while stream.peek() is not None:
                    rows.append(stream.next())
            finally:
                stream.close()
            assert rows and all(row["day"] == previous.isoformat() for row in rows)
            days.append(previous)
        return original(selector, day, previous, cutoff, instance, catalogs)

    monkeypatch.setattr(weights, "_fixed_catalog_receipt", checking)
    result = run(tmp_path, path, "scoped-fixed")
    assert {d.isoformat() for d in days} == {"2024-12-31", "2025-01-02"}
    records = [
        p
        for p in result.manifest["instances"][0]["provenance"]
        if p.get("capability") == "future-contract-catalog"
    ]
    assert {"2024-12-31", "2025-01-02"} <= {
        cell["day"] for record in records for rev in record["revisions"] for cell in rev["scope"]
    }
