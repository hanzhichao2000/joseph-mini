import hashlib
import json
from datetime import date
from pathlib import Path

import pytest
from joseph_dal import CoverageCell, Window, publish_revision
from joseph_dal.batch import discover_batch_providers, select_preflight
from joseph_dal.exceptions import RevisionVerificationError

from joseph_mini.batch import _admit_cached
from joseph_mini.batch_config import load_config
from joseph_mini.input_manifest import build_input_manifest


@pytest.fixture
def cached_bars(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/batch-fixture"))
    import batch_fixture

    cache = tmp_path / "cache"
    namespace = cache / ("provider-" + hashlib.sha256(b"fixture").hexdigest())
    namespace.mkdir(parents=True)
    cells = {
        CoverageCell("contract-bars-5m", date(2025, 1, day), symbol)
        for day in (2, 3)
        for symbol in ("IF", "IC")
    }
    for cell in cells:
        rows = [
            {
                "day": cell.day.isoformat(),
                "subject": cell.symbol,
                "timestamp": f"{cell.day}T09:30:00+00:00",
            }
        ]
        publish_revision(
            batch_fixture._Rows(rows),
            cell.capability_id,
            Window(start=cell.day, end=cell.day),
            namespace / f"{cell.day}-{cell.symbol}",
            receipt_name="receipt.json",
        )
    return cache, cells, discover_batch_providers([batch_fixture])


def test_manifest_validates_against_dal(cached_bars, tmp_path, monkeypatch):
    cache, cells, providers = cached_bars
    monkeypatch.setattr(
        providers["fixture"].provider, "acquire", lambda *a, **kw: pytest.fail("acquire")
    )
    manifest = build_input_manifest(
        cache,
        "fixture",
        "contract-bars-5m",
        cells,
        work_dir=tmp_path / "build",
        providers=providers,
    )
    _, result = select_preflight(
        cells, ["fixture"], providers, work_dir=tmp_path / "replay", manifest=manifest
    )
    assert result.manifest["status"] == "success"
    assert len(result.revisions) == 4
    assert all(
        row["record"] == json.loads(revision.revision.record.to_json())
        for row, revision in zip(manifest["revisions"], result.revisions, strict=True)
    )


def test_uncovered_demand_is_reported(cached_bars, tmp_path):
    cache, cells, providers = cached_bars
    missing = CoverageCell("contract-bars-5m", date(2025, 1, 4), "IF")
    with pytest.raises(ValueError, match="2025-01-04.*IF"):
        build_input_manifest(
            cache,
            "fixture",
            "contract-bars-5m",
            cells | {missing},
            work_dir=tmp_path / "build",
            providers=providers,
        )


def test_daily_subset_reuses_full_demand(cached_bars, tmp_path, monkeypatch):
    cache_dir, cells, providers = cached_bars
    capability = "contract-bars-5m"
    manifest = build_input_manifest(
        cache_dir, "fixture", capability, cells, work_dir=tmp_path / "build", providers=providers
    )
    config = load_config(
        Path("examples/batch-fixture/config.yaml"), start="2025-01-02", end="2025-01-03"
    )
    config.dal.sources[capability] = ["fixture"]
    from joseph_mini import batch

    calls = []
    original = batch.select_preflight

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(batch, "select_preflight", count)
    admissions = {}
    results = []
    for day in (2, 3):
        daily = {cell for cell in cells if cell.day.day == day}
        results.append(
            _admit_cached(
                config,
                capability,
                daily,
                providers,
                admissions,
                work_dir=tmp_path / "replay",
                cache_dir=None,
                manifests={capability: manifest},
                allow_manifest_subset=True,
            )
        )
    assert len(calls) == 1
    assert results[0] is results[1]


def test_replay_rejects_changed_pin(cached_bars, tmp_path):
    cache_dir, cells, providers = cached_bars
    manifest = build_input_manifest(
        cache_dir,
        "fixture",
        "contract-bars-5m",
        cells,
        work_dir=tmp_path / "build",
        providers=providers,
    )
    manifest["revisions"][0]["record"]["revision_id"] = "changed"
    with pytest.raises((RevisionVerificationError, ValueError)):
        select_preflight(
            cells, ["fixture"], providers, work_dir=tmp_path / "replay", manifest=manifest
        )
