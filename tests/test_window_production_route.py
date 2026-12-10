import hashlib
from datetime import date
from types import ModuleType

import pytest
import yaml
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import CapabilityDeclaration, CoverageCell, discover_batch_providers
from joseph_dal.coverage import Coverage
from joseph_dal.republication import authority_lineage
from joseph_dal.verify import admit_receipt_file
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, run

from joseph_mini import batch


@pytest.mark.parametrize("required", [False, True])
def test_published_file_window_uses_real_dal_partial_route(tmp_path, monkeypatch, required):
    """A verified missing future bar is harmless until the session selects it."""
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None if required else "2025-01-02")
    data["contract-bars-5m"] = [
        row for row in data["contract-bars-5m"] if row["day"] != "2025-01-03"
    ]
    path = _selector_config(build, data)
    config = yaml.safe_load(path.read_text())
    config["strategies"][0]["params"]["weight"] = 0.0
    path.write_text(yaml.safe_dump(config))

    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    if required:
        with pytest.raises(batch.BatchError, match="insufficient coverage for contract-bars-5m"):
            run(tmp_path, path, "seed")
    else:
        run(tmp_path, path, "seed")
    cache = tmp_path / "seed-work" / "cache"

    import batch_fixture

    fixture = batch_fixture.FixtureProvider
    monkeypatch.setattr(fixture, "transports", ("file",))
    monkeypatch.setattr(fixture, "published_only", True, raising=False)
    monkeypatch.setattr(
        fixture,
        "closed_week_before_for_revision",
        staticmethod(lambda revision: date(2026, 1, 5)),
        raising=False,
    )

    class Authority:
        provider_id = "authority"
        transports = ("file",)
        published_only = True
        capabilities = (
            CapabilityDeclaration(
                capability_id="contract-authority",
                schema_version="1",
                source="authority",
                history_mode="by_date",
            ),
        )

        @staticmethod
        def compatible(revision):
            return revision.record.source == "authority"

        @staticmethod
        def closed_week_before_for_revision(revision):
            return date(2026, 1, 5)

        @staticmethod
        def coverage(revision):
            return Coverage(
                "authority",
                "1",
                frozenset(
                    CoverageCell("contract-authority", date.fromisoformat(day), None)
                    for day in ("2024-12-31", "2025-01-02", "2025-01-03")
                ),
                True,
            )

        @staticmethod
        def iter_events(revision, capability):
            return iter(())

    module = ModuleType("fixture_authority")
    module.DAL_PROVIDERS = {"authority": Authority}
    monkeypatch.setitem(__import__("sys").modules, module.__name__, module)
    records = []
    for receipt in cache.rglob("receipt.json"):
        revision = admit_receipt_file(receipt.parent, receipt.name)
        if revision.record.capability_id in batch._GOVERNED:
            records.append(revision.record)
    root = cache / ("provider-" + hashlib.sha256(b"authority").hexdigest()) / "authority"
    root.mkdir(parents=True)
    payload = authority_lineage(records)
    (root / "lineage.json").write_bytes(payload)
    files = (
        RevisionFile(
            path="lineage.json", size=len(payload), digest=hashlib.sha256(payload).hexdigest()
        ),
    )
    record = RevisionRecord(
        capability_id="contract-authority",
        schema_version="1",
        source="authority",
        revision_id="synthetic-authority",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(
            "contract-authority", "1", "authority", files
        ),
    )
    (root / "receipt.json").write_text(record.to_json())

    config["plugins"].append(module.__name__)
    config["dal"]["cache_dir"] = str(cache)
    config["dal"]["sources"]["contract-authority"] = ["authority"]
    path.write_text(yaml.safe_dump(config))
    if required:
        decisions = []
        original_decide = WeightStub.decide

        def capture(self, as_of, view):
            decisions.append(as_of.date())
            return original_decide(self, as_of, view)

        monkeypatch.setattr(WeightStub, "decide", capture)
        with pytest.raises(
            batch.BatchError,
            match=r"contract-bars-5m: required cells missing for CFFEX\.IF2502 on 2025-01-03",
        ):
            run(tmp_path, path, "real-window")
        assert date(2025, 1, 2) in decisions
        assert date(2025, 1, 3) not in decisions
        return

    result = run(tmp_path, path, "real-window")
    universe = result.run["strategies"][0]["universe"]
    assert {row["status"] for row in universe if row["day"] == "2025-01-02"} == {"resolved"}
    assert {row["status"] for row in universe if row["day"] == "2025-01-03"} == {"null"}
    assert any(row.get("pinned") is False for row in result.manifest["instances"][0]["provenance"])

    # The actual published bar cell is absent; selecting it must fail at its read.
    cells = {
        CoverageCell("contract-bars-5m", date(2025, 1, 2), "IF"),
        CoverageCell("contract-bars-5m", date(2025, 1, 3), "IF"),
    }
    window = batch._WindowAdmission(
        "contract-bars-5m",
        cells,
        ["fixture"],
        discover_batch_providers([batch_fixture]),
        work_dir=tmp_path / "required",
        cache_dir=cache,
    )
    with pytest.raises(batch.BatchError, match="required cells missing"):
        window.select({CoverageCell("contract-bars-5m", date(2025, 1, 3), "IF")})
