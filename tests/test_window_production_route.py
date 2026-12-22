import hashlib
import json
from datetime import date
from types import ModuleType, SimpleNamespace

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

from joseph_mini import batch, batch_authority
from joseph_mini.batch_results import resolve_manifest_receipts


def _publish_authority(root, payload):
    root.mkdir(parents=True)
    (root / "lineage.json").write_bytes(payload)
    files = (
        RevisionFile(
            path="lineage.json", size=len(payload), digest=hashlib.sha256(payload).hexdigest()
        ),
    )
    record = RevisionRecord(
        capability_id="future-contract-authority",
        schema_version="1",
        source="authority",
        revision_id="synthetic-authority",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(
            "future-contract-authority", "1", "authority", files
        ),
    )
    (root / "receipt.json").write_text(record.to_json())
    return record


@pytest.mark.parametrize(
    "required,mode", [(False, "env"), (True, "env"), (False, "pin"), (False, "full")]
)
def test_published_file_window_uses_real_dal_partial_route(tmp_path, monkeypatch, required, mode):
    """A verified missing future bar is harmless until the session selects it."""
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None if required else "2025-01-02")
    data["future-bar-minute"] = [
        row for row in data["future-bar-minute"] if row["day"] != "2025-01-03"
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
        with pytest.raises(batch.BatchError, match="insufficient coverage for future-bar-minute"):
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
                capability_id="future-contract-authority",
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
                    CoverageCell("future-contract-authority", date.fromisoformat(day), None)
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
    record = _publish_authority(root, authority_lineage(records))

    config["plugins"].append(module.__name__)
    config["dal"]["cache_dir"] = str(cache)
    marker = "JOSEPH_DAL_AUTHORITY"
    monkeypatch.delenv(marker, raising=False)
    if mode == "env" and not required:
        with monkeypatch.context() as guard:
            guard.setattr(batch, "_plan", lambda *a, **k: pytest.fail("read before authority"))
            path.write_text(yaml.safe_dump(config))
            with pytest.raises(batch.BatchError, match="future-contract-authority"):
                run(tmp_path, path, "undeclared")
            config["dal"]["sources"]["future-contract-authority"] = ["authority"]
            path.write_text(yaml.safe_dump(config))
            with pytest.raises(batch.BatchError, match=marker):
                run(tmp_path, path, "missing")
            guard.setenv(marker, str(tmp_path))
            with pytest.raises(batch.BatchError, match="cache"):
                run(tmp_path, path, "escape")
    config["dal"]["sources"]["future-contract-authority"] = ["authority"]
    if mode == "env":
        monkeypatch.setenv(marker, str(root.relative_to(cache)))
    else:
        monkeypatch.setenv(marker, str(tmp_path / "unusable"))
        config["dal"]["revisions"] = {"future-contract-authority": [str(root)]}
        if mode == "full":
            config["dal"].pop("cache_dir")
            revisions = {}
            for file in cache.rglob("receipt.json"):
                capability = json.loads(file.read_bytes())["capability_id"]
                revisions.setdefault(capability, []).append(str(file.parent))
            config["dal"]["revisions"] = revisions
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
            match=r"future-bar-minute: required cells missing for CFFEX\.IF2502 on 2025-01-03",
        ):
            run(tmp_path, path, "real-window")
        assert date(2025, 1, 2) in decisions
        assert date(2025, 1, 3) not in decisions
        return

    result = run(tmp_path, path, "real-window")
    universe = result.run["strategies"][0]["universe"]
    assert {row["status"] for row in universe if row["day"] == "2025-01-02"} == {"resolved"}
    assert {row["status"] for row in universe if row["day"] == "2025-01-03"} == {"null"}
    marker_row = result.run["contract_authority"]
    assert marker_row == {
        "capability": "future-contract-authority",
        "pinned": mode != "env",
        "receipt": record.model_dump(mode="json"),
    }
    assert marker_row in resolve_manifest_receipts(result.manifest)["instances"][0]["provenance"]
    if mode in {"pin", "env"}:
        lineage = root / "lineage.json"
        if mode == "pin":
            backup = root.with_name("valid-fallback")
            _publish_authority(backup, lineage.read_bytes())
            monkeypatch.setenv(marker, str(backup))
        lineage.write_bytes(b"!" * lineage.stat().st_size)
        monkeypatch.setattr(batch, "_plan", lambda *a, **k: pytest.fail("read before authority"))
        with pytest.raises(batch.BatchError, match="contract authority"):
            run(tmp_path, path, "corrupt")
        assert root.exists()

    # The actual published bar cell is absent; selecting it must fail at its read.
    cells = {
        CoverageCell("future-bar-minute", date(2025, 1, 2), "IF", 5),
        CoverageCell("future-bar-minute", date(2025, 1, 3), "IF", 5),
    }
    window = batch._WindowAdmission(
        "future-bar-minute",
        cells,
        ["fixture"],
        discover_batch_providers([batch_fixture]),
        work_dir=tmp_path / "required",
        cache_dir=cache,
    )
    with pytest.raises(batch.BatchError, match="required cells missing"):
        window.select({CoverageCell("future-bar-minute", date(2025, 1, 3), "IF", 5)})


@pytest.mark.parametrize("kind", ["managed", "external", "symlink", "replacement"])
def test_only_corrupt_owned_authority_in_cache_retires(tmp_path, monkeypatch, kind):
    from joseph_dal._cache_store import mark_managed
    from joseph_dal.exceptions import RevisionVerificationError

    cache = tmp_path / "cache"
    namespace = cache / ("provider-" + hashlib.sha256(b"authority").hexdigest())
    namespace.mkdir(parents=True)
    root = (tmp_path if kind == "external" else namespace) / "entry"

    def corrupt(target):
        record = _publish_authority(target, b"before")
        stat = target.stat()
        mark_managed(target, "receipt.json", record, (stat.st_dev, stat.st_ino))
        (target / "lineage.json").write_bytes(b"after!")

    if kind == "symlink":
        root.symlink_to(tmp_path / "external", target_is_directory=True)
    corrupt(root.resolve())
    if kind == "replacement":

        def replace_on_error(path, name, pin=None):
            try:
                return admit_receipt_file(path, name, pin)
            except RevisionVerificationError:
                root.rename(namespace / "old")
                corrupt(root)
                raise

        monkeypatch.setattr(batch_authority, "admit_receipt_file", replace_on_error)
    authority = batch_authority.AUTHORITY
    config = SimpleNamespace(
        dal=SimpleNamespace(sources={authority: ["authority"]}, revisions={authority: [root]})
    )
    registration = SimpleNamespace(
        provider=object(),
        transports=("file",),
        capabilities={authority: SimpleNamespace(source="authority", schema_version="1")},
    )
    with pytest.raises(RevisionVerificationError):
        batch_authority.resolve_authority(
            config, {"authority": registration}, tmp_path, cache, batch._GOVERNED
        )
    if kind == "managed":
        assert not root.exists()
    else:
        assert (root / "lineage.json").read_bytes() == b"after!"
        if kind == "symlink":
            assert root.is_symlink()


def test_regular_file_provider_ignores_authority_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(batch_authority.LOCATION, "missing")
    config = SimpleNamespace(dal=SimpleNamespace(sources={"future-bar": ["sample"]}))
    registration = SimpleNamespace(provider=object(), transports=("file",))
    assert (
        batch_authority.resolve_authority(
            config, {"sample": registration}, tmp_path, tmp_path, batch._GOVERNED
        )
        is None
    )


def test_historical_authority_requires_independent_exact_record(tmp_path):
    from joseph_dal.exceptions import RevisionVerificationError
    from joseph_dal.legacy_adapter import LegacyAdapter, register_legacy_adapter

    root = tmp_path / "historical"
    original = _publish_authority(root, b'{"derived_from":[]}')
    old = original.model_copy(
        update={
            "capability_id": "contract-authority",
            "content_digest": RevisionRecord.compute_content_digest(
                "contract-authority", original.schema_version, original.source, original.files
            ),
        }
    )
    (root / "receipt.json").write_text(old.to_json())
    # Name one complete source identity so the historical lineage itself is valid.
    source_root = tmp_path / "source"
    source = _publish_authority(source_root, b"{}")
    payload = authority_lineage([source])
    (root / "lineage.json").write_bytes(payload)
    files = (
        RevisionFile(
            path="lineage.json", size=len(payload), digest=hashlib.sha256(payload).hexdigest()
        ),
    )
    old = old.model_copy(
        update={
            "files": files,
            "content_digest": RevisionRecord.compute_content_digest(
                "contract-authority", old.schema_version, old.source, files
            ),
        }
    )
    (root / "receipt.json").write_text(old.to_json())
    expected = tmp_path / "independent.json"
    expected.write_text(old.to_json())
    reg = register_legacy_adapter(
        LegacyAdapter(
            "authority-old",
            "authority",
            "authority",
            "1",
            "contract-authority",
            lambda _: Coverage(
                "authority",
                "1",
                frozenset({CoverageCell("contract-authority", date(2030, 1, 2), None)}),
                True,
            ),
            lambda *_: (),
        )
    )
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={"future-contract-authority": ["authority"]},
            revisions={"future-contract-authority": [root]},
            expected_records={"future-contract-authority": expected},
        )
    )
    authority = batch_authority.resolve_authority(
        config, {"authority": reg}, tmp_path, tmp_path, batch._GOVERNED
    )
    assert authority.revision.record == old and authority.expected_record == old
    from joseph_dal.preflight import PreflightResult
    from joseph_dal.streaming import ScopedRevision

    selected = batch._admit(
        SimpleNamespace(
            dal=SimpleNamespace(sources={"future-contract-authority": ["authority"]}, providers={})
        ),
        "future-contract-authority",
        {CoverageCell("future-contract-authority", date(2030, 1, 2), None)},
        {"authority": reg},
        work_dir=tmp_path / "admit",
        cache=None,
        manifests={},
        revisions=(root,),
        expected_record=authority.expected_record,
    )[1]
    assert selected.revisions[0].revision.record == old
    source_revision = admit_receipt_file(source_root, "receipt.json")
    evidence = PreflightResult((ScopedRevision(source_revision, frozenset(), object()),), [], {})
    batch._validate_window_authority(
        authority.revision,
        [evidence],
        lineage_path="lineage.json",
        expected_record=authority.expected_record,
    )
    with pytest.raises(batch.BatchError, match="historical"):
        batch._validate_window_authority(
            authority.revision, [evidence], lineage_path="lineage.json"
        )
    with pytest.raises(RevisionVerificationError, match="historical"):
        config.dal.expected_records = {}
        batch_authority.resolve_authority(
            config, {"authority": reg}, tmp_path, tmp_path, batch._GOVERNED
        )
    config.dal.expected_records = {"future-contract-authority": root / "receipt.json"}
    with pytest.raises(ValueError, match="independent|outside"):
        batch_authority.resolve_authority(
            config, {"authority": reg}, tmp_path, tmp_path, batch._GOVERNED
        )
    config.dal.expected_records = {"future-contract-authority": expected}
    expected.write_text(old.model_copy(update={"source": "wrong"}).to_json())
    with pytest.raises(RevisionVerificationError):
        batch_authority.resolve_authority(
            config, {"authority": reg}, tmp_path, tmp_path, batch._GOVERNED
        )


def test_selected_index_requires_lineage_without_governing_standalone_spot(tmp_path, monkeypatch):
    ordinary = SimpleNamespace(published_only=True)
    index = SimpleNamespace(
        published_only=True,
        legacy_capability_id="index-bars-5m",
        legacy_adapter={"id": "trusted-index"},
    )
    native = SimpleNamespace(published_only=False)
    registrations = {
        name: SimpleNamespace(provider=provider)
        for name, provider in {"spot": ordinary, "index": index, "native": native}.items()
    }
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={"spot-bar-minute": ["spot", "index"]}, revisions={}, expected_records={}
        )
    )
    calls = []
    monkeypatch.setattr(batch, "_validate_window_authority", lambda *a, **k: calls.append((a, k)))

    def admitted(capability):
        revision = SimpleNamespace(record=SimpleNamespace(capability_id=capability))
        return SimpleNamespace(revisions=(SimpleNamespace(revision=revision),))

    result = admitted("spot-bar-minute")
    historical = admitted("index-bars-5m")
    authority = SimpleNamespace(revision=object(), expected_record=None)
    batch._check_selected_spot_authority(config, registrations, "spot", result, None, tmp_path)
    assert calls == []
    with pytest.raises(batch.BatchError, match="requires future-contract-authority"):
        batch._check_selected_spot_authority(
            config, registrations, "index", historical, None, tmp_path
        )
    batch._check_selected_spot_authority(
        config, registrations, "index", historical, authority, tmp_path
    )
    assert len(calls) == 1
    config.dal.sources["future-bar"] = ["futures"]
    with pytest.raises(batch.BatchError, match="ambiguous published"):
        batch._check_selected_spot_authority(
            config, registrations, "spot", result, authority, tmp_path
        )
    batch._check_selected_spot_authority(
        config, registrations, "native", result, authority, tmp_path
    )
    assert len(calls) == 2
    del index.legacy_adapter
    with pytest.raises(batch.BatchError, match="ambiguous published"):
        batch._check_selected_spot_authority(
            config, registrations, "index", historical, authority, tmp_path
        )
    with pytest.raises(batch.BatchError, match="requires future-contract-authority"):
        batch._check_selected_spot_authority(
            config, registrations, "index", historical, None, tmp_path
        )
    with pytest.raises(batch.BatchError, match="identity mismatch"):
        batch._check_selected_spot_authority(
            config, registrations, "index", result, authority, tmp_path
        )
    index.legacy_capability_id = "index-bar-minute"
    with pytest.raises(batch.BatchError, match="identity mismatch"):
        batch._check_selected_spot_authority(
            config, registrations, "index", historical, authority, tmp_path
        )


@pytest.mark.parametrize("original", ["index-bars-5m", "index-bar-minute"])
def test_unmarked_index_receipt_requires_matching_lineage(tmp_path, original):
    from joseph_dal.preflight import PreflightResult
    from joseph_dal.streaming import ScopedRevision

    root = tmp_path / "index"
    source = _publish_authority(root, b"{}")
    source = source.model_copy(
        update={
            "capability_id": original,
            "content_digest": RevisionRecord.compute_content_digest(
                original, source.schema_version, source.source, source.files
            ),
        }
    )
    (root / "receipt.json").write_text(source.to_json())
    expected = tmp_path / "expected.json"
    expected.write_text(source.to_json())
    revision = admit_receipt_file(root, "receipt.json", source)
    result = PreflightResult((ScopedRevision(revision, frozenset()),), [], {})
    providers = {"data": SimpleNamespace(provider=SimpleNamespace(published_only=True))}
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={"spot-bar-minute": ["data"]},
            revisions={"spot-bar-minute": [root]},
            expected_records={"spot-bar-minute": expected},
        )
    )

    def check(authority):
        batch._check_selected_spot_authority(config, providers, "data", result, authority, tmp_path)

    with pytest.raises(batch.BatchError, match="requires future-contract-authority"):
        check(None)

    def authority_for(name, record):
        location = tmp_path / name
        _publish_authority(location, authority_lineage([record]))
        return batch_authority.Authority(
            location, admit_receipt_file(location, "receipt.json"), True
        )

    check(authority_for("matched", source))
    with pytest.raises(batch.BatchError, match="not listed"):
        check(authority_for("other", source.model_copy(update={"revision_id": "unrelated"})))


def test_uncached_spot_minute_uses_memory_record(tmp_path):
    from datetime import UTC, datetime

    from joseph_dal.row_provider import RowProviderSpec
    from joseph_dal.row_registration import register_row_provider
    from joseph_dal.schemas import default_registry

    capability = "spot-bar-minute"
    cell = CoverageCell(capability, date(2024, 1, 2), "EX.X", 5)
    stamp = datetime(2024, 1, 2, 10, tzinfo=UTC)
    spec = RowProviderSpec(
        "spot",
        capability,
        ("close",),
        ("close",),
        lambda row: cell,
        lambda cells: [{"close": 1.0, "known_at": stamp}],
        cache_default=False,
        supported_intervals=(5,),
    )
    config = SimpleNamespace(dal=SimpleNamespace(sources={capability: ["spot"]}, providers={}))
    _, result = batch._admit_cached(
        config,
        capability,
        {cell},
        {"spot": register_row_provider(spec, registry=default_registry())},
        batch._AdmissionCache(),
        work_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    assert result.manifest["mode"] == "memory"
    [(arrival, row)] = batch._merged_events(capability, result)
    assert arrival == stamp and row["close"] == 1.0
