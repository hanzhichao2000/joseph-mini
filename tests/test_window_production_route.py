import hashlib
import json
from datetime import UTC, date, datetime
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import (
    FUTURE_BAR,
    FUTURE_CONTRACT_AUTHORITY,
    SPOT_BAR_MINUTE,
    AdmissionContext,
    AdmissionError,
    AdmissionRequest,
    AuthorityContext,
    CapabilityDeclaration,
    CoverageCell,
    admit_capabilities,
    capability_descriptor,
    discover_batch_providers,
    resolve_authority,
)
from joseph_dal.coverage import Coverage
from joseph_dal.exceptions import RevisionVerificationError
from joseph_dal.republication import authority_lineage
from joseph_dal.schemas import default_registry
from joseph_dal.verify import admit_receipt_file
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, run

from joseph_mini import batch
from joseph_mini.batch_admission import AdmissionState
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
        capability_id=FUTURE_CONTRACT_AUTHORITY,
        schema_version="1",
        source="authority",
        revision_id="synthetic-authority",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(
            FUTURE_CONTRACT_AUTHORITY, "1", "authority", files
        ),
    )
    (root / "receipt.json").write_text(record.to_json())
    return record


def _install_file_v2_providers(monkeypatch, symbols=("CFFEX.IF2502", "CFFEX.IF2503")):
    from dataclasses import replace

    import batch_fixture

    for base in (batch_fixture._BAR_SPEC, batch_fixture._CATALOG_SPEC, batch_fixture._TERMS_SPEC):
        local = replace(base, transports=("file",))
        monkeypatch.setitem(batch_fixture.DAL_PROVIDERS, local.provider_id, local)

    original_window = batch._prepare_window_admissions

    def window_admissions(state, instances, universe_plugins, *, work_dir):
        patched = []
        for instance in instances:
            demands = {cap: set(cells) for cap, cells in instance.demands.items()}
            if instance.uses_selector and "future-bar" in demands:
                days = {cell.day for cell in demands["future-bar"] if cell.day is not None}
                demands["future-bar"].update(
                    CoverageCell("future-bar", day, symbol)
                    for day in days
                    for symbol in symbols
                )
            patched.append(replace(instance, demands=demands))
        return original_window(state, patched, universe_plugins, work_dir=work_dir)

    monkeypatch.setattr(batch, "_prepare_window_admissions", window_admissions)


def _governed_records(records):
    governed = []
    for record in records:
        try:
            descriptor = capability_descriptor(record.capability_id)
        except ValueError:
            continue
        if descriptor.policy.authority_governed:
            governed.append(record)
    return governed


@pytest.mark.parametrize(
    "required,mode", [(False, "env"), (True, "env"), (False, "pin")]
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
    _install_file_v2_providers(monkeypatch)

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
                capability_id=FUTURE_CONTRACT_AUTHORITY,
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
                    CoverageCell(FUTURE_CONTRACT_AUTHORITY, date.fromisoformat(day), None)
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
        records.append(revision.record)
    records = _governed_records(records)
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
            with pytest.raises(batch.BatchError, match=FUTURE_CONTRACT_AUTHORITY):
                run(tmp_path, path, "undeclared")
            config["dal"]["sources"][FUTURE_CONTRACT_AUTHORITY] = ["authority"]
            path.write_text(yaml.safe_dump(config))
            with pytest.raises(batch.BatchError, match=marker):
                run(tmp_path, path, "missing")
            guard.setenv(marker, str(tmp_path))
            with pytest.raises(batch.BatchError, match="cache"):
                run(tmp_path, path, "escape")
    config["dal"]["sources"][FUTURE_CONTRACT_AUTHORITY] = ["authority"]
    if mode == "env":
        monkeypatch.setenv(marker, str(root.relative_to(cache)))
    else:
        monkeypatch.setenv(marker, str(tmp_path / "unusable"))
        config["dal"]["revisions"] = {FUTURE_CONTRACT_AUTHORITY: [str(root)]}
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
        "capability": FUTURE_CONTRACT_AUTHORITY,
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

    cells = {
        CoverageCell("future-bar-minute", date(2025, 1, 2), "IF", 5),
        CoverageCell("future-bar-minute", date(2025, 1, 3), "IF", 5),
    }
    providers = discover_batch_providers([batch_fixture], schemas=default_registry())
    check_root = tmp_path / "check-authority"
    check_record = _publish_authority(check_root, authority_lineage(records))
    state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={"future-bar-minute": ["fixture"]},
                revisions={},
                replay_manifests={},
                expected_records={},
                providers={},
                corporate_actions=None,
            )
        ),
        providers=providers,
        base_dir=tmp_path,
        cache_dir=cache,
        manifests={},
        authority=AuthorityContext(
            admit_receipt_file(check_root, "receipt.json", check_record), pinned=True
        ),
    )
    result_state = admit_capabilities(
        AdmissionRequest(
            demands={"future-bar-minute": cells},
            sources={"future-bar-minute": ["fixture"]},
            providers=providers,
            work_dir=tmp_path / "required",
            base_dir=tmp_path,
            cache_dir=cache,
            allow_partial=True,
            context=AdmissionContext(corporate_actions=False, authority_binding="futures"),
            authority=state.authority,
        )
    )
    window = result_state.window("future-bar-minute")
    assert CoverageCell("future-bar-minute", date(2025, 1, 3), "IF", 5) in window.gaps
    with pytest.raises(AdmissionError, match="insufficient coverage"):
        window.scoped({CoverageCell("future-bar-minute", date(2025, 1, 3), "IF", 5)})


@pytest.mark.parametrize("kind", ["managed", "external", "symlink", "replacement"])
def test_only_corrupt_owned_authority_in_cache_retires(tmp_path, monkeypatch, kind):
    import joseph_dal.admission as dal_admission
    from joseph_dal._cache_store import mark_managed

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

        monkeypatch.setattr(dal_admission, "admit_receipt_file", replace_on_error)

    class Authority:
        provider_id = "authority"
        transports = ("file",)
        capabilities = (
            CapabilityDeclaration(
                capability_id=FUTURE_CONTRACT_AUTHORITY,
                schema_version="1",
                source="authority",
                history_mode="by_date",
            ),
        )

        @staticmethod
        def compatible(revision):
            return revision.record.source == "authority"

        @staticmethod
        def closed_week_before(revision):
            return date(2026, 1, 5)

        @staticmethod
        def coverage(revision):
            return Coverage(
                "authority",
                "1",
                frozenset({CoverageCell(FUTURE_CONTRACT_AUTHORITY, date(2030, 1, 2), None)}),
                True,
            )

        @staticmethod
        def iter_events(revision, capability):
            return iter(())

    module = ModuleType("authority_fixture")
    module.DAL_PROVIDERS = {"authority": Authority}
    providers = discover_batch_providers([module], schemas=default_registry())
    with pytest.raises(RevisionVerificationError):
        resolve_authority(
            sources={FUTURE_CONTRACT_AUTHORITY: ["authority"]},
            providers=providers,
            revisions={FUTURE_CONTRACT_AUTHORITY: [root]},
            base_dir=tmp_path,
            cache_dir=cache,
        )
    if kind == "managed":
        assert not root.exists()
    else:
        assert (root / "lineage.json").read_bytes() == b"after!"
        if kind == "symlink":
            assert root.is_symlink()


def test_regular_file_provider_ignores_authority_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("JOSEPH_DAL_AUTHORITY", "missing")

    class Sample:
        provider_id = "sample"
        transports = ("file",)
        capabilities = (
            CapabilityDeclaration(
                capability_id=FUTURE_BAR,
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        )

        @staticmethod
        def compatible(revision):
            return True

        @staticmethod
        def closed_week_before():
            return date(2026, 1, 5)

        @staticmethod
        def coverage(revision):
            return Coverage("fixture", "1", frozenset(), True)

        @staticmethod
        def iter_events(revision, capability):
            return iter(())

    module = ModuleType("sample_fixture")
    module.DAL_PROVIDERS = {"sample": Sample}
    providers = discover_batch_providers([module], schemas=default_registry())
    assert (
        resolve_authority(
            sources={FUTURE_BAR: ["sample"]},
            providers=providers,
            revisions={},
            base_dir=tmp_path,
            cache_dir=tmp_path,
        )
        is None
    )


def test_historical_authority_requires_independent_exact_record(tmp_path):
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
    sources = {FUTURE_CONTRACT_AUTHORITY: ["authority"]}
    providers = {"authority": reg}
    revisions = {FUTURE_CONTRACT_AUTHORITY: [root]}
    authority = resolve_authority(
        sources=sources,
        providers=providers,
        revisions=revisions,
        expected_records={FUTURE_CONTRACT_AUTHORITY: expected},
        base_dir=tmp_path,
        cache_dir=tmp_path,
    )
    assert authority is not None
    assert authority.revision.record == old and authority.expected_record == old
    state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={FUTURE_CONTRACT_AUTHORITY: ["authority"]},
                revisions=revisions,
                replay_manifests={},
                expected_records={FUTURE_CONTRACT_AUTHORITY: expected},
                providers={},
                corporate_actions=None,
            )
        ),
        providers=providers,
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
        authority=authority,
    )
    provider, admitted = state.admit_single(
        FUTURE_CONTRACT_AUTHORITY,
        {CoverageCell(FUTURE_CONTRACT_AUTHORITY, date(2030, 1, 2), None)},
        tmp_path / "admit",
    )
    assert provider == "authority"
    assert admitted.revisions[0].revision.record == old
    with pytest.raises(RevisionVerificationError, match="historical"):
        resolve_authority(
            sources=sources,
            providers=providers,
            revisions=revisions,
            base_dir=tmp_path,
            cache_dir=tmp_path,
        )
    with pytest.raises((AdmissionError, ValueError), match="independent|outside"):
        resolve_authority(
            sources=sources,
            providers=providers,
            revisions=revisions,
            expected_records={FUTURE_CONTRACT_AUTHORITY: root / "receipt.json"},
            base_dir=tmp_path,
            cache_dir=tmp_path,
        )
    expected.write_text(old.model_copy(update={"source": "wrong"}).to_json())
    with pytest.raises(RevisionVerificationError):
        resolve_authority(
            sources=sources,
            providers=providers,
            revisions=revisions,
            expected_records={FUTURE_CONTRACT_AUTHORITY: expected},
            base_dir=tmp_path,
            cache_dir=tmp_path,
        )


def _event_revision(root, capability, event):
    root.mkdir(parents=True, exist_ok=True)
    cell, stamp, row = event
    payload = json.dumps(
        [
            {
                "cell": {
                    "capability_id": cell.capability_id,
                    "day": cell.day.isoformat() if cell.day else None,
                    "symbol": cell.symbol,
                    **({"interval": cell.interval} if cell.interval is not None else {}),
                },
                "timestamp": stamp.isoformat(),
                "row": row,
            }
        ]
    ).encode()
    (root / "data").write_bytes(payload)
    files = (
        RevisionFile(path="data", size=len(payload), digest=hashlib.sha256(payload).hexdigest()),
    )
    record = RevisionRecord(
        capability_id=capability,
        schema_version="1",
        source="fixture",
        revision_id="revision",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(capability, "1", "fixture", files),
    )
    (root / "receipt.json").write_text(record.to_json())
    return record


def _file_provider(provider_id, capability, event, *, legacy_id=None, marker=None, **extra):
    _provider_id = provider_id
    _capability = capability
    cell = event[0]

    class Provider:
        provider_id = _provider_id
        transports = ("file",)
        supported_intervals = (5,)
        capabilities = (
            CapabilityDeclaration(
                capability_id=_capability,
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        )

        @staticmethod
        def compatible(revision):
            return revision.record.source == "fixture"

        @staticmethod
        def closed_week_before():
            return date(2026, 1, 5)

        @staticmethod
        def coverage(revision):
            return Coverage("fixture", "1", frozenset({cell}), True)

        @staticmethod
        def iter_events(revision, requested):
            with revision.open_verified("data") as data:
                rows = json.load(data)
            for entry in rows:
                yield cell, datetime.fromisoformat(entry["timestamp"]), entry["row"]

    Provider.legacy_capability_id = legacy_id
    Provider.legacy_adapter = marker
    for key, value in extra.items():
        setattr(Provider, key, value)
    module = ModuleType(f"provider_{provider_id}")
    module.DAL_PROVIDERS = {provider_id: Provider}
    return discover_batch_providers([module], schemas=default_registry())[provider_id]


def test_standalone_spot_minute_needs_no_authority_but_legacy_index_does(tmp_path):
    cell = CoverageCell(SPOT_BAR_MINUTE, date(2025, 1, 2), "X", 5)
    event = (cell, datetime(2025, 1, 2, 7, tzinfo=UTC), {"close": 2.0})
    provider = _file_provider("spot", SPOT_BAR_MINUTE, event)
    cache = tmp_path / "standalone-cache"
    root = cache / ("provider-" + hashlib.sha256(b"spot").hexdigest()) / "revision"
    _event_revision(root, SPOT_BAR_MINUTE, event)
    state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={SPOT_BAR_MINUTE: ["spot"]},
                revisions={},
                replay_manifests={},
                expected_records={},
                providers={},
                corporate_actions=None,
            )
        ),
        providers={"spot": provider},
        base_dir=tmp_path,
        cache_dir=cache,
        manifests={},
    )
    provider_id, result = state.admit_single(
        SPOT_BAR_MINUTE,
        {cell},
        tmp_path / "work",
        cache_dir=cache,
    )
    assert (
        provider_id == "spot"
        and result.revisions[0].revision.record.capability_id == SPOT_BAR_MINUTE
    )

    index_event = (
        CoverageCell(SPOT_BAR_MINUTE, date(2025, 1, 2), "X", 5),
        event[1],
        {"close": 2.0},
    )
    legacy_cell = CoverageCell("index-bars-5m", date(2025, 1, 2), "X")
    legacy_event = (legacy_cell, event[1], {"close": 2.0})
    index_provider = _file_provider(
        "index",
        SPOT_BAR_MINUTE,
        event,
        legacy_id="index-bars-5m",
        marker={"id": "trusted-index"},
        requires_expected_record=True,
    )
    index_root = tmp_path / "index"
    index_record = _event_revision(index_root, "index-bars-5m", legacy_event)
    expected = tmp_path / "index.expected.json"
    expected.write_text(index_record.to_json())
    index_state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={SPOT_BAR_MINUTE: ["index"]},
                revisions={SPOT_BAR_MINUTE: [str(index_root)]},
                replay_manifests={},
                expected_records={SPOT_BAR_MINUTE: str(expected)},
                providers={},
                corporate_actions=None,
            )
        ),
        providers={"index": index_provider},
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    with pytest.raises(batch.BatchError, match=FUTURE_CONTRACT_AUTHORITY):
        index_state.admit_single(SPOT_BAR_MINUTE, {index_event[0]}, tmp_path / "index-work")

    authority_root = tmp_path / "authority"
    authority_record = _publish_authority(authority_root, authority_lineage([index_record]))
    authority = AuthorityContext(
        admit_receipt_file(authority_root, "receipt.json", authority_record), pinned=True
    )
    index_state.authority = authority
    provider_id, result = index_state.admit_single(
        SPOT_BAR_MINUTE, {index_event[0]}, tmp_path / "index-ok"
    )
    assert provider_id == "index"
    assert result.revisions[0].revision.record.capability_id == "index-bars-5m"


def test_uncached_spot_minute_uses_memory_record(tmp_path):
    from joseph_dal.row_provider import RowProviderSpec
    from joseph_dal.row_registration import register_row_provider

    capability = SPOT_BAR_MINUTE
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
    registration = register_row_provider(spec, registry=default_registry())
    state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={capability: ["spot"]},
                revisions={},
                replay_manifests={},
                expected_records={},
                providers={},
                corporate_actions=None,
            )
        ),
        providers={"spot": registration},
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )
    _, result = state.admit_single(capability, {cell}, tmp_path)
    assert result.manifest["mode"] == "memory"
    [(arrival, row)] = batch._merged_events(capability, result)
    assert arrival == stamp and row["close"] == 1.0


def _window_authority_environment(tmp_path, monkeypatch, data):
    """Seed a published file window cache with a pinned/automatic authority receipt."""
    _install_file_v2_providers(monkeypatch)
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    path = _selector_config(build, data)
    config = yaml.safe_load(path.read_text())
    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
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
                capability_id=FUTURE_CONTRACT_AUTHORITY,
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
                frozenset(CoverageCell(FUTURE_CONTRACT_AUTHORITY, date(2026, 1, 2), None)),
                True,
            )

        @staticmethod
        def iter_events(revision, capability):
            return iter(())

    module = ModuleType("fixture_authority_window")
    module.DAL_PROVIDERS = {"authority": Authority}
    monkeypatch.setitem(__import__("sys").modules, module.__name__, module)
    records = []
    for receipt in cache.rglob("receipt.json"):
        revision = admit_receipt_file(receipt.parent, receipt.name)
        records.append(revision.record)
    records = _governed_records(records)
    root = cache / ("provider-" + hashlib.sha256(b"authority").hexdigest()) / "authority"
    record = _publish_authority(root, authority_lineage(records))
    config["plugins"].append(module.__name__)
    config["dal"]["cache_dir"] = str(cache)
    config["dal"]["sources"][FUTURE_CONTRACT_AUTHORITY] = ["authority"]
    monkeypatch.delenv("JOSEPH_DAL_AUTHORITY", raising=False)
    monkeypatch.setenv("JOSEPH_DAL_AUTHORITY", str(root.relative_to(cache)))
    path.write_text(yaml.safe_dump(config))
    return path, config, cache, root, record


def test_window_keeps_live_non_governed_source_on_cached_path_and_preserves_provenance(
    tmp_path, monkeypatch
):
    data = _selector_data_with_null_on(None)
    path, config, cache, _root, _record = _window_authority_environment(tmp_path, monkeypatch, data)
    import batch_fixture
    import joseph_dal
    from joseph_dal import Window
    from joseph_dal import publish_revision as publish

    class LiveExample(batch_fixture.FixtureProvider):
        provider_id = "live_example"
        transports = ("live",)
        published_only = False
        capabilities = (
            CapabilityDeclaration(
                capability_id="example-bars",
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        )

    module = ModuleType("live_example_window")
    module.DAL_PROVIDERS = {"live_example": LiveExample}
    monkeypatch.setitem(__import__("sys").modules, module.__name__, module)
    destination = (
        cache / ("provider-" + hashlib.sha256(b"live_example").hexdigest()) / "example-bars"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    days = sorted({row["day"] for row in data["example-bars"]})
    publish(
        batch_fixture._Rows(data["example-bars"]),
        "example-bars",
        Window(
            start=date.fromisoformat(days[0]),
            end=date.fromisoformat(days[-1]),
        ),
        destination,
        receipt_name="receipt.json",
    )
    config["plugins"].append(module.__name__)
    config["dal"]["sources"]["example-bars"] = ["live_example"]
    path.write_text(yaml.safe_dump(config))

    requests = []
    original_admit = joseph_dal.admit_capabilities

    def capture(request):
        requests.append((request.allow_partial, set(request.demands)))
        return original_admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    result = run(tmp_path, path, "live-window")
    assert any(
        allow_partial and "example-bars" not in demands for allow_partial, demands in requests
    )
    assert any(
        not allow_partial and "example-bars" in demands for allow_partial, demands in requests
    )
    provenance = [
        entry
        for instance in resolve_manifest_receipts(result.manifest)["instances"]
        for entry in instance["provenance"]
    ]
    by_capability = {entry["capability"]: entry for entry in provenance}
    example = by_capability["example-bars"]
    assert example["provider"] == "live_example"
    assert all("receipt" not in revision for revision in example["revisions"])
    governed = by_capability["future-bar-minute"]
    assert all("receipt" in revision for revision in governed["revisions"])


def test_window_fails_closed_when_projected_target_source_is_missing(tmp_path):
    from joseph_mini.batch_admission import prepare_window_admissions

    state = AdmissionState(
        config=SimpleNamespace(dal=SimpleNamespace(sources={}, corporate_actions=None)),
        providers={},
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
        authority=object(),
    )
    strategy = SimpleNamespace(
        sessions=(date(2025, 1, 2), date(2025, 1, 3)),
        warmup_dates=(date(2024, 12, 31),),
        products=("CFFEX.IF",),
        primary_instrument="CFFEX.IF%1",
        additional_instruments=(),
    )
    instance = SimpleNamespace(
        strategy=strategy,
        uses_selector=False,
        demands={
            FUTURE_BAR: {
                CoverageCell(FUTURE_BAR, date(2024, 12, 31), "CFFEX.IF2502"),
            }
        },
    )
    with pytest.raises(
        batch.BatchError,
        match="window admission requires file-only providers for future-bar",
    ):
        prepare_window_admissions(
            state, [instance], {}, work_dir=tmp_path / "missing-projection"
        )
    assert not (tmp_path / "missing-projection").exists()


def test_window_fails_closed_when_projected_target_provider_is_not_file(tmp_path, monkeypatch):
    data = _selector_data_with_null_on(None)
    path, config, _cache, _root, _record = _window_authority_environment(
        tmp_path, monkeypatch, data
    )

    class LiveDailyBar:
        provider_id = "live_daily_bar"
        transports = ("live",)
        capabilities = (
            CapabilityDeclaration(
                capability_id=FUTURE_BAR,
                schema_version="2",
                source="live_daily_bar",
                history_mode="by_date",
            ),
        )

        @staticmethod
        def compatible(revision):
            return revision.record.source == "live_daily_bar"

        @staticmethod
        def closed_week_before():
            return date(2026, 1, 5)

        @staticmethod
        def coverage(revision):
            return Coverage("live_daily_bar", "2", frozenset(), True)

        @staticmethod
        def iter_events(revision, capability):
            return iter(())

    module = ModuleType("live_daily_bar_window")
    module.DAL_PROVIDERS = {"live_daily_bar": LiveDailyBar}
    monkeypatch.setitem(__import__("sys").modules, module.__name__, module)
    config["plugins"].append(module.__name__)
    config["dal"]["sources"][FUTURE_BAR] = ["live_daily_bar"]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(
        batch.BatchError,
        match="window admission requires file-only providers for future-bar",
    ):
        run(tmp_path, path, "non-file-projection")
    assert not (tmp_path / "non-file-projection").exists()
