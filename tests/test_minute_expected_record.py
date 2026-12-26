"""Issue #594: fixed-revision minute admission resolves independent expected records."""

import json
import os
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import joseph_dal
import pytest
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import (
    FUTURE_BAR_MINUTE,
    FUTURE_CONTRACT_AUTHORITY,
    SPOT_BAR_MINUTE,
    AdmissionError,
    CapabilityDeclaration,
    CoverageCell,
    discover_batch_providers,
    resolve_expected_record,
)
from joseph_dal.coverage import Coverage
from joseph_dal.schemas import default_registry

from joseph_mini import batch
from joseph_mini.batch_admission import AdmissionState

DAY = date(2025, 1, 2)
STAMP = datetime(2025, 1, 2, 7, tzinfo=UTC)
CELL = CoverageCell(SPOT_BAR_MINUTE, DAY, "X", 5)
EVENT_ROW = {"day": DAY.isoformat(), "symbol": "X", "close": 3.0, "timestamp": STAMP.isoformat()}


def _event_revision(root, record_capability=SPOT_BAR_MINUTE, *, source="fixture"):
    root.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        [
            {
                "cell": {
                    "capability_id": CELL.capability_id,
                    "day": CELL.day.isoformat(),
                    "symbol": CELL.symbol,
                    "interval": CELL.interval,
                },
                "timestamp": STAMP.isoformat(),
                "row": EVENT_ROW,
            }
        ]
    ).encode()
    (root / "data").write_bytes(payload)
    files = (RevisionFile(path="data", size=len(payload), digest=sha256(payload).hexdigest()),)
    record = RevisionRecord(
        capability_id=record_capability,
        schema_version="1",
        source=source,
        revision_id="minute-revision",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(record_capability, "1", source, files),
    )
    (root / "receipt.json").write_text(record.to_json())
    return record


def _provider(
    provider_id,
    root,
    *,
    capability=SPOT_BAR_MINUTE,
    requires_expected_record=False,
    legacy_id=None,
    legacy_marker=None,
    published_only=False,
):
    reads = []
    _provider_id = provider_id
    _requires_expected_record = requires_expected_record
    _legacy_id = legacy_id
    _legacy_marker = legacy_marker
    _capability = capability
    _published_only = published_only

    class Provider:
        provider_id = _provider_id
        transports = ("file",)
        supported_intervals = (5,)
        requires_expected_record = _requires_expected_record
        legacy_capability_id = _legacy_id
        legacy_adapter = _legacy_marker
        published_only = _published_only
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
            return Coverage("fixture", "1", frozenset({CELL}), True)

        @staticmethod
        def iter_events(revision, requested):
            reads.append(requested)
            with revision.open_verified("data") as data:
                rows = json.load(data)
            for entry in rows:
                yield CELL, datetime.fromisoformat(entry["timestamp"]), entry["row"]

    module = ModuleType(f"minute_provider_{provider_id}")
    module.DAL_PROVIDERS = {provider_id: Provider}
    registration = discover_batch_providers([module], schemas=default_registry())[provider_id]
    return registration, reads


def _state(tmp_path, root, expected, *, revisions=None, provider=None, capability=SPOT_BAR_MINUTE):
    registration = provider
    if registration is None:
        registration, _ = _provider("minute", root)
    provider_id = registration.provider_id
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={capability: [provider_id]},
            revisions=revisions if revisions is not None else {capability: [str(root)]},
            replay_manifests={},
            expected_records={capability: str(expected)} if expected is not None else {},
            providers={},
            corporate_actions=None,
        )
    )
    return AdmissionState(
        config=config,
        providers={provider_id: registration},
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
    )


def _valid_setup(tmp_path, **provider_kwargs):
    root = tmp_path / "revision"
    record = _event_revision(root)
    expected = tmp_path / "expected.json"
    expected.write_text(record.to_json())
    registration, reads = _provider("minute", root, **provider_kwargs)
    return root, record, expected, registration, reads


def test_cached_minute_window_resolves_and_validates_independent_record(tmp_path, monkeypatch):
    root, record, expected, registration, reads = _valid_setup(
        tmp_path, requires_expected_record=True
    )
    state = _state(tmp_path, root, expected, provider=registration)
    requests = []
    original = joseph_dal.admit_capabilities

    def capture(request):
        requests.append(request)
        return original(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    assert state.pinned == {} and not state.window_mode
    provider_id, admitted = state.admit_cached(
        SPOT_BAR_MINUTE, {CELL}, work_dir=tmp_path / "work", cache_dir=None
    )
    assert provider_id == "minute"
    assert admitted.revisions[0].revision.record == record
    assert len(requests) == 1
    assert requests[0].expected_records == {SPOT_BAR_MINUTE: str(expected)}
    assert requests[0].allow_partial is False
    rows = [row for _, row in batch._merged_events(SPOT_BAR_MINUTE, admitted)]
    assert rows == [EVENT_ROW]
    assert reads == [SPOT_BAR_MINUTE]
    # Repeated scoped reads come from the same admitted window without another request.
    state.admit_cached(SPOT_BAR_MINUTE, {CELL}, work_dir=tmp_path / "work", cache_dir=None)
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("missing", "missing or unreadable expected record"),
        ("inside", "outside its revision"),
        ("symlink", "outside its revision|independent of the receipt"),
        ("hardlink", "independent of the receipt"),
        ("malformed", "malformed expected record"),
        ("wrong_source", "source mismatch"),
        ("wrong_capability", "capability mismatch"),
        ("wrong_digest", "content_digest|revision pin mismatch|expected record"),
    ],
)
def test_expected_record_failure_matrix_fails_before_decode(tmp_path, kind, message):
    root, record, expected, registration, reads = _valid_setup(
        tmp_path, requires_expected_record=True
    )
    if kind == "missing":
        expected.unlink()
    elif kind == "inside":
        expected = root / "expected.json"
        expected.write_text(record.to_json())
    elif kind == "symlink":
        expected.unlink()
        expected.symlink_to(root / "receipt.json")
    elif kind == "hardlink":
        expected.unlink()
        os.link(root / "receipt.json", expected)
    elif kind == "malformed":
        expected.write_text("{not json")
    elif kind == "wrong_source":
        expected.write_text(record.model_copy(update={"source": "other"}).to_json())
    elif kind == "wrong_capability":
        expected.write_text(
            record.model_copy(update={"capability_id": FUTURE_BAR_MINUTE}).to_json()
        )
    elif kind == "wrong_digest":
        expected.write_text(record.model_copy(update={"content_digest": "0" * 64}).to_json())
    state = _state(tmp_path, root, expected, provider=registration)
    with pytest.raises(batch.BatchError, match=SPOT_BAR_MINUTE) as caught:
        state.admit_cached(SPOT_BAR_MINUTE, {CELL}, work_dir=tmp_path / "work", cache_dir=None)
    assert __import__("re").search(message, str(caught.value)), str(caught.value)
    assert reads == []


def test_missing_required_provider_record_fails_closed(tmp_path):
    root, _record, _expected, registration, reads = _valid_setup(
        tmp_path, requires_expected_record=True
    )
    state = _state(tmp_path, root, None, provider=registration)
    with pytest.raises(batch.BatchError, match=SPOT_BAR_MINUTE) as caught:
        state.admit_cached(SPOT_BAR_MINUTE, {CELL}, work_dir=tmp_path / "work", cache_dir=None)
    assert "expected record" in str(caught.value)
    assert reads == []


@pytest.mark.parametrize("interval", [3, 1, 15])
def test_wrong_minute_interval_fails_before_decode(tmp_path, interval):
    root, _record, expected, registration, reads = _valid_setup(tmp_path)
    state = _state(tmp_path, root, expected, provider=registration)
    wrong = CoverageCell(SPOT_BAR_MINUTE, DAY, "X", interval)
    with pytest.raises(batch.BatchError, match=SPOT_BAR_MINUTE) as caught:
        state.admit_cached(SPOT_BAR_MINUTE, {wrong}, work_dir=tmp_path / "work", cache_dir=None)
    assert "interval" in str(caught.value) and str(interval) in str(caught.value)
    assert reads == []


def _legacy_minute_state(tmp_path):
    root = tmp_path / "legacy"
    legacy_cell = CoverageCell("index-bars-5m", DAY, "X")
    payload = json.dumps(
        [
            {
                "cell": {
                    "capability_id": legacy_cell.capability_id,
                    "day": DAY.isoformat(),
                    "symbol": "X",
                },
                "timestamp": STAMP.isoformat(),
                "row": EVENT_ROW,
            }
        ]
    ).encode()
    root.mkdir(parents=True)
    (root / "data").write_bytes(payload)
    files = (RevisionFile(path="data", size=len(payload), digest=sha256(payload).hexdigest()),)
    record = RevisionRecord(
        capability_id="index-bars-5m",
        schema_version="1",
        source="fixture",
        revision_id="legacy",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(
            "index-bars-5m", "1", "fixture", files
        ),
    )
    (root / "receipt.json").write_text(record.to_json())
    expected = tmp_path / "legacy.expected.json"
    expected.write_text(record.to_json())
    registration, reads = _provider(
        "legacy", root, legacy_id="index-bars-5m", legacy_marker={"id": "trusted"}
    )
    return _state(tmp_path, root, expected, provider=registration), reads


@pytest.mark.parametrize(
    ("cell", "detail"),
    [
        (
            CoverageCell("index-bars-5m", DAY, "X", None),
            "got missing interval",
        ),
        (
            CoverageCell("index-bars-5m", DAY, "X", 3),
            "got 3",
        ),
        (
            CoverageCell(SPOT_BAR_MINUTE, DAY, "X", 3),
            "got [3]",
        ),
    ],
)
def test_legacy_five_minute_alias_rejects_missing_or_wrong_interval(tmp_path, cell, detail):
    state, reads = _legacy_minute_state(tmp_path)
    with pytest.raises(batch.BatchError, match="interval") as caught:
        state.admit_cached(
            SPOT_BAR_MINUTE,
            {cell},
            work_dir=tmp_path / "work",
            cache_dir=None,
        )
    assert "legacy capability 'index-bars-5m' requires implied minute interval 5" in str(
        caught.value
    )
    assert detail in str(caught.value)
    assert reads == []


def test_expected_record_context_fails_closed_without_base_dir_or_single_pin(tmp_path):
    root, _record, expected, registration, reads = _valid_setup(tmp_path)
    with pytest.raises(AdmissionError, match=SPOT_BAR_MINUTE) as caught:
        resolve_expected_record(
            SPOT_BAR_MINUTE,
            "expected.json",
            [root],
            ["minute"],
            {"minute": registration},
            base_dir=None,
        )
    assert "base directory" in str(caught.value)
    state = _state(tmp_path, root, expected, revisions={}, provider=registration)
    with pytest.raises(batch.BatchError, match=SPOT_BAR_MINUTE) as caught:
        state.admit_cached(SPOT_BAR_MINUTE, {CELL}, work_dir=tmp_path / "work", cache_dir=None)
    assert "exactly one pinned revision" in str(caught.value)
    state = _state(
        tmp_path,
        root,
        expected,
        revisions={SPOT_BAR_MINUTE: [str(root), str(root)]},
        provider=registration,
    )
    with pytest.raises(batch.BatchError, match=SPOT_BAR_MINUTE) as caught:
        state.admit_cached(SPOT_BAR_MINUTE, {CELL}, work_dir=tmp_path / "work", cache_dir=None)
    assert "exactly one pinned revision" in str(caught.value)
    missing_root = tmp_path / "missing-revision"
    state = _state(
        tmp_path,
        missing_root,
        expected,
        revisions={SPOT_BAR_MINUTE: [str(missing_root)]},
        provider=registration,
    )
    with pytest.raises(batch.BatchError, match=SPOT_BAR_MINUTE) as caught:
        state.admit_cached(SPOT_BAR_MINUTE, {CELL}, work_dir=tmp_path / "work", cache_dir=None)
    assert "cannot resolve pinned revision" in str(caught.value)
    assert reads == []


def test_expected_record_relative_path_fails_closed_through_admission_state(tmp_path):
    root, _record, expected, registration, reads = _valid_setup(tmp_path)
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={SPOT_BAR_MINUTE: ["minute"]},
            revisions={SPOT_BAR_MINUTE: [str(root)]},
            replay_manifests={},
            expected_records={SPOT_BAR_MINUTE: expected.name},
            providers={},
            corporate_actions=None,
        )
    )
    state = AdmissionState(
        config=config,
        providers={"minute": registration},
        base_dir=None,
        cache_dir=None,
        manifests={},
    )
    with pytest.raises(batch.BatchError, match=SPOT_BAR_MINUTE) as caught:
        state.admit_cached(SPOT_BAR_MINUTE, {CELL}, work_dir=tmp_path / "work", cache_dir=None)
    assert "base directory is unavailable" in str(caught.value)
    assert reads == []


@pytest.mark.parametrize(
    ("kind", "detail"),
    [
        ("malformed", "malformed expected record"),
        ("missing", "missing or unreadable expected record"),
        ("inside", "outside its revision"),
        ("symlink", "outside its revision|independent of the receipt"),
        ("hardlink", "independent of the receipt"),
        ("wrong_source", "source mismatch"),
        ("wrong_digest", "content_digest|revision pin mismatch|expected record"),
        ("wrong_capability", "capability mismatch"),
        ("interval", "interval"),
    ],
)
def test_minute_expected_record_failure_stops_batch_before_decisions(
    tmp_path, monkeypatch, kind, detail
):
    import re

    import weight_stub
    import yaml
    from test_batch_weights import default_sources, env_builder, rows, shanghai
    from weight_stub import WeightStub

    from joseph_mini.batch_config import load_config
    from joseph_mini.batch_results import read_results

    called = []
    demand_interval = [5]

    class MinuteOpen(WeightStub):
        clock = SPOT_BAR_MINUTE
        decision_timing = "next_open"

        def demands(self, start, end):
            return [
                CoverageCell(SPOT_BAR_MINUTE, day, "X", demand_interval[0]) for day in self.sessions
            ]

        def decide(self, as_of, view):
            called.append(as_of)
            return []

    monkeypatch.setitem(weight_stub.STRATEGIES, "MinuteOpen", MinuteOpen)
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples" / "batch-fixture")
    )
    data = rows()
    data["spot-bar-minute"] = [
        {
            "day": day,
            "subject": "X",
            "symbol": "X",
            "timestamp": shanghai(day, "09:35"),
            "close": 3000.0,
        }
        for day in ("2025-01-02", "2025-01-03")
    ]
    for row in data["future-contract-catalog"]:
        row["field_known_at"].setdefault("symbol", row["known_at"])
    build = env_builder(tmp_path, monkeypatch)

    def config_for(name, revisions=None):
        sources = {**default_sources(), SPOT_BAR_MINUTE: ["fixture"]}
        path = build(data, sources=sources, universe=None)
        config = yaml.safe_load(path.read_text())
        config["strategies"] = [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "MinuteOpen",
                "params": {"weight": 0.6, "primary_instrument": "CFFEX.IF2502"},
            }
        ]
        if revisions is not None:
            config["dal"].pop("cache_dir", None)
            config["dal"]["sources"] = {c: s for c, s in sources.items() if c in revisions}
            config["dal"]["revisions"] = revisions
        path = path.with_name(f"{name}.yaml")
        path.write_text(yaml.safe_dump(config))
        return path

    def run_to(root, path, output):
        batch.run_batch(
            load_config(path, start="2025-01-02", end="2025-01-03"),
            base_dir=root / f"{output}-work",
            output=root / output,
            date_source="cli",
        )
        return read_results(root / output)

    automatic = config_for("automatic")
    run_to(tmp_path, automatic, "automatic")
    cache = tmp_path / "automatic-work" / "cache"
    revisions = {}
    for receipt in sorted(cache.rglob("receipt.json")):
        capability = json.loads(receipt.read_text())["capability_id"]
        revisions.setdefault(capability, []).append(str(receipt.parent))
    assert len(revisions[SPOT_BAR_MINUTE]) == 1
    revision_root = Path(revisions[SPOT_BAR_MINUTE][0])
    record = RevisionRecord.model_validate_json((revision_root / "receipt.json").read_text())
    pin = tmp_path / "minute.expected.json"
    if kind == "missing":
        pin = tmp_path / "missing-minute.expected.json"
    elif kind == "inside":
        pin = revision_root / "expected.json"
        pin.write_text(record.to_json())
    elif kind == "symlink":
        pin.unlink(missing_ok=True)
        pin.symlink_to(revision_root / "receipt.json")
    elif kind == "hardlink":
        pin.unlink(missing_ok=True)
        os.link(revision_root / "receipt.json", pin)
    elif kind == "malformed":
        pin.write_text("{not json")
    elif kind == "wrong_source":
        pin.write_text(record.model_copy(update={"source": "other"}).to_json())
    elif kind == "wrong_capability":
        pin.write_text(record.model_copy(update={"capability_id": FUTURE_BAR_MINUTE}).to_json())
    elif kind == "wrong_digest":
        pin.write_text(record.model_copy(update={"content_digest": "0" * 64}).to_json())
    else:
        pin.write_text(record.to_json())
    if kind == "interval":
        demand_interval[0] = 3
    called.clear()
    config_path = config_for("minute-pinned", revisions)
    config = yaml.safe_load(config_path.read_text())
    config["dal"]["expected_records"] = {SPOT_BAR_MINUTE: str(pin)}
    config_path.write_text(yaml.safe_dump(config))

    loaded = load_config(config_path, start="2025-01-02", end="2025-01-03")
    assert loaded.dal.expected_records[SPOT_BAR_MINUTE] == pin
    output = tmp_path / "minute-fail"
    with pytest.raises(batch.BatchError, match=SPOT_BAR_MINUTE) as caught:
        batch.run_batch(
            load_config(config_path, start="2025-01-02", end="2025-01-03"),
            base_dir=tmp_path / "minute-fail-work",
            output=output,
            date_source="cli",
        )
    assert re.search(detail, str(caught.value)), str(caught.value)
    assert called == []
    assert not output.exists()


def test_admission_counters_show_no_extra_pass_for_pinned_cached_uncached_and_manifest(
    tmp_path, monkeypatch
):
    from joseph_dal.row_provider import RowProviderSpec
    from joseph_dal.row_registration import register_row_provider
    from joseph_dal.schemas import default_registry

    calls = []
    original_admit = joseph_dal.admit_capabilities

    def counted(request):
        calls.append(sorted(request.demands))
        return original_admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", counted)

    # Pinned: one receipt admission, then scoped reads reuse the admitted window.
    root, _record, expected, registration, _reads = _valid_setup(tmp_path / "pinned")
    state = _state(tmp_path / "pinned", root, expected, provider=registration)
    window = state.pinned_one(SPOT_BAR_MINUTE, {CELL}, {CELL}, tmp_path / "pinned" / "work")
    assert window.result.manifest["host_counters"]["admissions"] == 1
    assert calls == [[SPOT_BAR_MINUTE]]
    state.scope_pinned(SPOT_BAR_MINUTE, {CELL})
    state.scope_pinned(SPOT_BAR_MINUTE, {CELL})
    assert len(calls) == 1

    # Manifest: the exact manifest demand is verified once and cached for later reads.
    manifest = {
        "status": "success",
        "source": "fixture",
        "schema_version": "1",
        "capability_id": SPOT_BAR_MINUTE,
        "demand": [
            {
                "capability_id": SPOT_BAR_MINUTE,
                "day": DAY.isoformat(),
                "symbol": "X",
                "interval": 5,
            }
        ],
        "revisions": [
            {
                "root": str(root),
                "record": json.loads((root / "receipt.json").read_text()),
                "scope": [
                    {
                        "capability_id": SPOT_BAR_MINUTE,
                        "day": DAY.isoformat(),
                        "symbol": "X",
                        "interval": 5,
                    }
                ],
            }
        ],
    }
    manifest_registration, _ = _provider("minute", root)
    manifest_state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={SPOT_BAR_MINUTE: ["minute"]},
                revisions={},
                replay_manifests={SPOT_BAR_MINUTE: manifest},
                expected_records={},
                providers={},
                corporate_actions=None,
            )
        ),
        providers={"minute": manifest_registration},
        base_dir=tmp_path / "pinned",
        cache_dir=None,
        manifests={SPOT_BAR_MINUTE: manifest},
    )
    _, manifest_admitted = manifest_state.admit_cached(
        SPOT_BAR_MINUTE,
        {CELL},
        work_dir=tmp_path / "manifest-work",
        cache_dir=None,
        allow_manifest_subset=True,
    )
    assert manifest_admitted.manifest["host_counters"]["admissions"] == 1
    assert len(calls) == 2
    manifest_state.admit_cached(
        SPOT_BAR_MINUTE,
        {CELL},
        work_dir=tmp_path / "manifest-work",
        cache_dir=None,
        allow_manifest_subset=True,
    )
    assert len(calls) == 2

    # Warm cache: one receipt verification, zero provider acquisition, then cached.
    warm = tmp_path / "warm"
    cache = warm / "cache"
    namespace = cache / ("provider-" + sha256(b"minute").hexdigest())
    warm_root = namespace / "revision"
    warm_record = _event_revision(warm_root)
    warm_provider, _ = _provider("minute", warm_root)
    warm_state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={SPOT_BAR_MINUTE: ["minute"]},
                revisions={},
                replay_manifests={},
                expected_records={},
                providers={},
                corporate_actions=None,
            )
        ),
        providers={"minute": warm_provider},
        base_dir=warm,
        cache_dir=cache,
        manifests={},
    )
    _, warm_admitted = warm_state.admit_cached(
        SPOT_BAR_MINUTE, {CELL}, work_dir=warm / "work", cache_dir=cache
    )
    assert warm_admitted.manifest["host_counters"]["admissions"] == 1
    assert warm_admitted.revisions[0].revision.record == warm_record
    assert len(calls) == 3
    warm_state.admit_cached(SPOT_BAR_MINUTE, {CELL}, work_dir=warm / "work", cache_dir=cache)
    assert len(calls) == 3

    # Uncached: in-memory row admission performs zero receipt verifications and reads once.
    rows_called = []

    def rows_source(cells):
        rows_called.append(1)
        return [{"close": 3.0, "known_at": STAMP}]

    spec = RowProviderSpec(
        "memory_minute",
        SPOT_BAR_MINUTE,
        ("close",),
        ("close",),
        lambda row: CELL,
        rows_source,
        cache_default=False,
        supported_intervals=(5,),
    )
    memory_registration = register_row_provider(spec, registry=default_registry())
    memory_state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={SPOT_BAR_MINUTE: ["memory_minute"]},
                revisions={},
                replay_manifests={},
                expected_records={},
                providers={},
                corporate_actions=None,
            )
        ),
        providers={"memory_minute": memory_registration},
        base_dir=tmp_path / "memory",
        cache_dir=None,
        manifests={},
    )
    _, admitted = memory_state.admit_cached(
        SPOT_BAR_MINUTE,
        {CELL},
        work_dir=tmp_path / "memory" / "work",
        cache_dir=None,
    )
    assert admitted.manifest["mode"] == "memory"
    assert admitted.manifest["host_counters"] == {}
    assert len(rows_called) == 1
    assert len(calls) == 4
    memory_state.admit_cached(
        SPOT_BAR_MINUTE,
        {CELL},
        work_dir=tmp_path / "memory" / "work",
        cache_dir=None,
    )
    assert len(calls) == 4
    assert len(rows_called) == 1


def test_pinned_standalone_spot_minute_with_authority_source_uses_no_futures_binding(
    tmp_path, monkeypatch
):
    from joseph_dal.republication import authority_lineage

    from joseph_mini.batch_admission import resolve_authority_context

    root, record, _expected, minute_registration, reads = _valid_setup(
        tmp_path, published_only=True
    )
    authority_root = tmp_path / "authority"
    authority_root.mkdir()
    payload = authority_lineage([record])
    (authority_root / "lineage.json").write_bytes(payload)
    files = (
        RevisionFile(path="lineage.json", size=len(payload), digest=sha256(payload).hexdigest()),
    )
    authority_record = RevisionRecord(
        capability_id=FUTURE_CONTRACT_AUTHORITY,
        schema_version="1",
        source="authority",
        revision_id="authority",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(
            FUTURE_CONTRACT_AUTHORITY, "1", "authority", files
        ),
    )
    (authority_root / "receipt.json").write_text(authority_record.to_json())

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
        def closed_week_before():
            return date(2026, 1, 5)

        @staticmethod
        def coverage(revision):
            return Coverage(
                "authority",
                "1",
                frozenset({CoverageCell(FUTURE_CONTRACT_AUTHORITY, date(2026, 1, 2), None)}),
                True,
            )

        @staticmethod
        def iter_events(revision, capability):
            return iter(())

    module = ModuleType("standalone_authority_provider")
    module.DAL_PROVIDERS = {"authority": Authority}
    authority_registration = discover_batch_providers([module], schemas=default_registry())[
        "authority"
    ]
    config = SimpleNamespace(
        start=DAY,
        end=DAY,
        dal=SimpleNamespace(
            sources={
                SPOT_BAR_MINUTE: ["minute"],
                FUTURE_CONTRACT_AUTHORITY: ["authority"],
            },
            revisions={
                SPOT_BAR_MINUTE: [str(root)],
                FUTURE_CONTRACT_AUTHORITY: [str(authority_root)],
            },
            replay_manifests={},
            expected_records={},
            providers={},
            corporate_actions=None,
        ),
    )
    providers = {"minute": minute_registration, "authority": authority_registration}
    resolve_calls = []
    original_resolve = joseph_dal.resolve_authority

    def capture_resolve(**kwargs):
        resolve_calls.append(kwargs)
        return original_resolve(**kwargs)

    monkeypatch.setattr(joseph_dal, "resolve_authority", capture_resolve)
    authority = resolve_authority_context(config, providers, tmp_path, None)
    assert authority is not None
    assert resolve_calls
    assert resolve_calls[0]["governed_capabilities"] == frozenset()
    requests = []
    original_admit = joseph_dal.admit_capabilities

    def capture_admit(request):
        requests.append(request)
        return original_admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture_admit)
    state = AdmissionState(
        config=config,
        providers=providers,
        base_dir=tmp_path,
        cache_dir=None,
        manifests={},
        authority=authority,
    )
    instance = SimpleNamespace(
        strategy=SimpleNamespace(
            sessions=(DAY,),
            warmup_dates=(),
            children={},
            primary_instrument="X",
        ),
        uses_selector=False,
        demands={SPOT_BAR_MINUTE: {CELL}},
    )
    from joseph_mini.batch_admission import prepare_pinned_admissions

    prepare_pinned_admissions(state, [instance], {}, work_dir=tmp_path / "pinned")
    window = state.pinned[SPOT_BAR_MINUTE]
    assert window.result.revisions[0].revision.record == record
    assert len(requests) == 1
    assert requests[0].allow_partial is True
    assert requests[0].context.authority_binding is None
    assert reads == []
