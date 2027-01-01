import json
from datetime import UTC, date, datetime
from hashlib import sha256
from types import ModuleType, SimpleNamespace

import pytest
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import (
    CapabilityDeclaration,
    CoverageCell,
    discover_batch_providers,
)
from joseph_dal.coverage import Coverage
from joseph_dal.schemas import default_registry

from joseph_mini import batch, batch_admission
from joseph_mini.batch_admission import AdmissionState, TrackedWindow


def _event_revision(root, capability, events):
    root.mkdir(parents=True, exist_ok=True)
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
            for cell, stamp, row in events
        ]
    ).encode()
    (root / "data").write_bytes(payload)
    files = (RevisionFile(path="data", size=len(payload), digest=sha256(payload).hexdigest()),)
    record = RevisionRecord(
        capability_id=capability,
        schema_version="1",
        source="fixture",
        revision_id=f"revision-{root.name}",
        files=files,
        content_digest=RevisionRecord.compute_content_digest(capability, "1", "fixture", files),
    )
    (root / "receipt.json").write_text(record.to_json())
    return record


def _provider(cache, provider_id, capability, events, *, revision_name="revision"):
    root = cache / ("provider-" + sha256(provider_id.encode()).hexdigest()) / revision_name
    _event_revision(root, capability, events)
    covered = frozenset(cell for cell, _, _ in events)
    called = []
    cap = capability
    _provider_id = provider_id

    class Provider:
        provider_id = _provider_id
        transports = ("file",)
        capabilities = (
            CapabilityDeclaration(
                capability_id=cap,
                schema_version="1",
                source="fixture",
                history_mode="by_date",
            ),
        )

        @staticmethod
        def compatible(revision):
            called.append("compatible")
            return revision.record.source == "fixture"

        @staticmethod
        def closed_week_before():
            return date(2026, 1, 5)

        @staticmethod
        def coverage(revision):
            return Coverage("fixture", "1", covered, True)

        @staticmethod
        def iter_events(revision, requested_capability):
            with revision.open_verified("data") as data:
                rows = json.load(data)
            for entry in rows:
                cell_data = entry["cell"]
                cell = CoverageCell(
                    cell_data["capability_id"],
                    date.fromisoformat(cell_data["day"]),
                    cell_data["symbol"],
                    cell_data.get("interval"),
                )
                yield cell, datetime.fromisoformat(entry["timestamp"]), entry["row"]

    module = ModuleType(f"provider_{provider_id}_{revision_name}")
    module.DAL_PROVIDERS = {provider_id: Provider}
    registration = discover_batch_providers([module], schemas=default_registry())[provider_id]
    return registration, called


def _state(cache, providers, sources):
    return AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources=sources,
                revisions={},
                replay_manifests={},
                expected_records={},
                providers={},
                corporate_actions=None,
            )
        ),
        providers=providers,
        base_dir=cache,
        cache_dir=cache,
        manifests={},
    )


def _window_state(cache, providers, sources, capability, cells):
    state = _state(cache, providers, sources)
    result = state._admit_raw({capability: cells}, cache / "work", allow_partial=True)
    state.windows[capability] = TrackedWindow(state, capability, result.window(capability))
    state.window_mode = True
    return state


def test_window_selection_defers_gaps_preserves_priority_and_records_selected_receipts(
    tmp_path,
):
    capability = "bars"
    first = CoverageCell(capability, date(2025, 1, 2), "IF")
    second = CoverageCell(capability, date(2025, 1, 3), "IF")
    missing = CoverageCell(capability, date(2025, 1, 4), "IF")
    stamp = datetime(2025, 1, 2, tzinfo=UTC)
    cache = tmp_path / "cache"
    first_provider, _ = _provider(
        cache, "first", capability, [(first, stamp, {"revision": "first"})]
    )
    second_provider, _ = _provider(
        cache,
        "second",
        capability,
        [(first, stamp, {"revision": "second"}), (second, stamp, {"revision": "second"})],
    )
    state = _window_state(
        cache,
        {"first": first_provider, "second": second_provider},
        {capability: ["first", "second"]},
        capability,
        {first, second, missing},
    )
    provider, result = state.scope_window(capability, {first})
    assert provider == "first"
    assert result.revisions[0].scope == {first}
    assert batch._provenance(capability, provider, result)["revisions"][0]["revision_id"] == (
        "revision-revision"
    )
    window = state.windows[capability]
    assert (
        batch._window_provenance(capability, provider, result, window)["revisions"][0]["receipt"]
        == result.manifest["revisions"][0]["record"]
    )
    provider, result = state.scope_window(capability, {first, second})
    assert provider == "first"
    assert {item.scope for item in result.revisions} == {frozenset({first}), frozenset({second})}
    with pytest.raises(batch.BatchError, match="required cells missing"):
        state.scope_window(capability, {missing})
    _, first_read = state.scope_window(capability, {first})
    _, repeated_read = state.scope_window(capability, {first})
    first_revision = first_read.manifest["revisions"][0]
    repeated_revision = repeated_read.manifest["revisions"][0]
    first_provenance = batch._window_provenance(capability, "first", first_read, window)
    repeated_provenance = batch._window_provenance(capability, "first", repeated_read, window)
    receipt = first_provenance["revisions"][0]["receipt"]
    assert receipt is repeated_provenance["revisions"][0]["receipt"]
    assert receipt == first_revision["record"] == repeated_revision["record"]
    assert receipt is not first_revision["record"]
    assert first_revision["record"] == repeated_revision["record"]
    assert first_revision["scope"] is not repeated_revision["scope"]
    assert state.single == {}


def test_window_aggregates_disjoint_provider_scopes_and_ignores_admission_errors(tmp_path):
    capability = "bars"
    first = CoverageCell(capability, date(2025, 1, 2), "IF")
    second = CoverageCell(capability, date(2025, 1, 3), "IF")
    missing = CoverageCell(capability, date(2025, 1, 4), "IF")
    stamp = datetime(2025, 1, 2, tzinfo=UTC)
    cache = tmp_path / "cache"
    first_provider, _ = _provider(cache, "first", capability, [(first, stamp, {})])
    second_provider, _ = _provider(cache, "second", capability, [(second, stamp, {})])
    state = _window_state(
        cache,
        {"first": first_provider, "second": second_provider},
        {capability: ["first", "second"]},
        capability,
        {first, second, missing},
    )
    provider, result = state.scope_window(capability, {first, second})
    assert provider == "first"
    assert {item.scope for item in result.revisions} == {frozenset({first}), frozenset({second})}
    with pytest.raises(batch.BatchError, match="required cells missing"):
        state.scope_window(capability, {missing})

    class Broken:
        provider_id = "broken"
        transports = ("file",)
        capabilities = (
            CapabilityDeclaration(
                capability_id=capability,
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
            raise ValueError("overlap conflict")

        @staticmethod
        def iter_events(revision, requested):
            return iter(())

    module = ModuleType("broken_fixture")
    module.DAL_PROVIDERS = {"broken": Broken}
    broken = discover_batch_providers([module], schemas=default_registry())["broken"]
    state = _state(cache, {"broken": broken}, {capability: ["broken"]})
    with pytest.raises(batch.BatchError, match="data access failed"):
        state.admit_single(capability, {first}, tmp_path / "broken-work")


def test_window_does_not_admit_shadowed_provider(tmp_path):
    capability = "bars"
    cell = CoverageCell(capability, date(2025, 1, 2), "IF")
    stamp = datetime(2025, 1, 2, tzinfo=UTC)
    cache = tmp_path / "cache"
    first_provider, _ = _provider(cache, "first", capability, [(cell, stamp, {})])
    second_provider, called = _provider(
        cache, "second", capability, [(cell, stamp, {})], revision_name="shadow"
    )
    state = _window_state(
        cache,
        {"first": first_provider, "second": second_provider},
        {capability: ["first", "second"]},
        capability,
        {cell},
    )
    provider, _ = state.scope_window(capability, {cell})
    assert provider == "first"
    assert called == []


def test_weight_reads_resolve_each_session_when_requested(tmp_path, monkeypatch):
    capability = "bars"
    first = CoverageCell(capability, date(2025, 1, 2), "IF")
    second = CoverageCell(capability, date(2025, 1, 3), "IF")
    stamp = datetime(2025, 1, 2, tzinfo=UTC)
    cache = tmp_path / "cache"
    first_provider, _ = _provider(cache, "first", capability, [(first, stamp, {})])
    second_provider, _ = _provider(cache, "second", capability, [(second, stamp, {})])
    state = _window_state(
        cache,
        {"first": first_provider, "second": second_provider},
        {capability: ["first", "second"]},
        capability,
        {first, second},
    )
    inputs = batch._WeightInputs({}, {}, {}, (), state.windows, [])

    def events(requested_capability, result, cells=None):
        for item in result.revisions:
            for cell in item.scope:
                yield cell.day, item.revision.record.revision_id

    monkeypatch.setattr(batch_admission, "_merged_events", events)
    assert list(batch._weight_events(inputs, capability, {first, second})) == [
        (first.day, "revision-revision"),
        (second.day, "revision-revision"),
    ]
    assert [item["provider"] for item in inputs.provenance] == ["first", "second"]
    assert [item["revisions"][0]["receipt"]["revision_id"] for item in inputs.provenance] == [
        "revision-revision",
        "revision-revision",
    ]


def test_optional_weight_gap_is_deferred_until_the_cell_is_required(tmp_path, monkeypatch):
    capability = "bars"
    first = CoverageCell(capability, date(2025, 1, 2), "IF")
    missing = CoverageCell(capability, date(2025, 1, 3), "IF")
    stamp = datetime(2025, 1, 2, tzinfo=UTC)
    cache = tmp_path / "cache"
    provider, _ = _provider(cache, "first", capability, [(first, stamp, {})])
    state = _window_state(
        cache,
        {"first": provider},
        {capability: ["first"]},
        capability,
        {first, missing},
    )
    inputs = batch._WeightInputs({}, {}, {}, (), state.windows, [])

    def events(requested_capability, result, cells=None):
        yield first.day, "available"

    monkeypatch.setattr(batch_admission, "_merged_events", events)
    assert list(batch._weight_events(inputs, capability, {first, missing}, optional=True)) == [
        (first.day, "available")
    ]
    with pytest.raises(batch.BatchError, match="required cells missing"):
        list(batch._weight_events(inputs, capability, {missing}))


@pytest.mark.parametrize("module_name", ["synthetic_alpha.provider", "synthetic_beta.provider"])
def test_plugin_admission_diagnostics_are_safe(module_name):
    from joseph_dal.exceptions import DalHostError

    from joseph_mini.batch_providers import _admission_error_message

    namespace = {"__name__": module_name, "DalHostError": DalHostError}
    exec(  # noqa: S102
        "class PluginError(DalHostError):\n    pass\ndef fail(error):\n    raise error\n",
        namespace,
    )
    for error, expected in (
        (DalHostError("safe diagnostic"), "safe diagnostic"),
        (namespace["PluginError"]("secret-canary"), "PluginError"),
        (ValueError("secret-canary"), "ValueError"),
        (RuntimeError("secret-canary"), "RuntimeError"),
    ):
        try:
            namespace["fail"](error)
        except Exception as exc:  # noqa: BLE001
            assert _admission_error_message(exc) == expected


def test_dal_origin_does_not_trust_external_value_error_subclass():
    from joseph_mini.batch_providers import _admission_error_message

    plugin = {"__name__": "synthetic_plugin.provider"}
    exec("class PluginError(ValueError):\n    pass\n", plugin)  # noqa: S102
    dal = {"__name__": "joseph_dal.admission"}
    exec("def fail(error):\n    raise error\n", dal)  # noqa: S102
    try:
        dal["fail"](plugin["PluginError"]("secret-canary"))
    except Exception as exc:  # noqa: BLE001
        assert _admission_error_message(exc) == "PluginError"
