from datetime import date
from types import SimpleNamespace as NS

from joseph_dal import CoverageCell

from joseph_mini.batch_weight_decisions import _WeightInputs
from joseph_mini.batch_weight_replay import admitted_execution_binding


def test_legacy_execution_binding_requires_registered_pinned_identity(monkeypatch):
    import joseph_dal as admission

    cell = CoverageCell("spot-bar", date(2024, 1, 2), "SSE.510050")
    record = NS(capability_id="daily_bars", schema_version="1", revision_id="original")
    provider = NS(
        legacy_adapter={"id": "adapter"},
        capability_id="spot-bar",
        legacy_capability_id="daily_bars",
    )
    registration = NS(provider_id="daily", provider=provider)
    source = NS(registration=registration, offline=provider, compatible=lambda r: True)
    scoped = NS(revision=NS(record=record), provider=source, scope={cell})
    result = NS(
        revisions=[scoped], gaps=frozenset(), manifest={"legacy_adapter": {"id": "adapter"}}
    )
    dal = NS(
        sources={"spot-bar": ["daily"]},
        expected_records={"spot-bar": "independent.json"},
        revisions={"spot-bar": ["revision"]},
    )
    state = NS(config=NS(dal=dal), providers={"daily": registration}, base_dir=None)
    inputs = _WeightInputs(
        {"spot-bar": result}, {}, {"spot-bar": {cell}}, (), admission_state=state
    )
    monkeypatch.setattr(admission, "resolve_expected_record", lambda *a, **k: record)
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == ("daily", None)
    for index_identity in ("index_bars", "index-bar"):
        record.capability_id = index_identity
        provider.legacy_capability_id = index_identity
        assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)
    record.capability_id = "daily_bars"
    provider.legacy_capability_id = "daily_bars"
    state.providers["daily"] = NS(provider_id="daily", provider=provider)
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)
    state.providers["daily"] = registration
    monkeypatch.setattr(
        admission,
        "resolve_expected_record",
        lambda *a, **k: NS(capability_id="daily_bars", schema_version="1", revision_id="other"),
    )
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)
    monkeypatch.setattr(admission, "resolve_expected_record", lambda *a, **k: record)
    result.revisions.append(
        NS(revision=NS(record=NS(capability_id="spot-bar")), provider=source, scope={cell})
    )
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)
    result.revisions.pop()
    result.manifest["legacy_adapter"] = {"id": "wrong"}
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)
    result.manifest["legacy_adapter"] = {"id": "adapter"}
    provider.legacy_adapter = None
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)
    provider.legacy_adapter = {"id": "adapter"}
    source.compatible = lambda r: False
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)
    source.compatible = lambda r: True
    scoped.scope = set()
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)
    scoped.scope = {cell}
    assert admitted_execution_binding(inputs, "spot-bar", "minute") == (None, None)
    inputs.cells["spot-bar"] = set()
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)


def test_canonical_daily_and_wrong_interval():
    day = date(2024, 1, 2)
    cell = CoverageCell("spot-bar", day, "SSE.510050")
    record = NS(capability_id="spot-bar")
    scoped = NS(revision=NS(record=record), scope={cell})
    result = NS(revisions=[scoped], gaps=frozenset())
    inputs = _WeightInputs({"spot-bar": result}, {}, {"spot-bar": {cell}}, ())
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == ("daily", None)
    wrong = NS(capability_id="spot-bar", interval=1)
    scoped.scope = [wrong]
    assert admitted_execution_binding(inputs, "spot-bar", "daily") == (None, None)


def test_prepare_uses_same_fail_closed_gateway_validation(monkeypatch):
    import pytest

    from joseph_mini.batch_providers import BatchError
    from joseph_mini.batch_weight_replay import validate_prepared_daily_execution

    inputs = _WeightInputs({}, {}, {"spot-bar": set()}, ())

    def reject(config, bar_class, *, required):
        assert required == ("spot-bar",)
        assert bar_class is None
        raise BatchError("unknown execution class")

    monkeypatch.setattr("joseph_mini.batch_weight_replay.gateway_execution_params", reject)
    with pytest.raises(BatchError, match="unknown execution class"):
        validate_prepared_daily_execution(object(), [inputs])
