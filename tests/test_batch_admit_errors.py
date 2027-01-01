import json
import sys
from datetime import UTC, date, datetime, time
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import joseph_dal
import pytest
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import (
    SPOT_BAR,
    TRADING_CALENDAR,
    AdmissionContext,
    CapabilityDeclaration,
    CoverageCell,
    discover_batch_providers,
)
from joseph_dal.coverage import Coverage
from joseph_dal.preflight import GapError

from joseph_mini import batch
from joseph_mini.batch import BatchError
from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_config import load_config


def _config(tmp_path, *, sources=None, revisions=None, expected_records=None, plugins=None):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "plugins": list(plugins or []),
                "start": "2025-01-02",
                "end": "2025-01-03",
                "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
                "accounts": [{"id": "main", "initial_capital": 200000}],
                "strategies": [
                    {
                        "id": "strategy-1",
                        "portfolio": "equal",
                        "accounts": ["main"],
                        "klass": "Example",
                        "params": {"quantity": 2},
                    }
                ],
                "dal": {
                    "sources": sources or {SPOT_BAR: ["example"]},
                    **({"revisions": revisions} if revisions is not None else {}),
                    **(
                        {"expected_records": expected_records}
                        if expected_records is not None
                        else {}
                    ),
                },
                "trading_gateway": {"params": {"fill_timing": "same_close"}},
            }
        )
    )
    return load_config(path)


def _state(config, providers=None, *, cache_dir=None, base_dir=None):
    return AdmissionState(
        config=config,
        providers=providers or {},
        base_dir=base_dir or Path("."),
        cache_dir=cache_dir,
        manifests={},
    )


def test_pinned_capabilities_use_independent_trusted_records_through_stream(tmp_path, monkeypatch):
    day = date(2025, 1, 2)
    capabilities = ("etf_daily_inputs", TRADING_CALENDAR)
    module = ModuleType("pinned_fixture")
    module.DAL_PROVIDERS = {}
    records = {}
    for capability in capabilities:
        cell = CoverageCell(capability, day, None)

        def make_provider(name, covered):
            class Provider:
                provider_id = name
                transports = ("file",)
                requires_expected_record = True
                single_revision = True
                capabilities = (
                    CapabilityDeclaration(
                        capability_id=name,
                        schema_version="1",
                        source="fixture",
                        history_mode="by_date",
                    ),
                )

                @staticmethod
                def compatible(revision):
                    return revision.record.capability_id == name

                @staticmethod
                def coverage(revision):
                    return Coverage("fixture", "1", frozenset({covered}), True)

                @staticmethod
                def iter_events(revision, capability):
                    with revision.open_verified("data") as data:
                        yield covered, datetime.combine(day, time(), UTC), json.load(data)

            return Provider

        module.DAL_PROVIDERS[capability] = make_provider(capability, cell)
        root = tmp_path / capability
        root.mkdir()
        payload = json.dumps({"capability": capability}).encode()
        (root / "data").write_bytes(payload)
        files = (RevisionFile(path="data", size=len(payload), digest=sha256(payload).hexdigest()),)
        record = RevisionRecord(
            capability_id=capability,
            schema_version="1",
            source="fixture",
            revision_id=capability,
            files=files,
            content_digest=RevisionRecord.compute_content_digest(capability, "1", "fixture", files),
        )
        records[capability] = record
        (root / "receipt.json").write_text(record.to_json())
        (tmp_path / f"{capability}.pin.json").write_text(record.to_json())

    monkeypatch.setitem(sys.modules, module.__name__, module)
    providers = discover_batch_providers([module])
    data = _config(
        tmp_path,
        plugins=["pinned_fixture"],
    ).model_dump(mode="json")
    data["dal"] = {
        "sources": {c: [c] for c in capabilities},
        "revisions": {c: [c] for c in capabilities},
        "expected_records": {c: f"{c}.pin.json" for c in capabilities},
    }
    config = batch.BatchConfig.model_validate(data)
    with pytest.raises(ValueError, match="unknown capability 'unknown'"):
        invalid = json.loads(json.dumps(data))
        invalid["dal"]["expected_records"]["unknown"] = "unknown.pin.json"
        batch.BatchConfig.model_validate(invalid)
    with pytest.raises(ValueError, match="expected record for capability 'etf_daily_inputs'"):
        invalid = json.loads(json.dumps(data))
        invalid["dal"]["revisions"]["etf_daily_inputs"].append("second")
        batch.BatchConfig.model_validate(invalid)

    def read(capability, state):
        cell = CoverageCell(capability, day, None)
        window = state.pinned_one(capability, {cell}, {cell}, tmp_path / "work")
        _, result = state.scope_pinned(capability, {cell})
        assert window.capability_id == capability
        return [event for _, event in batch._merged_events(capability, result)]

    for capability in capabilities:
        state = _state(config, providers, base_dir=tmp_path)
        assert read(capability, state) == [{"capability": capability}]
    (tmp_path / f"{TRADING_CALENDAR}.pin.json").write_text(records["etf_daily_inputs"].to_json())
    state = _state(config, providers, base_dir=tmp_path)
    with pytest.raises(batch.BatchError, match=TRADING_CALENDAR):
        read(TRADING_CALENDAR, state)
    (tmp_path / "etf_daily_inputs.pin.json").unlink()
    state = _state(config, providers, base_dir=tmp_path)
    with pytest.raises(batch.BatchError, match="etf_daily_inputs"):
        read("etf_daily_inputs", state)
    del config.dal.expected_records["etf_daily_inputs"]
    state = _state(config, providers, base_dir=tmp_path)
    with pytest.raises(batch.BatchError, match="etf_daily_inputs"):
        read("etf_daily_inputs", state)


@pytest.mark.parametrize("context_kind", ["default", "explicit", "base_flag", "capability_flag"])
def test_calendar_admission_preserves_corporate_action_records(tmp_path, monkeypatch, context_kind):
    day = date(2025, 1, 2)
    cells = {
        SPOT_BAR: CoverageCell(SPOT_BAR, day, "X"),
        TRADING_CALENDAR: CoverageCell(TRADING_CALENDAR, day, None),
    }
    provider_ids = {SPOT_BAR: "daily", TRADING_CALENDAR: "calendar"}
    module = ModuleType("corporate_calendar_fixture")
    module.DAL_PROVIDERS = {}
    records = {}
    for capability in (SPOT_BAR, TRADING_CALENDAR):
        cell = cells[capability]

        def make_provider(name, covered, capability_id):
            class Provider:
                provider_id = name
                transports = ("file",)
                requires_expected_record = True
                single_revision = True
                capabilities = (
                    CapabilityDeclaration(
                        capability_id=capability_id,
                        schema_version="1",
                        source="fixture",
                        history_mode="by_date",
                    ),
                )

                @staticmethod
                def compatible(revision):
                    return revision.record.capability_id == capability_id

                @staticmethod
                def coverage(revision):
                    return Coverage("fixture", "1", frozenset({covered}), True)

                @staticmethod
                def iter_events(revision, requested):
                    with revision.open_verified("data") as data:
                        yield covered, datetime.combine(day, time(), UTC), json.load(data)

            return Provider

        module.DAL_PROVIDERS[provider_ids[capability]] = make_provider(
            provider_ids[capability], cell, capability
        )
        root = tmp_path / provider_ids[capability]
        root.mkdir()
        payload = json.dumps({"capability": capability}).encode()
        (root / "data").write_bytes(payload)
        files = (RevisionFile(path="data", size=len(payload), digest=sha256(payload).hexdigest()),)
        record = RevisionRecord(
            capability_id=capability,
            schema_version="1",
            source="fixture",
            revision_id=capability,
            files=files,
            content_digest=RevisionRecord.compute_content_digest(capability, "1", "fixture", files),
        )
        records[capability] = record
        (root / "receipt.json").write_text(record.to_json())
        (tmp_path / f"{provider_ids[capability]}.pin.json").write_text(record.to_json())

    monkeypatch.setitem(sys.modules, module.__name__, module)
    providers = discover_batch_providers([module])
    requests = []
    admit = joseph_dal.admit_capabilities

    def capture(request):
        requests.append(request)
        return admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    data = _config(tmp_path, plugins=[module.__name__]).model_dump(mode="json")
    data["dal"] = {
        "sources": {capability: [provider_ids[capability]] for capability in cells},
        "revisions": {capability: [provider_ids[capability]] for capability in cells},
        "expected_records": {
            capability: f"{provider_ids[capability]}.pin.json" for capability in cells
        },
        **({} if context_kind != "default" else {"corporate_actions": {"source": SPOT_BAR}}),
    }
    config = batch.BatchConfig.model_validate(data)
    state = _state(config, providers, base_dir=tmp_path)
    context = {
        "explicit": AdmissionContext(corporate_actions=True),
        "base_flag": AdmissionContext(
            provider_policy_flags={"corporate_action_verification": True}
        ),
    }.get(context_kind)
    capability_contexts = (
        {SPOT_BAR: AdmissionContext(provider_policy_flags={"corporate_actions": True})}
        if context_kind == "capability_flag"
        else None
    )
    if capability_contexts is None:
        provider, result = state.admit_single(
            TRADING_CALENDAR,
            {cells[TRADING_CALENDAR]},
            tmp_path / "work",
            context=context,
        )
    else:
        admission = state._admit_raw(
            {TRADING_CALENDAR: {cells[TRADING_CALENDAR]}},
            tmp_path / "work",
            capability_contexts=capability_contexts,
        )
        window = admission.window(TRADING_CALENDAR)
        provider, result = window.provider_id, window.result
    assert provider == "calendar"
    assert result.revisions[0].scope == frozenset({cells[TRADING_CALENDAR]})
    assert set(requests[-1].sources) == set(cells)
    assert set(requests[-1].revisions) == set(cells)
    assert set(requests[-1].expected_records) == set(cells)

    if context_kind == "default":
        explicit = {
            capability: tmp_path / f"{provider_ids[capability]}.pin.json" for capability in cells
        }
        state._admit_raw(
            {TRADING_CALENDAR: {cells[TRADING_CALENDAR]}},
            tmp_path / "explicit",
            context=AdmissionContext(corporate_actions=True),
            expected_records=explicit,
        )
        assert requests[-1].expected_records == explicit
        del config.dal.expected_records[SPOT_BAR]
        with pytest.raises(batch.BatchError) as missing:
            _state(config, providers, base_dir=tmp_path).admit_single(
                TRADING_CALENDAR, {cells[TRADING_CALENDAR]}, tmp_path / "missing"
            )
        assert "corporate actions require one pinned spot-bar" in str(missing.value)
        config.dal.expected_records[SPOT_BAR] = tmp_path / "daily.pin.json"
        (tmp_path / "daily.pin.json").write_text(records[TRADING_CALENDAR].to_json())
        with pytest.raises(batch.BatchError) as conflict:
            _state(config, providers, base_dir=tmp_path).admit_single(
                TRADING_CALENDAR, {cells[TRADING_CALENDAR]}, tmp_path / "conflict"
            )
        assert "expected record capability mismatch" in str(conflict.value)


def test_data_access_error_names_a_designed_dal_diagnostic(tmp_path, monkeypatch):
    from joseph_dal.coverage import Coverage, coverage_gaps

    def conflict(*args, **kwargs):
        coverage_gaps(
            {CoverageCell(SPOT_BAR, date(2025, 1, 2), "X")},
            [Coverage("other", "1", frozenset(), True)],
            source="src",
            schema_version="1",
        )

    monkeypatch.setattr(joseph_dal, "admit_capabilities", conflict)
    with pytest.raises(
        BatchError, match=r"data access failed for spot-bar: .*coverage source or schema mismatch"
    ):
        _state(_config(tmp_path)).admit_single(
            SPOT_BAR, [CoverageCell(SPOT_BAR, date(2025, 1, 2), "X")], tmp_path
        )


def test_builtin_value_error_outside_the_dal_layer_is_reduced_to_its_type(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("SENTINEL raised in test code, not a DAL diagnostic")

    monkeypatch.setattr(joseph_dal, "admit_capabilities", fail)
    with pytest.raises(BatchError) as caught:
        _state(_config(tmp_path)).admit_single(
            SPOT_BAR, [CoverageCell(SPOT_BAR, date(2025, 1, 2), "X")], tmp_path
        )
    assert "ValueError" in str(caught.value)
    assert "SENTINEL" not in str(caught.value)


def test_first_party_dal_exception_messages_are_shown_as_designed(tmp_path, monkeypatch):
    from joseph_dal.verify import admit_receipt_file

    def fail(*args, **kwargs):
        admit_receipt_file(Path(tmp_path / "missing-root"), "receipt.json")

    monkeypatch.setattr(joseph_dal, "admit_capabilities", fail)
    with pytest.raises(BatchError) as caught:
        _state(_config(tmp_path)).admit_single(
            SPOT_BAR, [CoverageCell(SPOT_BAR, date(2025, 1, 2), "X")], tmp_path
        )
    assert "cannot open revision receipt" in str(caught.value)
    assert str(tmp_path) in str(caught.value)


@pytest.mark.parametrize(
    ("error", "name", "secret"),
    [
        (RuntimeError("token=SENTINEL"), "RuntimeError", "SENTINEL"),
        (
            OSError("[Errno 2] No such file or directory: /secret/path/receipt.json"),
            "OSError",
            "/secret/path",
        ),
    ],
)
def test_exception_text_outside_the_dal_layer_is_hidden(tmp_path, monkeypatch, error, name, secret):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(joseph_dal, "admit_capabilities", fail)
    with pytest.raises(BatchError) as caught:
        _state(_config(tmp_path)).admit_single(
            SPOT_BAR, [CoverageCell(SPOT_BAR, date(2025, 1, 2), "X")], tmp_path
        )
    assert name in str(caught.value)
    assert secret not in str(caught.value)
    assert caught.value.__cause__ is error


def test_gap_error_keeps_the_coverage_summary(tmp_path, monkeypatch):
    def gap(*args, **kwargs):
        raise GapError(frozenset({CoverageCell(SPOT_BAR, date(2025, 1, 2), "X")}))

    monkeypatch.setattr(joseph_dal, "admit_capabilities", gap)
    with pytest.raises(
        BatchError, match=r"insufficient coverage for spot-bar: 1 missing cells on 2025-01-02"
    ):
        _state(_config(tmp_path)).admit_single(
            SPOT_BAR, [CoverageCell(SPOT_BAR, date(2025, 1, 2), "X")], tmp_path
        )


@pytest.mark.parametrize(
    "case",
    [
        "match",
        "unbound",
        "wildcard",
        "cutoff",
        "force",
        "multi",
        "owner",
        "clock",
        "range",
        "interval",
        "scope",
        "manifest",
        "policy",
    ],
)
def test_physical_minutes_reuse_only_bound_same_day(tmp_path, monkeypatch, case):
    from types import SimpleNamespace

    cap = "future-bar-minute"
    day, other = date(2025, 1, 2), date(2025, 1, 3)
    state = _state(
        SimpleNamespace(
            dal=SimpleNamespace(
                manifest=SimpleNamespace(sha256="a" * 64), research_futures_catalog=True
            )
        )
    )
    monkeypatch.setattr(state, "admit_single", lambda *args, **kwargs: ("fixture", object()))
    symbol = "CFFEX.IF*" if case == "wildcard" else "CFFEX.IF2502"
    cells = {CoverageCell(cap, day, symbol, 5)}
    if case == "multi":
        cells.add(CoverageCell(cap, other, symbol, 5))

    def read(stage, days, hour):
        context = AdmissionContext(
            session_days=frozenset(days),
            cutoff=datetime(2025, 1, 3, hour, tzinfo=UTC),
            scope=frozenset(cells) if case == "scope" and stage == "opening" else None,
            provider_policy_flags={"test": True} if case == "policy" and stage == "opening" else {},
        )
        return state.admit_cached(
            cap,
            cells,
            work_dir=tmp_path,
            context=context,
            member_minutes=(
                stage,
                2 if case == "owner" and stage == "opening" else 1,
                datetime(
                    2025, 1, 2, 9 if case == "clock" and stage == "opening" else 10, tzinfo=UTC
                ),
            )
            if stage
            else None,
        )

    first = read(None if case == "unbound" else "execute", {day, other}, 10)
    if case == "force":
        monkeypatch.setenv("JOSEPH_DAL_FULL_VERIFICATION", "1")
    if case == "manifest":
        state.config.dal.manifest.sha256 = "b" * 64
    if case == "range":
        cells.add(CoverageCell(cap, day, "CFFEX.IF2503", 5))
    if case == "interval":
        cells = {CoverageCell(cap, day, symbol, 1)}
    second = read("opening", {day}, 9 if case == "cutoff" else 10)
    assert (first is second) == (case == "match")


def _member_minute_planner(tmp_path, day):
    from types import SimpleNamespace

    from joseph_mini.batch_futures_v2 import _HostMemberTerms

    planned = SimpleNamespace(
        strategy=SimpleNamespace(products=["CFFEX.IF", "CFFEX.IC"], timezone="Asia/Shanghai"),
        settings=SimpleNamespace(timing="next_open"),
        minute_interval=5,
    )
    config = SimpleNamespace(
        dal=SimpleNamespace(
            manifest=SimpleNamespace(sha256="a" * 64),
            research_futures_catalog=True,
            sources={},
            corporate_actions=None,
            revisions={},
        )
    )
    state = _state(config)
    provenance = []
    return SimpleNamespace(
        strategy=planned.strategy,
        config=config,
        admission_cache=state,
        work_dir=tmp_path,
        inputs=SimpleNamespace(windows={}, minute_interval=5, cells={}),
        cost_inputs=_HostMemberTerms(planned, "speculative", state, tmp_path, None, provenance),
        calendar=(date(2024, 12, 31), day),
        decision_timing="next_open",
        cache=None,
        manifests={},
        provenance=provenance,
    )


@pytest.mark.parametrize("late", [False, True])
def test_execution_admission_still_checks_the_physical_open(tmp_path, monkeypatch, late):
    from joseph_mini.batch_futures_v2 import _host_opening_cutoffs
    from joseph_mini.batch_weight_replay import BatchDayPlanner

    day, symbol = date(2025, 1, 2), "CFFEX.IF2502"
    clock = datetime(2025, 1, 2, 9, 35, tzinfo=UTC)
    stamp = clock.replace(minute=40) if late else clock
    planner = _member_minute_planner(tmp_path, day)
    state = planner.admission_cache
    planned = planner.cost_inputs.planned
    calls = []

    def admit(*args, **kwargs):
        calls.append(object())
        return "fixture", calls[-1]

    def events(capability, admitted, cells):
        assert admitted is calls[0]
        yield stamp, {"day": day.isoformat(), "symbol": symbol, "timestamp": stamp, "interval": 5}

    monkeypatch.setattr(state, "admit_single", admit)
    monkeypatch.setattr(batch, "_merged_events", events)
    monkeypatch.setattr(batch, "_read_provenance", lambda cap, provider, *_: {"provider": provider})
    BatchDayPlanner.execution_bars(
        planner, day, {symbol}, [], market_loaded=False, member_cutoff=clock
    )

    def opening():
        return _host_opening_cutoffs(
            planned, state, tmp_path, None, {day}, {day: {symbol}}, {day: clock}
        )

    if late:
        with pytest.raises(BatchError, match="missing opening bar"):
            opening()
    else:
        assert opening() == {(day, symbol): clock.replace(minute=30)}
    assert len(calls) == 1
    assert planner.provenance == [{"provider": "fixture"}]


@pytest.mark.parametrize(
    "case,reads,error",
    [
        ("exact", 1, None),
        ("partial", 2, None),
        ("changed", 2, None),
        ("full", 2, None),
        ("cutoff", 2, None),
        ("missing", 1, "missing future-bar-minute for CFFEX.IF2502"),
        ("late", 1, "missing opening bar for CFFEX.IF2502"),
        ("point", 1, "invalid opening bar for CFFEX.IC2502"),
        ("conflict", 1, "bar_timestamp equal to timestamp"),
        ("interrupted", 1, "execution stream failed"),
        ("fallback", 2, "bar_timestamp equal to timestamp"),
    ],
)
def test_member_opening_uses_only_the_complete_execution_read(
    tmp_path, monkeypatch, case, reads, error
):
    from datetime import timedelta

    from joseph_mini.batch_weight_replay import BatchDayPlanner

    day = date(2025, 1, 2)
    clock = datetime(2025, 1, 2, 9, 35, tzinfo=UTC)
    first, second = "CFFEX.IC2502", "CFFEX.IF2502"
    symbols = {first, second}
    planner = _member_minute_planner(tmp_path, day)
    state = planner.admission_cache
    if case in ("full", "cutoff"):
        # Even the ordinary cache key matches. Reopening must still be independent.
        planner.calendar = (day,)
    streams = []
    closed = []
    openings = {}

    def bar(symbol):
        end = clock
        if symbol == first:
            end -= timedelta(hours=12)
        elif case == "late":
            end += timedelta(minutes=5)
        row = {"day": day, "symbol": symbol, "timestamp": end, "interval": 5}
        if case in ("conflict", "interrupted", "fallback"):
            row["bar_timestamp"] = end - timedelta(minutes=1)
        if case == "point":
            row["_point_observation"] = True
        return end, row

    def read(cap, result, cells):
        streams.append(result)
        try:
            for name in sorted(cell.symbol for cell in cells):
                if case != "missing" or name != second:
                    yield bar(name)
                    if case == "fallback" and len(streams) == 2:
                        pytest.fail("opening stream advanced past the first invalid bar")
            if case == "interrupted":
                raise BatchError("execution stream failed")
        finally:
            closed.append(result)

    def capture(*args, physical_member_demands, **kwargs):
        openings.update((m.symbol, m.cutoff) for m in physical_member_demands)
        raise BatchError("reached member admission")

    if case == "full":
        monkeypatch.setenv("JOSEPH_DAL_FULL_VERIFICATION", "1")
    monkeypatch.setattr(state, "admit_single", lambda *a, **kw: ("fixture", object()))
    monkeypatch.setattr(state, "_admit_raw", capture)
    monkeypatch.setattr(batch, "_merged_events", read)
    monkeypatch.setattr(batch, "_read_provenance", lambda *args: {"provider": "fixture"})
    stamped = [bar(first)] if case == "partial" else []
    with pytest.raises(BatchError, match=error or "reached member admission"):
        execution = BatchDayPlanner.execution_bars(
            planner, day, symbols, stamped, market_loaded=False, member_cutoff=clock
        )
        if case in ("changed", "fallback"):
            planner.config.dal.manifest.sha256 = "b" * 64
        decision = clock + timedelta(minutes=5) if case == "cutoff" else clock
        planner.cost_inputs.admit_day(day, symbols, decision, execution=execution)
    assert len(streams) == reads
    assert closed == streams
    assert planner.provenance == [{"provider": "fixture"}]
    assert openings == (
        {first: clock - timedelta(hours=12, minutes=5), second: clock - timedelta(minutes=5)}
        if error is None
        else {}
    )
