import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from joseph_dal import (
    AdmissionContext,
    AdmittedCandidate,
    AdmittedWindow,
    CoverageCell,
    Window,
    publish_revision,
)
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision
from joseph_dal.verify import admit_receipt_file

from joseph_mini._clock_admission import _admit_incremental_clock
from joseph_mini.batch_admission import AdmissionState, TrackedWindow


@pytest.fixture
def clock_data(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/batch-fixture"))
    from batch_fixture import FixtureProvider, _Rows

    days = (date(2025, 1, 2), date(2025, 1, 3))
    cells = [CoverageCell("spot-bar-minute", day, "IF", 5) for day in days]
    rows = [
        {
            "day": str(day),
            "subject": "IF",
            "timestamp": f"{day}T09:00:00+00:00",
            "known_at": f"{day}T09:00:00+00:00",
            "close": 1.0,
        }
        for day in days
    ]
    publish_revision(
        _Rows(rows),
        cells[0].capability_id,
        Window(start=days[0], end=days[-1]),
        tmp_path / "revision",
        receipt_name="receipt.json",
    )
    revision = admit_receipt_file(tmp_path / "revision", "receipt.json")

    class Provider:
        mutate = staticmethod(lambda row: [row])

        @staticmethod
        def iter_events(revision, capability):
            for cell, stamp, row in FixtureProvider.iter_events(revision, capability):
                for result in Provider.mutate(dict(row)):
                    yield cell, stamp, result

    manifest = {
        "capability_id": "spot-bar-minute",
        "revisions": [
            {
                "root": str(tmp_path / "revision"),
                "record": json.loads(revision.record.to_json()),
                "scope": [
                    {
                        "capability_id": cell.capability_id,
                        "day": cell.day.isoformat(),
                        "symbol": cell.symbol,
                        "interval": cell.interval,
                    }
                    for cell in cells
                ],
            }
        ],
    }
    admitted = PreflightResult(
        (ScopedRevision(revision, frozenset(cells), Provider),), [], manifest
    )
    grid = {cell: {datetime.fromisoformat(row["timestamp"])} for cell, row in zip(cells, rows)}
    return admitted, grid, Provider, revision


def _tracked_window(tmp_path, capability, admitted, cells):
    state = AdmissionState(
        config=SimpleNamespace(
            dal=SimpleNamespace(
                sources={capability: ["fixture"]},
                revisions={},
                replay_manifests={},
                expected_records={},
                providers={},
                corporate_actions=None,
            )
        ),
        providers={},
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        manifests={},
    )
    window = AdmittedWindow(
        capability_id=capability,
        demand=frozenset(cells),
        candidates=(AdmittedCandidate("fixture", admitted, frozenset()),),
        mode="file",
        context=AdmissionContext(corporate_actions=False),
    )
    tracked = TrackedWindow(state, capability, window)
    state.windows[capability] = tracked
    state.window_mode = True
    return tracked


def test_coalesce_scoped_revisions_merges_disjoint_same_revision_and_preserves_distinct_or_overlapping(
    clock_data,
):
    from joseph_mini.batch import _coalesce_scoped_revisions

    _, grid, provider, revision = clock_data
    first, second = sorted(grid, key=lambda cell: cell.day)
    third = CoverageCell(first.capability_id, date(2025, 1, 4), first.symbol, first.interval)
    other_revision, other_provider = object(), object()
    scopes = (
        ScopedRevision(revision, frozenset({first}), provider),
        ScopedRevision(other_revision, frozenset({first}), other_provider),
        ScopedRevision(revision, frozenset({second}), provider),
        ScopedRevision(revision, frozenset({third}), provider),
    )
    result = _coalesce_scoped_revisions(scopes)
    assert len(result) == 2
    assert result[0].revision is revision and result[0].provider is provider
    assert result[0].scope == {first, second, third}
    assert result[1] == scopes[1]
    overlapping = (scopes[0], ScopedRevision(revision, frozenset({first, second}), provider))
    assert len(_coalesce_scoped_revisions(overlapping)) == 2
    with pytest.raises(ValueError, match="duplicate"):
        _admit_incremental_clock(
            first.capability_id,
            PreflightResult(_coalesce_scoped_revisions(overlapping), [], {}),
            grid,
            {"close"},
        )
    distinct_provider = ScopedRevision(revision, frozenset({second}), other_provider)
    assert len(_coalesce_scoped_revisions((scopes[0], distinct_provider))) == 2


def test_window_clock_admission_coalesces_per_day_streams_for_single_revision(
    clock_data, monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from joseph_mini import _clock_admission, batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    admitted, grid, _, _ = clock_data
    capability = next(iter(grid)).capability_id
    window = _tracked_window(tmp_path, capability, admitted, set(grid))
    inputs = batch._WeightInputs({}, {capability: set(grid)}, {}, (), {capability: window}, [])
    strategy = SimpleNamespace(incremental_clock_request=lambda: (grid, {"close"}))
    captured = []
    original = _clock_admission._merged_events

    def merged(capability, result, cells=None):
        captured.append(result.revisions)
        return original(capability, result, cells)

    monkeypatch.setattr(_clock_admission, "_merged_events", merged)
    days = tuple(sorted(cell.day for cell in grid))
    ordered = batch._ordered_weight_days(
        strategy, _WeightDecisionDeclaration(capability, 1), inputs, days, days
    )
    next(ordered)
    assert len(captured) == 1
    assert len(captured[0]) == 1
    assert captured[0][0].scope == frozenset(grid)
    ordered.close()


@pytest.mark.parametrize("settled", [False, True])
def test_clock_window_selects_whole_days_in_order_until_first_gap(settled):
    from joseph_mini import batch
    from joseph_mini.batch_weight_replay import BatchDayPlanner

    clock = "future-bar"
    days = (date(2025, 1, 2), date(2025, 1, 6), date(2025, 1, 7))
    first = {CoverageCell(clock, days[0], product) for product in ("CFFEX.IF", "CFFEX.IH")}
    missing = CoverageCell(clock, days[1], "CFFEX.IF")
    later = CoverageCell(clock, days[2], "CFFEX.IF")
    cells = first | {missing, later}
    grid = {cell: {datetime.fromisoformat(f"{cell.day}T07:00:00+00:00")} for cell in cells}
    requests = []

    def select(requested):
        requests.append(requested)
        if missing in requested:
            raise batch.BatchError("missing January 6")
        return "fixture", PreflightResult((), [], {"revisions": []})

    window = SimpleNamespace(candidates=(), select=select)
    inputs = batch._WeightInputs({}, {clock: cells}, {}, (), {clock: window})
    strategy = SimpleNamespace(incremental_clock_request=lambda: (grid, {"close"}))
    declaration = SimpleNamespace(clock=clock)
    with pytest.raises(batch.BatchError, match="missing January 6"):
        if settled:
            planner = object.__new__(BatchDayPlanner)
            planner.config = SimpleNamespace(verify_clock_grid=True)
            planner.strategy, planner.inputs, planner.declaration = strategy, inputs, declaration
            planner._verified_settled_clock()
        else:
            ordered = batch._ordered_weight_days(strategy, declaration, inputs, days, days)
            assert not requests
            next(ordered)
    assert requests == [first, {missing}]


def test_admits_complete_grid_and_binds_real_revision(clock_data):
    admitted, grid, _, revision = clock_data
    evidence = _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})
    assert evidence.revisions[0][1:3] == (
        revision.record.revision_id,
        revision.record.content_digest,
    )
    assert evidence.revisions[0][3] == frozenset(grid)
    assert len(evidence.grid) == 2


def test_verified_history_matches_visibility_and_bounds(clock_data):
    admitted, grid, _, _ = clock_data
    evidence = _admit_incremental_clock(
        "spot-bar-minute", admitted, grid, {"close"}, keep_history=True
    )
    history = evidence.history
    assert history is not None
    first, last = sorted(grid, key=lambda cell: cell.day)
    left, right = history.window(first.day, last.day)
    cut = next(iter(grid[last]))
    view = history.view(first.capability_id, cut, left, right, last.day)
    assert [row["day"] for row in view.rows(first.capability_id)] == [str(first.day), str(last.day)]
    assert view.rows_after(first.capability_id, next(iter(grid[first]))) == (
        view.rows(first.capability_id)[-1],
    )
    assert view.rows_after(first.capability_id, cut) == ()


def test_ordered_incremental_decisions_keep_strategy_views(clock_data, monkeypatch):
    from types import SimpleNamespace

    from joseph_dal import verify

    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.batch import _ordered_weight_days, _WeightInputs

    admitted, grid, _, _ = clock_data
    monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: True)
    seen = []
    strategy = SimpleNamespace(
        incremental_clock_request=lambda: (grid, {"close"}),
        decide=lambda stamp, view: seen.append(view) or (),
    )
    days = tuple(sorted(cell.day for cell in grid))
    inputs = _WeightInputs({}, {"spot-bar-minute": set(grid)}, {}, ())
    inputs.admitted["spot-bar-minute"] = admitted
    ordered = _ordered_weight_days(
        strategy, _WeightDecisionDeclaration("spot-bar-minute", 1), inputs, days, days, True
    )
    for index, day in enumerate(days):
        assert next(ordered) == next(iter(grid[next(cell for cell in grid if cell.day == day)]))
        decisions, views = next(ordered)
        assert len(decisions) == 1
        assert views[decisions[0].as_of] is seen[index]
        assert [row["day"] for row in seen[index].rows("spot-bar-minute")] == [
            str(d) for d in days[: index + 1]
        ]


def test_optional_late_field_keeps_the_general_visibility_path(clock_data):
    admitted, grid, provider, _ = clock_data
    provider.mutate = staticmethod(
        lambda row: [
            dict(
                row,
                extra=3,
                availability={"close": row["timestamp"], "extra": "2030-01-01T00:00:00Z"},
            )
        ]
    )
    evidence = _admit_incremental_clock(
        "spot-bar-minute", admitted, grid, {"close"}, keep_history=True
    )
    assert evidence.history is None


@pytest.mark.parametrize(
    "mutation",
    [
        lambda row: [row, row],
        lambda row: [],
        lambda row: [dict(row, known_at="2030-01-01T00:00:00Z")],
        lambda row: [dict(row, known_at=None)],
        lambda row: [dict(row, close=None)],
        lambda row: [dict(row, availability={"close": "2030-01-01T00:00:00Z"})],
        lambda row: [dict(row, timestamp="2025-01-01T00:00:00Z")],
        lambda row: [dict(row, subject="other")],
        lambda row: [dict(row, day="2025-01-01")],
    ],
)
def test_rejects_invalid_or_incomplete_rows(clock_data, mutation):
    admitted, grid, provider, _ = clock_data
    provider.mutate = staticmethod(mutation)
    with pytest.raises(ValueError):
        _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


@pytest.mark.parametrize(
    "identity",
    [
        {"instrument": "IF", "symbol": "IF"},
        {"instrument": "IF"},
        {"symbol": "IF"},
    ],
)
def test_admits_canonical_spot_bar_rows_without_subject(clock_data, identity):
    admitted, grid, provider, _ = clock_data

    def to_canonical(row):
        result = {key: value for key, value in row.items() if key != "subject"}
        result.update(
            identity, bar_timestamp=row["timestamp"], open=1.0, high=1.0, low=1.0, volume=10
        )
        return [result]

    provider.mutate = staticmethod(to_canonical)
    evidence = _admit_incremental_clock(
        "spot-bar-minute", admitted, grid, {"close"}, keep_history=True
    )
    assert evidence.grid == frozenset(
        (cell, stamp) for cell, stamps in grid.items() for stamp in stamps
    )
    assert evidence.revisions[0][3] == frozenset(grid)
    assert evidence.history is not None
    assert len(evidence.history.rows) == 2
    last = max(grid, key=lambda cell: cell.day)
    view = evidence.history.view("spot-bar-minute", max(grid[last]), 0, 2, last.day)
    assert [row["day"] for row in view.rows("spot-bar-minute")] == [
        str(cell.day) for cell in sorted(grid, key=lambda cell: cell.day)
    ]


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda row: [dict(row, known_at="2030-01-01T00:00:00Z")], "missing or late"),
        (lambda row: [dict(row, close=None)], "required signal field missing"),
        (
            lambda row: [dict(row, availability={"close": "2030-01-01T00:00:00Z"})],
            "published clock or is late",
        ),
        (
            lambda row: [dict(row, instrument="other", symbol="other")],
            "unexpected or duplicate clock coordinate",
        ),
        (lambda row: [row, row], "unexpected or duplicate clock coordinate"),
        (lambda row: [], "incomplete"),
    ],
)
def test_canonical_clock_rows_keep_grid_and_availability_checks(clock_data, mutation, match):
    admitted, grid, provider, _ = clock_data
    provider.mutate = staticmethod(
        lambda row: mutation(
            {
                key: value
                for key, value in dict(row, instrument="IF", symbol="IF").items()
                if key != "subject"
            }
        )
    )
    with pytest.raises(ValueError, match=match):
        _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


def test_future_bar_minute_uses_product_subject_over_contract_identity(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import _clock_admission

    day = date(2025, 1, 2)
    stamp = datetime.fromisoformat("2025-01-02T09:00:00+00:00")
    capability = "future-bar-minute"
    cell = CoverageCell(capability, day, "AU", 5)
    record = SimpleNamespace(source="fixture", revision_id="rev-1", content_digest="digest")
    revision = SimpleNamespace(record=record)
    item = SimpleNamespace(revision=revision, scope=frozenset({cell}), provider=SimpleNamespace())
    admitted = PreflightResult((item,), [], {"revisions": []})
    row = {
        "day": str(day),
        "subject": "AU",
        "instrument": "AU2506",
        "symbol": "AU2506",
        "timestamp": stamp.isoformat(),
        "known_at": stamp.isoformat(),
        "close": 1.0,
    }
    monkeypatch.setattr(
        _clock_admission, "_merged_events", lambda *a, **k: ((s, r) for s, r in [(stamp, row)])
    )
    evidence = _admit_incremental_clock(capability, admitted, {cell: {stamp}}, {"close"})
    assert evidence.grid == frozenset({(cell, stamp)})
    assert evidence.revisions[0][3] == frozenset({cell})


@pytest.mark.parametrize(
    "fields",
    [
        {"symbol": "IF", "instrument": "RB"},
        {"subject": "", "symbol": "IF", "instrument": "RB"},
        {"subject": None, "symbol": "IF"},
        {"symbol": "IF", "instrument": "RB2506"},
    ],
)
def test_canonical_fallback_prefers_symbol_without_agreement_check(clock_data, fields):
    admitted, grid, provider, _ = clock_data

    def mutate(row):
        clean = {k: v for k, v in row.items() if k != "subject"}
        return [dict(clean, **fields)]

    provider.mutate = staticmethod(mutate)
    evidence = _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})
    assert evidence.revisions[0][3] == frozenset(grid)


@pytest.mark.parametrize(
    "fields", [{"symbol": None, "instrument": "IF"}, {"symbol": "", "instrument": "IF"}]
)
def test_canonical_fallback_uses_instrument_when_symbol_unusable(clock_data, fields):
    admitted, grid, provider, _ = clock_data

    def mutate(row):
        clean = {k: v for k, v in row.items() if k != "subject"}
        return [dict(clean, **fields)]

    provider.mutate = staticmethod(mutate)
    _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


def test_symbol_fallback_still_enforces_grid_membership(clock_data):
    admitted, grid, provider, _ = clock_data
    provider.mutate = staticmethod(
        lambda row: [
            {k: v for k, v in dict(row, symbol="RB", instrument="IF").items() if k != "subject"}
        ]
    )
    with pytest.raises(ValueError, match="unexpected or duplicate clock coordinate"):
        _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"subject": None},
        {"subject": ""},
        {"subject": 123},
        {"instrument": "", "symbol": ""},
        {"instrument": None},
    ],
)
def test_canonical_clock_row_without_identity_keeps_subject_error(clock_data, fields):
    admitted, grid, provider, _ = clock_data

    def strip_identity(row):
        clean = {k: v for k, v in row.items() if k != "subject"}
        return [dict(clean, **fields)]

    provider.mutate = staticmethod(strip_identity)
    with pytest.raises(ValueError, match="clock row requires a cell subject"):
        _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


def test_ordered_weight_days_skips_clock_scan_when_disabled(clock_data, monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import _clock_admission, batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    admitted, grid, _, _ = clock_data
    capability = "spot-bar-minute"
    inputs = batch._WeightInputs({capability: admitted}, {capability: set(grid)}, {}, (), {}, [])
    seen = []
    strategy = SimpleNamespace(
        incremental_clock_request=lambda: (grid, {"close"}),
        decide=lambda stamp, view: seen.append(view) or (),
    )
    monkeypatch.setattr(
        _clock_admission,
        "_admit_incremental_clock",
        lambda *a, **k: pytest.fail("clock scan must be skipped when verify_clock_grid=False"),
    )
    days = tuple(sorted(cell.day for cell in grid))
    values = list(
        batch._ordered_weight_days(
            strategy,
            _WeightDecisionDeclaration(capability, 1),
            inputs,
            days,
            days,
            True,
            verify_clock_grid=False,
        )
    )
    assert len(values) == 2 * len(days)
    assert len(seen) == len(days)


def test_rejects_overlapping_revision_coordinates(clock_data):
    admitted, grid, _, _ = clock_data
    overlapping = PreflightResult(admitted.revisions * 2, [], {})
    with pytest.raises(ValueError, match="duplicate"):
        _admit_incremental_clock("spot-bar-minute", overlapping, grid, {"close"})


def test_admits_proven_empty_prefix_and_ignores_other_revision_cells(clock_data):
    admitted, grid, provider, revision = clock_data
    first, _ = sorted(grid, key=lambda cell: cell.day)
    outside = CoverageCell(first.capability_id, date(2024, 12, 31), first.symbol, first.interval)
    provider.covered_empty = staticmethod(
        lambda actual: frozenset({first, outside}) if actual is revision else frozenset()
    )
    provider.mutate = staticmethod(lambda row: [] if row["day"] == str(first.day) else [row])
    evidence = _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})
    assert evidence.revisions[0][3] == frozenset(grid)


def test_admits_wholly_proven_empty_clock(clock_data):
    admitted, grid, provider, _ = clock_data
    provider.covered_empty = staticmethod(lambda revision: frozenset(grid))
    provider.mutate = staticmethod(lambda row: [])
    _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


def test_rejects_empty_proof_for_populated_cell(clock_data):
    admitted, grid, provider, _ = clock_data
    first = min(grid, key=lambda cell: cell.day)
    provider.covered_empty = staticmethod(lambda revision: frozenset({first}))
    with pytest.raises(ValueError, match="contains an event"):
        _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


def test_rejects_empty_proof_after_first_observed_session(clock_data):
    admitted, grid, provider, _ = clock_data
    last = max(grid, key=lambda cell: cell.day)
    provider.covered_empty = staticmethod(lambda revision: frozenset({last}))
    provider.mutate = staticmethod(lambda row: [] if row["day"] == str(last.day) else [row])
    with pytest.raises(ValueError, match="initial prefix"):
        _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


def test_rejects_missing_slot_after_proven_empty_prefix(clock_data):
    from datetime import timedelta

    admitted, grid, provider, _ = clock_data
    first, second = sorted(grid, key=lambda cell: cell.day)
    provider.covered_empty = staticmethod(lambda revision: frozenset({first}))
    provider.mutate = staticmethod(lambda row: [] if row["day"] == str(first.day) else [row])
    grid[second].add(next(iter(grid[second])) + timedelta(minutes=5))
    with pytest.raises(ValueError, match="incomplete"):
        _admit_incremental_clock("spot-bar-minute", admitted, grid, {"close"})


def _window_clock_fixture(clock_data, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from joseph_dal import verify

    from joseph_mini import batch

    admitted, grid, provider, _ = clock_data
    capability = "spot-bar-minute"
    monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: True)
    window = _tracked_window(tmp_path, capability, admitted, set(grid))
    inputs = batch._WeightInputs({}, {capability: set(grid)}, {}, (), {capability: window}, [])
    seen = []
    strategy = SimpleNamespace(
        incremental_clock_request=lambda: (grid, {"close"}),
        decide=lambda stamp, view: seen.append(view) or (),
    )
    return inputs, strategy, grid, provider, seen


def test_ordered_weight_days_uses_window_history_and_records_clock_provenance_once_per_day(
    clock_data, monkeypatch, tmp_path
):
    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    inputs, strategy, grid, _, seen = _window_clock_fixture(clock_data, monkeypatch, tmp_path)
    calls = []
    original = batch._weight_events

    def events(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(batch, "_weight_events", events)
    days = tuple(sorted(cell.day for cell in grid))
    ordered = batch._ordered_weight_days(
        strategy, _WeightDecisionDeclaration("spot-bar-minute", 1), inputs, days, days, True
    )
    for index, day in enumerate(days):
        assert next(ordered) == next(iter(grid[next(cell for cell in grid if cell.day == day)]))
        decisions, views = next(ordered)
        assert len(decisions) == 1
        assert views[decisions[0].as_of] is seen[index]
        assert [row["day"] for row in seen[index].rows("spot-bar-minute")] == [
            str(d) for d in days[: index + 1]
        ]
    assert not calls
    assert len(inputs.provenance) == 2
    receipts = []
    for day, item in zip(days, inputs.provenance):
        assert item["capability"] == "spot-bar-minute"
        assert item["revisions"][0]["scope"] == [
            {"capability_id": "spot-bar-minute", "day": str(day), "symbol": "IF", "interval": 5}
        ]
        receipts.append(item["revisions"][0]["receipt"])
    from joseph_mini.batch_results import _WindowReceipt

    assert isinstance(receipts[0], _WindowReceipt)
    assert receipts[0] is receipts[1]


def test_ordered_weight_days_window_fallback_does_not_duplicate_provenance(
    clock_data, monkeypatch, tmp_path
):
    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    inputs, strategy, grid, provider, seen = _window_clock_fixture(
        clock_data, monkeypatch, tmp_path
    )
    provider.mutate = staticmethod(
        lambda row: [
            dict(
                row,
                extra=3,
                availability={"close": row["timestamp"], "extra": "2030-01-01T00:00:00Z"},
            )
        ]
    )
    calls = []
    original = batch._weight_events

    def events(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(batch, "_weight_events", events)
    days = tuple(sorted(cell.day for cell in grid))
    values = list(
        batch._ordered_weight_days(
            strategy, _WeightDecisionDeclaration("spot-bar-minute", 1), inputs, days, days, True
        )
    )
    assert len(values) == 4 and len(seen) == 2
    assert len(calls) == 4
    assert len(inputs.provenance) == 5


def test_ordered_weight_days_multi_capability_window_stays_on_parsed_window(
    clock_data, monkeypatch, tmp_path
):
    from joseph_mini import _clock_admission, batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    inputs, strategy, grid, _, _ = _window_clock_fixture(clock_data, monkeypatch, tmp_path)
    inputs.strategy_cells["other"] = set()
    inputs.admitted["other"] = PreflightResult((), [], {})
    observed = []
    original = _clock_admission._admit_incremental_clock

    def admit(*args, **kwargs):
        observed.append(kwargs["keep_history"])
        return original(*args, **kwargs)

    monkeypatch.setattr(_clock_admission, "_admit_incremental_clock", admit)
    days = tuple(sorted(cell.day for cell in grid))
    list(
        batch._ordered_weight_days(
            strategy, _WeightDecisionDeclaration("spot-bar-minute", 1), inputs, days, days
        )
    )
    assert observed == [False]


@pytest.mark.parametrize("keep_history", [False, True])
@pytest.mark.parametrize("availability", [None, {}, {"close": None}])
def test_required_field_needs_explicit_clock_when_availability_present(
    clock_data, keep_history, availability
):
    admitted, grid, provider, _ = clock_data
    provider.mutate = staticmethod(lambda row: [dict(row, availability=availability)])
    with pytest.raises(ValueError, match="required signal field"):
        _admit_incremental_clock(
            "spot-bar-minute", admitted, grid, {"close"}, keep_history=keep_history
        )


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("keep_history", [False, True])
def test_ordered_null_availability_fails_required_incremental_or_hides_values(
    clock_data, monkeypatch, incremental, keep_history
):
    from types import SimpleNamespace

    from joseph_dal import verify

    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.batch import BatchError, _ordered_weight_days, _WeightInputs

    admitted, grid, provider, _ = clock_data
    provider.mutate = staticmethod(lambda row: [dict(row, availability=None)])
    monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: keep_history)
    seen = []
    strategy = SimpleNamespace(decide=lambda stamp, view: seen.append(view) or ())
    if incremental:
        strategy.incremental_clock_request = lambda: (grid, {"close"})
    days = tuple(sorted(cell.day for cell in grid))
    inputs = _WeightInputs({"spot-bar-minute": admitted}, {"spot-bar-minute": set(grid)}, {}, ())
    ordered = _ordered_weight_days(
        strategy, _WeightDecisionDeclaration("spot-bar-minute", 1), inputs, days, days
    )
    if incremental:
        with pytest.raises(BatchError, match="required signal field"):
            list(ordered)
    else:
        list(ordered)
        assert all("close" not in row for view in seen for row in view.rows("spot-bar-minute"))


@pytest.mark.parametrize("keep_history", [False, True])
def test_subject_identity_survives_decision_view(clock_data, monkeypatch, keep_history):
    from types import SimpleNamespace

    from joseph_dal import verify

    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.batch import _ordered_weight_days, _WeightInputs

    admitted, grid, provider, _ = clock_data
    provider.mutate = staticmethod(
        lambda row: [dict(row, availability={"close": row["timestamp"]})]
    )
    monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: keep_history)
    seen = []
    strategy = SimpleNamespace(
        incremental_clock_request=lambda: (grid, {"close"}),
        decide=lambda stamp, view: seen.append(view) or (),
    )
    days = tuple(sorted(cell.day for cell in grid))
    inputs = _WeightInputs({"spot-bar-minute": admitted}, {"spot-bar-minute": set(grid)}, {}, ())
    list(
        _ordered_weight_days(
            strategy, _WeightDecisionDeclaration("spot-bar-minute", 1), inputs, days, days
        )
    )
    assert all(row["subject"] == "IF" for view in seen for row in view.rows("spot-bar-minute"))


@pytest.mark.parametrize("incremental", [False, True])
def test_mismatched_unclocked_subject_cannot_reach_strategy(clock_data, monkeypatch, incremental):
    from types import SimpleNamespace

    from joseph_dal import verify

    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.batch import _ordered_weight_days, _WeightInputs

    admitted, grid, provider, _ = clock_data
    provider.mutate = staticmethod(
        lambda row: [dict(row, subject="IH", availability={"close": row["timestamp"]})]
    )
    monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: True)
    seen = []
    strategy = SimpleNamespace(decide=lambda stamp, view: seen.append(view) or ())
    if incremental:
        strategy.incremental_clock_request = lambda: (grid, {"close"})
    days = tuple(sorted(cell.day for cell in grid))
    inputs = _WeightInputs({"spot-bar-minute": admitted}, {"spot-bar-minute": set(grid)}, {}, ())
    with pytest.raises(ValueError):
        list(
            _ordered_weight_days(
                strategy, _WeightDecisionDeclaration("spot-bar-minute", 1), inputs, days, days
            )
        )
    assert not seen


def test_native_common_clock_calls_shared_decision_once_at_admitted_tick(monkeypatch):
    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.futures_host import FuturesHost
    from joseph_mini.weight_types import WeightDecision

    day = date(2025, 1, 2)
    stamp = datetime.fromisoformat("2025-01-02T09:00:00+00:00")
    clock = "future-bar"
    cells = {CoverageCell(clock, day, "SHFE.ag"), CoverageCell(clock, day, "SHFE.au")}
    rows = [
        {
            "day": str(day),
            "subject": cell.symbol,
            "timestamp": stamp.isoformat(),
            "known_at": stamp.isoformat(),
        }
        for cell in cells
    ]
    monkeypatch.setattr(batch, "_weight_events", lambda *a, **k: iter((stamp, row) for row in rows))
    seen = []
    monkeypatch.setattr(
        batch, "_weight_decisions", lambda *args: seen.append(args[7]) or WeightDecision(stamp, ())
    )
    strategy = object.__new__(FuturesHost)
    monkeypatch.setattr(strategy, "incremental_clock_request", lambda: None)
    inputs = batch._WeightInputs({}, {clock: cells}, {}, ())
    ordered = batch._ordered_weight_days(
        strategy, _WeightDecisionDeclaration(clock, 0), inputs, (day,), (day,)
    )
    assert next(ordered) == stamp
    decisions, _ = next(ordered)
    assert len(decisions) == 1
    assert seen == [clock]


def test_bare_weight_evidence_uses_same_decision_view(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    day = date(2025, 1, 3)
    stamp = datetime.fromisoformat("2025-01-03T09:00:00+00:00")
    seen = []
    strategy = SimpleNamespace(
        decide=lambda as_of, view: seen.append(view) or (("SHFE.ag", 0.2),),
        selection_evidence=lambda as_of, view: {"same_view": view is seen[0]},
    )
    inputs = batch._WeightInputs({}, {"future-bar": set()}, {}, ())
    monkeypatch.setattr(batch, "_weight_events", lambda *args: (row for row in ()))
    batch._weight_decisions(
        strategy, _WeightDecisionDeclaration("future-bar", 0), inputs, day, (day,), stamp, {}
    )
    assert inputs.selector_evidence[stamp] == {"same_view": True}


def test_native_decision_tick_uses_known_at_not_earlier_market_close(monkeypatch):
    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.futures_host import FuturesHost
    from joseph_mini.weight_types import WeightDecision

    day = date(2025, 1, 2)
    stamp = datetime.fromisoformat("2025-01-02T09:00:00+00:00")
    close = datetime.fromisoformat("2025-01-02T07:00:00+00:00")
    clock = "future-bar"
    cells = {CoverageCell(clock, day, "SHFE.ag")}
    row = {
        "day": str(day),
        "subject": "SHFE.ag",
        "timestamp": close.isoformat(),
        "known_at": stamp.isoformat(),
    }
    monkeypatch.setattr(batch, "_weight_events", lambda *args: ((stamp, row) for _ in range(1)))
    monkeypatch.setattr(batch, "_weight_decisions", lambda *args: WeightDecision(stamp, ()))
    strategy = object.__new__(FuturesHost)
    monkeypatch.setattr(strategy, "incremental_clock_request", lambda: None)
    inputs = batch._WeightInputs({}, {clock: cells}, {}, ())
    ordered = batch._ordered_weight_days(
        strategy, _WeightDecisionDeclaration(clock, 0), inputs, (day,), (day,)
    )
    assert next(ordered) == stamp
    assert len(next(ordered)[0]) == 1


def test_incremental_bare_weight_evidence_uses_same_view(clock_data, monkeypatch):
    from types import SimpleNamespace

    from joseph_dal import verify

    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.batch import _ordered_weight_days, _WeightInputs

    admitted, grid, _, _ = clock_data
    monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: True)
    seen = []
    strategy = SimpleNamespace(
        incremental_clock_request=lambda: (grid, {"close"}),
        decide=lambda stamp, view: seen.append(view) or (),
        selection_evidence=lambda stamp, view: {"same_view": view is seen[-1]},
    )
    inputs = _WeightInputs({"spot-bar-minute": admitted}, {"spot-bar-minute": set(grid)}, {}, ())
    days = tuple(sorted(cell.day for cell in grid))
    list(
        _ordered_weight_days(
            strategy, _WeightDecisionDeclaration("spot-bar-minute", 1), inputs, days, days
        )
    )
    assert len(inputs.selector_evidence) == len(days)
    assert all(item["same_view"] for item in inputs.selector_evidence.values())


def test_bare_weight_evidence_cannot_mutate_strategy(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    day = date(2025, 1, 3)
    stamp = datetime.fromisoformat("2025-01-03T09:00:00+00:00")
    strategy = SimpleNamespace(counter=0, decide=lambda as_of, view: ())

    def evidence(as_of, view):
        strategy.counter += 1
        return {}

    strategy.selection_evidence = evidence
    inputs = batch._WeightInputs({}, {"future-bar": set()}, {}, ())
    monkeypatch.setattr(batch, "_weight_events", lambda *args: (row for row in ()))
    with pytest.raises(ValueError, match="mutat"):
        batch._weight_decisions(
            strategy, _WeightDecisionDeclaration("future-bar", 0), inputs, day, (day,), stamp, {}
        )
    assert strategy.counter == 0


@pytest.mark.parametrize("field", ["timestamp", "known_at"])
def test_native_clock_rejects_late_fields_before_decision(monkeypatch, field):
    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.futures_host import FuturesHost

    day = date(2025, 1, 2)
    stamp = datetime.fromisoformat("2025-01-02T09:00:00+00:00")
    clock = "future-bar"
    cells = {CoverageCell(clock, day, "SHFE.ag")}
    row = {
        "day": str(day),
        "subject": "SHFE.ag",
        "timestamp": stamp.isoformat(),
        "known_at": stamp.isoformat(),
    }
    row[field] = "2025-01-02T10:00:00+00:00"
    monkeypatch.setattr(batch, "_weight_events", lambda *args: ((stamp, row) for _ in range(1)))
    called = []
    monkeypatch.setattr(batch, "_weight_decisions", lambda *args: called.append(True))
    strategy = object.__new__(FuturesHost)
    monkeypatch.setattr(strategy, "incremental_clock_request", lambda: None)
    inputs = batch._WeightInputs({}, {clock: cells}, {}, ())
    ordered = batch._ordered_weight_days(
        strategy, _WeightDecisionDeclaration(clock, 0), inputs, (day,), (day,)
    )
    assert next(ordered) == stamp
    with pytest.raises(batch.BatchError, match="invalid admitted clock"):
        next(ordered)
    assert called == []


def test_optional_bare_evidence_preserves_decision_and_order(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration

    day = date(2025, 1, 3)
    stamp = datetime.fromisoformat("2025-01-03T09:00:00+00:00")
    weights = (("SHFE.ag", 0.2), ("SHFE.au", 0.3))
    no_hook = SimpleNamespace(decide=lambda as_of, view: weights)
    with_hook = SimpleNamespace(
        decide=lambda as_of, view: weights,
        selection_evidence=lambda as_of, view: {"verified": True},
    )
    monkeypatch.setattr(batch, "_weight_events", lambda *args: (row for row in ()))
    result = []
    for strategy in (no_hook, with_hook):
        inputs = batch._WeightInputs({}, {"future-bar": set()}, {}, ())
        result.append(
            batch._weight_decisions(
                strategy,
                _WeightDecisionDeclaration("future-bar", 0),
                inputs,
                day,
                (day,),
                stamp,
                {},
            )
        )
    assert result[0] == result[1]
    assert result[1].weights == weights


@pytest.mark.parametrize(
    "case",
    ["match", "owner", "context", "purpose", "pin", "source", "full", "ordinary", "memory", "gap"],
)
def test_planned_clock_window_scopes_only_matching_daily_cutoffs(
    clock_data, tmp_path, monkeypatch, case
):
    import joseph_dal
    from joseph_dal import verify
    from joseph_dal.preflight import GapError

    from joseph_mini.batch_config import DalConfig, ManifestConfig
    from joseph_mini.batch_weight_replay import SelectorPrepareError, _prepare_clock_cutoffs

    # Older DAL releases must continue to admit each day independently.
    reuse = hasattr(verify, "verification_settings") and case in {"match", "gap"}
    monkeypatch.setenv("JOSEPH_DAL_PERSONAL_RESEARCH", "1")
    monkeypatch.setenv("JOSEPH_DAL_FULL_VERIFICATION", "0")
    admitted, grid, _, _ = clock_data
    first, last = sorted(grid, key=lambda cell: cell.day)
    clock = first.capability_id
    days = (first.day, last.day)
    dal = DalConfig.model_construct(
        sources={clock: ["fixture"]},
        manifest=ManifestConfig(path=tmp_path / "bundle", sha256="a" * 64),
        research_futures_catalog=True,
    )
    state = AdmissionState(SimpleNamespace(dal=dal), {}, tmp_path, None, {})
    strategy = SimpleNamespace(sessions=days)
    instance = SimpleNamespace(
        strategy=strategy,
        declaration=SimpleNamespace(clock=clock),
        strategy_cells={clock: set(grid)},
        daily_clock=False,
        settings=SimpleNamespace(timing="next_open"),
        security=None,
    )
    requests = []

    def admit(request):
        cells = frozenset(request.demands[clock])
        requests.append(cells)
        if missing := cells - grid.keys():
            raise GapError(missing)
        window = AdmittedWindow(
            clock,
            cells,
            (AdmittedCandidate("fixture", admitted),),
            "memory" if case == "memory" and len(requests) == 1 else "revision",
            context=request.context,
        )
        return SimpleNamespace(windows={clock: window}, window=lambda cap: window)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", admit)
    state.admit_cached(
        clock,
        grid,
        work_dir=tmp_path,
        context=state.bar_context(grid, days),
        strategy_clock=None if case == "purpose" else ("plan", id(strategy)),
    )
    if case == "owner":
        instance.strategy = SimpleNamespace(sessions=days)
    if case == "context":
        strategy.warmup_dates = (date(2024, 12, 31),)
    if case == "pin":
        dal.manifest = ManifestConfig(path=tmp_path / "other", sha256="b" * 64)
    if case == "source":
        dal.sources[clock].insert(0, "other")
    if case == "full":
        monkeypatch.setenv("JOSEPH_DAL_FULL_VERIFICATION", "1")
    if case == "ordinary":
        monkeypatch.setenv("JOSEPH_DAL_PERSONAL_RESEARCH", "0")
    if reuse:
        from joseph_mini import batch

        read = batch._merged_events

        def first_only(capability, result, cells):
            assert result.revisions[0].scope == cells
            yield from read(capability, result, cells)
            pytest.fail("cutoff read past the first clock event")

        monkeypatch.setattr(batch, "_merged_events", first_only)
    if case == "gap":
        missing = CoverageCell(clock, last.day, "missing", 5)
        instance.strategy_cells[clock].add(missing)
        with pytest.raises(SelectorPrepareError, match=f"missing on {last.day}"):
            _prepare_clock_cutoffs([instance], state, work_dir=tmp_path, cache=None)
        assert requests == [set(grid), *([] if reuse else [{first}]), {last, missing}]
        return

    cutoffs = _prepare_clock_cutoffs([instance], state, work_dir=tmp_path, cache=None)
    assert cutoffs == {0: {cell.day: min(stamps) for cell, stamps in grid.items()}}
    assert requests == ([set(grid)] if reuse else [set(grid), {first}, {last}])
    assert len(state.admitted_results) == len(requests)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("complete", None),
        ("duplicate", "duplicate"),
        ("unlisted", "unexpected"),
        ("wrong-product", "identity"),
        ("wrong-subject", "unexpected"),
        ("wrong-day", "unexpected"),
        ("missing-contract", "incomplete"),
        ("missing-clock", "incomplete"),
        ("empty", "empty clock"),
        ("late", "late"),
        ("late-symbol", "late"),
        ("late-field", "late"),
        ("ordinary", "duplicate"),
        ("minute", "duplicate"),
    ],
)
def test_bound_daily_product_clock(monkeypatch, case, error):
    from joseph_mini import _clock_admission

    day = date(2025, 1, 2)
    stamp = datetime.fromisoformat("2025-01-02T07:00:00+00:00")
    minute = case == "minute"
    capability = "future-bar-minute" if minute else "future-bar"
    product = "CFFEX.IF"
    cell = CoverageCell(capability, day, product, 5 if minute else None)
    contracts = ("CFFEX.IF2502", "CFFEX.IF2503")
    physical = frozenset(
        CoverageCell(capability, day, symbol, cell.interval) for symbol in contracts
    )
    record = SimpleNamespace(source="fixture", revision_id="rev", content_digest="digest")
    provider = SimpleNamespace()
    revision = ScopedRevision(SimpleNamespace(record=record), frozenset({cell}), provider)
    admitted = PreflightResult((revision,), [], {"revisions": []})
    grid = {cell: {stamp}}
    rows = [
        {
            "day": day,
            "subject": product,
            "product": product,
            "symbol": symbol,
            "timestamp": stamp,
            "known_at": stamp,
            "close": 1.0,
        }
        for symbol in contracts
    ]
    late = "2025-01-02T08:00:00Z"
    if case == "duplicate":
        rows.append(dict(rows[0], close=2.0))
    elif case == "missing-contract":
        rows.pop()
    elif case == "missing-clock":
        grid[cell].add(datetime.fromisoformat(late))
    elif case == "empty":
        provider.covered_empty = lambda revision: frozenset({cell})
        rows.clear()
    else:
        rows[-1].update(
            {
                "unlisted": {"symbol": "CFFEX.IF2506"},
                "wrong-product": {"product": "CFFEX.IH"},
                "wrong-subject": {"subject": "CFFEX.IH"},
                "wrong-day": {"day": "2025-01-03"},
                "late": {"known_at": late},
                "late-symbol": {"field_known_at": {"symbol": late}},
                "late-field": {"field_known_at": {"close": late}},
            }.get(case, {})
        )
    monkeypatch.setattr(
        _clock_admission, "_merged_events", lambda *args: ((stamp, row) for row in rows)
    )

    def scan():
        return _admit_incremental_clock(
            capability,
            admitted,
            grid,
            {"close"},
            keep_history=True,
            daily_members={} if case == "ordinary" else {cell: physical},
        )

    if error:
        with pytest.raises(ValueError, match=error):
            scan()
        return
    proof = scan()
    assert proof.grid == {(cell, stamp)}
    assert proof.history.timestamps == (stamp, stamp)
    view = proof.history.view(capability, stamp, 0, 2, day)
    assert [row["symbol"] for row in view.rows(capability)] == list(contracts)
