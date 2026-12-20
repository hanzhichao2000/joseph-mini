from datetime import date, datetime
from pathlib import Path

import pytest
from joseph_dal import CoverageCell, Window, publish_revision
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision
from joseph_dal.verify import admit_receipt_file

from joseph_mini._clock_admission import _admit_incremental_clock


def test_research_clock_is_verified_before_strategy_decision(monkeypatch):
    from types import SimpleNamespace

    from joseph_mini import batch
    from joseph_mini.as_of import _WeightDecisionDeclaration
    from joseph_mini.weights import WeightDecision

    day = date(2022, 3, 4)
    next_day = date(2022, 3, 7)
    stamp = datetime.fromisoformat("2022-03-04T10:00:00+00:00")
    clock = "research-decision-clock"
    cell = CoverageCell(clock, day, None)
    row = {
        "day": str(day),
        "subject": None,
        "timestamp": stamp.isoformat(),
        "known_at": stamp.isoformat(),
        "next_trading_day": str(next_day),
        "is_decision_day": True,
    }
    seen = []
    monkeypatch.setattr(batch, "_weight_events", lambda *a, **k: (item for item in ((stamp, row),)))
    monkeypatch.setattr(
        batch,
        "_weight_decisions",
        lambda *args: seen.append(args[7]) or WeightDecision(stamp, ()),
    )
    inputs = batch._WeightInputs({}, {clock: {cell}}, {}, ())
    ordered = batch._ordered_weight_days(
        SimpleNamespace(), _WeightDecisionDeclaration(clock, 0), inputs, (day,), (day, next_day)
    )
    assert next(ordered) == stamp
    decisions, _ = next(ordered)
    assert len(decisions) == 1
    assert seen == [clock]


@pytest.fixture
def clock_data(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/batch-fixture"))
    from batch_fixture import FixtureProvider, _Rows

    days = (date(2025, 1, 2), date(2025, 1, 3))
    cells = [CoverageCell("index-bars-5m", day, "IF") for day in days]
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

    admitted = PreflightResult((ScopedRevision(revision, frozenset(cells), Provider),), [], {})
    grid = {cell: {datetime.fromisoformat(row["timestamp"])} for cell, row in zip(cells, rows)}
    return admitted, grid, Provider, revision


def test_coalesce_scoped_revisions_merges_disjoint_same_revision_and_preserves_distinct_or_overlapping(
    clock_data,
):
    from joseph_mini.batch import _coalesce_scoped_revisions

    _, grid, provider, revision = clock_data
    first, second = sorted(grid, key=lambda cell: cell.day)
    third = CoverageCell(first.capability_id, date(2025, 1, 4), first.symbol)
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
    monkeypatch.setattr(batch, "select_preflight", lambda *args, **kwargs: ("fixture", admitted))
    window = batch._WindowAdmission(
        capability, grid, ["fixture"], {}, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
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


def test_admits_complete_grid_and_binds_real_revision(clock_data):
    admitted, grid, _, revision = clock_data
    evidence = _admit_incremental_clock("index-bars-5m", admitted, grid, {"close"})
    assert evidence.revisions[0][1:3] == (
        revision.record.revision_id,
        revision.record.content_digest,
    )
    assert evidence.revisions[0][3] == frozenset(grid)
    assert len(evidence.grid) == 2


def test_verified_history_matches_visibility_and_bounds(clock_data):
    admitted, grid, _, _ = clock_data
    evidence = _admit_incremental_clock(
        "index-bars-5m", admitted, grid, {"close"}, keep_history=True
    )
    history = evidence.history
    assert history is not None
    first, last = sorted(grid, key=lambda cell: cell.day)
    left, right = history.window(first.day, last.day)
    cut = next(iter(grid[last]))
    view = history.view(first.capability_id, cut, left, right)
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
    inputs = _WeightInputs({}, {"index-bars-5m": set(grid)}, {}, ())
    inputs.admitted["index-bars-5m"] = admitted
    ordered = _ordered_weight_days(
        strategy, _WeightDecisionDeclaration("index-bars-5m", 1), inputs, days, days, True
    )
    for index, day in enumerate(days):
        assert next(ordered) == next(iter(grid[next(cell for cell in grid if cell.day == day)]))
        decisions, views = next(ordered)
        assert len(decisions) == 1
        assert views[decisions[0].as_of] is seen[index]
        assert [row["day"] for row in seen[index].rows("index-bars-5m")] == [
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
        "index-bars-5m", admitted, grid, {"close"}, keep_history=True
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
        _admit_incremental_clock("index-bars-5m", admitted, grid, {"close"})


def test_rejects_overlapping_revision_coordinates(clock_data):
    admitted, grid, _, _ = clock_data
    overlapping = PreflightResult(admitted.revisions * 2, [], {})
    with pytest.raises(ValueError, match="duplicate"):
        _admit_incremental_clock("index-bars-5m", overlapping, grid, {"close"})


def test_admits_proven_empty_prefix_and_ignores_other_revision_cells(clock_data):
    admitted, grid, provider, revision = clock_data
    first, _ = sorted(grid, key=lambda cell: cell.day)
    outside = CoverageCell(first.capability_id, date(2024, 12, 31), first.symbol)
    provider.covered_empty = staticmethod(
        lambda actual: frozenset({first, outside}) if actual is revision else frozenset()
    )
    provider.mutate = staticmethod(lambda row: [] if row["day"] == str(first.day) else [row])
    evidence = _admit_incremental_clock("index-bars-5m", admitted, grid, {"close"})
    assert evidence.revisions[0][3] == frozenset(grid)


def test_admits_wholly_proven_empty_clock(clock_data):
    admitted, grid, provider, _ = clock_data
    provider.covered_empty = staticmethod(lambda revision: frozenset(grid))
    provider.mutate = staticmethod(lambda row: [])
    _admit_incremental_clock("index-bars-5m", admitted, grid, {"close"})


def test_rejects_empty_proof_for_populated_cell(clock_data):
    admitted, grid, provider, _ = clock_data
    first = min(grid, key=lambda cell: cell.day)
    provider.covered_empty = staticmethod(lambda revision: frozenset({first}))
    with pytest.raises(ValueError, match="contains an event"):
        _admit_incremental_clock("index-bars-5m", admitted, grid, {"close"})


def test_rejects_empty_proof_after_first_observed_session(clock_data):
    admitted, grid, provider, _ = clock_data
    last = max(grid, key=lambda cell: cell.day)
    provider.covered_empty = staticmethod(lambda revision: frozenset({last}))
    provider.mutate = staticmethod(lambda row: [] if row["day"] == str(last.day) else [row])
    with pytest.raises(ValueError, match="initial prefix"):
        _admit_incremental_clock("index-bars-5m", admitted, grid, {"close"})


def test_rejects_missing_slot_after_proven_empty_prefix(clock_data):
    from datetime import timedelta

    admitted, grid, provider, _ = clock_data
    first, second = sorted(grid, key=lambda cell: cell.day)
    provider.covered_empty = staticmethod(lambda revision: frozenset({first}))
    provider.mutate = staticmethod(lambda row: [] if row["day"] == str(first.day) else [row])
    grid[second].add(next(iter(grid[second])) + timedelta(minutes=5))
    with pytest.raises(ValueError, match="incomplete"):
        _admit_incremental_clock("index-bars-5m", admitted, grid, {"close"})


def _window_clock_fixture(clock_data, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from joseph_dal import verify

    from joseph_mini import batch

    admitted, grid, provider, _ = clock_data
    capability = "index-bars-5m"
    monkeypatch.setattr(batch, "select_preflight", lambda *args, **kwargs: ("fixture", admitted))
    monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: True)
    window = batch._WindowAdmission(
        capability, grid, ["fixture"], {}, work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
    )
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
        strategy, _WeightDecisionDeclaration("index-bars-5m", 1), inputs, days, days, True
    )
    for index, day in enumerate(days):
        assert next(ordered) == next(iter(grid[next(cell for cell in grid if cell.day == day)]))
        decisions, views = next(ordered)
        assert len(decisions) == 1
        assert views[decisions[0].as_of] is seen[index]
        assert [row["day"] for row in seen[index].rows("index-bars-5m")] == [
            str(d) for d in days[: index + 1]
        ]
    assert not calls
    assert len(inputs.provenance) == 2
    receipts = []
    for day, item in zip(days, inputs.provenance):
        assert item["capability"] == "index-bars-5m"
        assert item["revisions"][0]["scope"] == [
            {"capability_id": "index-bars-5m", "day": str(day), "symbol": "IF"}
        ]
        receipts.append(item["revisions"][0]["receipt"])
    assert isinstance(receipts[0], batch._WindowReceipt)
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
            strategy, _WeightDecisionDeclaration("index-bars-5m", 1), inputs, days, days, True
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
            strategy, _WeightDecisionDeclaration("index-bars-5m", 1), inputs, days, days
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
            "index-bars-5m", admitted, grid, {"close"}, keep_history=keep_history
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
    inputs = _WeightInputs({"index-bars-5m": admitted}, {"index-bars-5m": set(grid)}, {}, ())
    ordered = _ordered_weight_days(
        strategy, _WeightDecisionDeclaration("index-bars-5m", 1), inputs, days, days
    )
    if incremental:
        with pytest.raises(BatchError, match="required signal field"):
            list(ordered)
    else:
        list(ordered)
        assert all("close" not in row for view in seen for row in view.rows("index-bars-5m"))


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
    inputs = _WeightInputs({"index-bars-5m": admitted}, {"index-bars-5m": set(grid)}, {}, ())
    list(
        _ordered_weight_days(
            strategy, _WeightDecisionDeclaration("index-bars-5m", 1), inputs, days, days
        )
    )
    assert all(row["subject"] == "IF" for view in seen for row in view.rows("index-bars-5m"))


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
    inputs = _WeightInputs({"index-bars-5m": admitted}, {"index-bars-5m": set(grid)}, {}, ())
    with pytest.raises(ValueError):
        list(
            _ordered_weight_days(
                strategy, _WeightDecisionDeclaration("index-bars-5m", 1), inputs, days, days
            )
        )
    assert not seen
