from datetime import date, datetime
from pathlib import Path

import pytest
from joseph_dal import CoverageCell, Window, publish_revision
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision
from joseph_dal.verify import admit_receipt_file

from joseph_mini._clock_admission import _admit_incremental_clock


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
        lambda row: [dict(row, extra=3, availability={"extra": "2030-01-01T00:00:00Z"})]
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
