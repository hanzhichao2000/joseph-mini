from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from joseph_mini.batch import _build_prepare_report
from joseph_mini.batch_config import DalConfig, ResearchInputsConfig

DIGEST = "a" * 64


def declaration(**overrides):
    return {
        "source": "synthetic",
        "reason": "missing clock",
        "scope": "events",
        "manifest_sha256": DIGEST,
        **overrides,
    }


def test_research_declaration_requires_matching_manifest():
    source = {"spot-bar": ["prices"]}
    with pytest.raises((ValueError, ValidationError)):
        DalConfig(sources=source, research_inputs=declaration())
    with pytest.raises((ValueError, ValidationError)):
        DalConfig(
            sources=source,
            manifest={"path": "input.json", "sha256": "b" * 64},
            research_inputs=declaration(),
        )
    with pytest.raises(ValidationError):
        ResearchInputsConfig(**declaration(reason=" "))


def test_prepare_report_carries_bound_warning():
    research = ResearchInputsConfig(**declaration())
    config = SimpleNamespace(dal=SimpleNamespace(sources={}, research_inputs=research))
    cache = SimpleNamespace(admitted_results=[], pinned={}, windows={})
    result = _build_prepare_report(
        config=config,
        start=date(2024, 1, 1),
        end=date(2024, 1, 2),
        admission_cache=cache,
        instances=[],
        stage_order=[],
        stage_statuses={},
        current_stage=None,
    )
    assert result["warnings"] == [
        {"code": "research_inputs_low_quality", "quality": "low", **declaration()}
    ]


def test_research_catalog_requires_explicit_bound_declaration():
    source = {"future-contract-catalog": ["catalog"]}
    manifest = {"path": "input.json", "sha256": DIGEST}
    with pytest.raises((ValueError, ValidationError)):
        DalConfig(sources=source, manifest=manifest, research_futures_catalog=True)
    config = DalConfig(
        sources=source,
        manifest=manifest,
        research_inputs=declaration(),
        research_futures_catalog=True,
    )
    assert config.research_futures_catalog
    assert not DalConfig(
        sources=source, manifest=manifest, research_inputs=declaration()
    ).research_futures_catalog


def test_research_catalog_request_requires_clock_and_supported_dal(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from joseph_dal import AdmissionError, CoverageCell

    import joseph_mini.batch_admission as admission

    config = DalConfig(
        sources={"future-contract-catalog": ["catalog"]},
        manifest={"path": "input.json", "sha256": DIGEST},
        research_inputs=declaration(),
        research_futures_catalog=True,
    )
    state = admission.AdmissionState(
        SimpleNamespace(dal=config), {}, tmp_path, None, {}, declared={"x": 1}
    )
    day = date(2024, 1, 2)
    demands = {"future-contract-catalog": (CoverageCell("future-contract-catalog", day, "X.A"),)}

    def request(context, members=()):
        return state._request(
            demands,
            tmp_path,
            allow_partial=False,
            required_demands=None,
            context=context,
            capability_contexts=None,
            cache_dir=None,
            expected_records={},
            physical_member_demands=members,
        )

    with pytest.raises(AdmissionError, match="decision clock"):
        request(state.context_for({day}, instrument_kind="futures"))
    clock = datetime(2024, 1, 2, tzinfo=UTC)

    class Request:
        def __init__(self, *, research_catalog_cutoff=None, **kwargs):
            self.cutoff = research_catalog_cutoff
            self.policy = kwargs["read_policy"]

    monkeypatch.setattr(admission, "AdmissionRequest", Request)
    result = request(state.context_for({day}, instrument_kind="futures", cutoff=clock))
    assert result.cutoff == clock
    assert result.policy == "strict_local"
    earlier = clock - timedelta(seconds=1)
    members = (SimpleNamespace(cutoff=clock), SimpleNamespace(cutoff=earlier))
    assert (
        request(state.context_for({day}, instrument_kind="futures", cutoff=clock), members).cutoff
        == earlier
    )

    class OldRequest:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(admission, "AdmissionRequest", OldRequest)
    with pytest.raises(AdmissionError, match="installed DAL"):
        request(state.context_for({day}, instrument_kind="futures", cutoff=clock))


def test_research_roster_passes_its_decision_clock(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from joseph_mini import batch
    from joseph_mini.batch_admission import AdmissionState

    config = DalConfig(
        sources={"future-contract-catalog": ["catalog"]},
        manifest={"path": "input.json", "sha256": DIGEST},
        research_inputs=declaration(),
        research_futures_catalog=True,
    )
    state = AdmissionState(SimpleNamespace(dal=config), {}, tmp_path, None, {}, declared={"x": 1})
    seen = []

    def admitted(*args, **kwargs):
        seen.append(kwargs["context"])
        return "fixture", None

    monkeypatch.setattr(state, "admit_cached", admitted)
    monkeypatch.setattr(batch, "_merged_events", lambda *args: (row for row in ()))
    day = date(2024, 1, 2)
    cutoff = datetime(2024, 1, 2, tzinfo=UTC)
    state.catalog_roster(day, ("X.A",), work_dir=tmp_path, cutoff=cutoff)
    assert seen[0].instrument_kind == "futures"
    assert seen[0].cutoff == cutoff
    state.catalog_roster(day, ("X.A",), work_dir=tmp_path)
    assert seen[1] is None


@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("selector", [False, True])
@pytest.mark.parametrize("foreign_day", [False, True])
def test_research_clock_missing_each_session_fails_closed(
    tmp_path, monkeypatch, missing, selector, foreign_day
):
    from datetime import UTC, datetime

    from joseph_dal import CoverageCell

    from joseph_mini import batch
    from joseph_mini.batch_weight_replay import SelectorPrepareError, _prepare_clock_cutoffs

    days = (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))
    cells = tuple(CoverageCell("future-bar", day, "X.A") for day in days)
    instance = SimpleNamespace(
        declaration=SimpleNamespace(clock="future-bar"),
        security=None,
        strategy=SimpleNamespace(
            sessions=days, warmup_dates=(), primary_instrument="X.A@1" if selector else "X.A1"
        ),
        strategy_cells={"future-bar": cells},
        daily_clock=False,
        settings=SimpleNamespace(timing="next_open"),
    )

    class Admission:
        config = SimpleNamespace(dal=SimpleNamespace(research_futures_catalog=True))

        def bar_context(self, cells, calendar):
            return None

        def admit_cached(self, clock, cells, **kwargs):
            return None, next(iter(cells)).day

    def events(clock, day, cells):
        if day != days[missing]:
            yield datetime(day.year, day.month, day.day, 10, tzinfo=UTC), {"day": day}
        elif foreign_day:
            yield (
                datetime(day.year, day.month, day.day, 10, tzinfo=UTC),
                {"day": days[(missing + 1) % 3]},
            )

    monkeypatch.setattr(batch, "_merged_events", events)
    with pytest.raises(SelectorPrepareError, match="missing daily decision clock"):
        _prepare_clock_cutoffs([instance], Admission(), work_dir=tmp_path, cache=None)
    assert not list(tmp_path.iterdir())


def test_research_warmup_uses_first_decision_only():
    from datetime import UTC, datetime

    from joseph_mini.batch_weight_replay import SelectorPrepareError, _research_selector_cutoff

    warmup, first, second = date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)
    first_clock = datetime(2024, 1, 2, 10, tzinfo=UTC)
    second_clock = datetime(2024, 1, 3, 11, tzinfo=UTC)
    clocks = {first: first_clock, second: second_clock}
    assert _research_selector_cutoff(warmup, (first, second), (warmup,), clocks) == first_clock
    assert _research_selector_cutoff(second, (first, second), (warmup,), clocks) == second_clock
    with pytest.raises(SelectorPrepareError):
        _research_selector_cutoff(warmup, (first, second), (), clocks)
    with pytest.raises(SelectorPrepareError):
        _research_selector_cutoff(second, (first, second), (warmup,), {first: first_clock})


def test_fixed_selector_clock_window_keeps_sessions_and_instances_separate(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from joseph_dal import CoverageCell

    from joseph_mini import batch
    from joseph_mini.batch_admission import AdmissionState
    from joseph_mini.batch_weight_replay import SelectorPrepareError, _prepare_clock_cutoffs

    clock = "spot-bar-minute"
    days = (date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6))
    warmup = date(2024, 12, 31)
    config = DalConfig(
        sources={clock: ["local"]},
        manifest={"path": "bundle.json", "sha256": DIGEST},
        research_inputs=declaration(),
        research_futures_catalog=True,
    )
    state = AdmissionState(SimpleNamespace(dal=config), {}, tmp_path, None, {})
    calls, reads = [], []

    def plan(symbol):
        return SimpleNamespace(
            strategy=SimpleNamespace(sessions=days, warmup_dates=(warmup,)),
            uses_selector=True,
            declaration=SimpleNamespace(clock=clock),
            strategy_cells={clock: {CoverageCell(clock, d, symbol, 5) for d in (warmup, *days)}},
            security=None,
            daily_clock=False,
            settings=SimpleNamespace(timing="next_open"),
        )

    def admit(capability, cells, work_dir, *, context, cache_dir):
        assert capability == clock and context.cutoff is None
        assert context.session_days == {warmup, *days}
        calls.append(cells)
        return "local", cells

    def stamp(day, symbol):
        return datetime(day.year, day.month, day.day, 9, 35, tzinfo=UTC) + timedelta(
            minutes=days.index(day) + (5 if symbol == "B" else 0)
        )

    def events(capability, admitted, cells):
        assert cells <= admitted
        (cell,) = cells
        reads.append((cell.day, cell.symbol))
        yield stamp(cell.day, cell.symbol), {"day": cell.day}
        raise AssertionError("cutoff preparation read past the first session event")

    monkeypatch.setattr(state, "admit_single", admit)
    monkeypatch.setattr(batch, "_merged_events", events)
    instances = [plan("A"), plan("B")]
    # The planning pass has already admitted each instance's exact clock, including warmup.
    for instance in instances:
        cells = instance.strategy_cells[clock]
        state.admit_cached(clock, cells, work_dir=tmp_path, context=state.bar_context(cells, days))
    assert _prepare_clock_cutoffs(instances, state, work_dir=tmp_path, cache=None) == {
        i: {d: stamp(d, symbol) for d in days} for i, symbol in enumerate(("A", "B"))
    }
    assert reads == [(d, symbol) for symbol in ("A", "B") for d in days]
    assert len(calls) == 2

    def changed(capability, admitted, cells):
        raise ValueError("revision changed")

    monkeypatch.setattr(batch, "_merged_events", changed)
    with pytest.raises(SelectorPrepareError, match="clock stream decoding failed on 2025-01-02"):
        _prepare_clock_cutoffs(instances, state, work_dir=tmp_path, cache=None)
