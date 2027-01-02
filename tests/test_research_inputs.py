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

    from joseph_mini import batch_admission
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
    monkeypatch.setattr(batch_admission, "_merged_events", lambda *args: (row for row in ()))
    day = date(2024, 1, 2)
    cutoff = datetime(2024, 1, 2, tzinfo=UTC)
    state.catalog_roster(day, ("X.A",), work_dir=tmp_path, cutoff=cutoff)
    assert seen[0].instrument_kind == "futures"
    assert seen[0].cutoff == cutoff
    state.catalog_roster(day, ("X.A",), work_dir=tmp_path)
    assert seen[1] is None


def test_research_product_bar_binding_carries_catalog_cutoff(tmp_path):
    from datetime import UTC, datetime

    from joseph_dal import CoverageCell

    from joseph_mini.batch_admission import AdmissionState

    config = DalConfig(
        sources={"future-bar": ["bar"], "future-contract-catalog": ["catalog"]},
        manifest={"path": "input.json", "sha256": DIGEST},
        research_inputs=declaration(),
        research_futures_catalog=True,
    )
    state = AdmissionState(SimpleNamespace(dal=config), {}, tmp_path, None, {}, declared={"x": 1})
    day = date(2024, 1, 2)
    cutoff = datetime(2024, 1, 2, 10, tzinfo=UTC)
    cell = CoverageCell("future-bar", day, "CFFEX.IF")
    context = state.context_for({day}, instrument_kind="futures", cutoff=cutoff)
    request = state._request(
        {"future-bar": (cell,)},
        tmp_path,
        allow_partial=False,
        required_demands=None,
        context=context,
        capability_contexts=None,
        cache_dir=None,
        expected_records={},
    )
    assert request.research_catalog_cutoff == cutoff
    assert request.read_policy == "strict_local"
    assert request.context.instrument_kind == "futures"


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


def test_research_warmup_uses_its_own_session_cutoff():
    from datetime import UTC, datetime
    from zoneinfo import ZoneInfo

    from joseph_mini.batch_weight_replay import SelectorPrepareError, _research_selector_cutoff

    warmup, first, second = date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)
    first_clock = datetime(2024, 1, 2, 10, tzinfo=UTC)
    second_clock = datetime(2024, 1, 3, 11, tzinfo=UTC)
    clocks = {first: first_clock, second: second_clock}
    assert _research_selector_cutoff(warmup, (first, second), (warmup,), clocks) == datetime(
        2024, 1, 1, 18, tzinfo=ZoneInfo("Asia/Shanghai")
    )
    earlier = datetime(2024, 1, 1, 8, tzinfo=UTC)
    assert (
        _research_selector_cutoff(warmup, (first, second), (warmup,), {**clocks, warmup: earlier})
        == earlier
    )
    assert _research_selector_cutoff(second, (first, second), (warmup,), clocks) == second_clock
    with pytest.raises(SelectorPrepareError):
        _research_selector_cutoff(warmup, (first, second), (), clocks)
    with pytest.raises(SelectorPrepareError):
        _research_selector_cutoff(second, (first, second), (warmup,), {first: first_clock})


def test_warmup_ceiling_is_local_to_shanghai_research():
    from datetime import UTC, datetime

    from joseph_mini.batch_weight_replay import SelectorPrepareError, _research_selector_cutoff

    warmup, session = date(2024, 12, 27), date(2024, 12, 30)
    late = datetime(2024, 12, 27, 11, tzinfo=UTC)
    args = (warmup, (session,), (warmup,))
    assert _research_selector_cutoff(*args, {warmup: late}) == late.replace(hour=10)
    assert _research_selector_cutoff(*args, {warmup: late}, "UTC") == late
    with pytest.raises(SelectorPrepareError, match="missing decision clock"):
        _research_selector_cutoff(*args, {}, "UTC")
    with pytest.raises(SelectorPrepareError, match="invalid decision clock"):
        _research_selector_cutoff(*args, {warmup: late.replace(tzinfo=None)})


@pytest.mark.parametrize("venue", ["CFFEX", "SHFE", "DCE", "CZCE", "INE", "GFEX"])
def test_prior_session_observation_ceiling_preserves_earlier_decisions(venue):
    from datetime import UTC, datetime

    from joseph_mini.daily_futures import _research_observation_cutoff

    friday = date(2024, 12, 27)
    monday = datetime(2024, 12, 30, 1, tzinfo=UTC)
    ceiling = datetime(2024, 12, 27, 10, tzinfo=UTC)
    early = ceiling.replace(hour=9)
    for symbol in (f"{venue}.X", f"{venue}.X2501"):
        assert _research_observation_cutoff(symbol, friday, monday, object()) == ceiling
        assert _research_observation_cutoff(symbol, friday, early, object()) == early
        assert _research_observation_cutoff(symbol, friday, monday, None) is None
    assert _research_observation_cutoff("CME.ES", friday, monday, object()) is None
