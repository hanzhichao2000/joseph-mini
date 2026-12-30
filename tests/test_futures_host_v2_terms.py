"""Host admission must bound every physical leg before replay."""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest
from joseph_alpha import WeightStrategy
from joseph_alpha.components import EqualWeight
from test_batch_futures_v2 import CAT, TERMS, sample_row, shanghai, stamped

from joseph_mini.batch_futures_v2 import _host_opening_cutoffs, validate_strategy
from joseph_mini.batch_providers import BatchError
from joseph_mini.futures_host import FuturesHost
from joseph_mini.futures_terms import FuturesTerms

DAY = date(2025, 1, 2)
SYMBOLS = ("CFFEX.IF2502", "CFFEX.IC2502", "CFFEX.IM2502")


class Role(WeightStrategy):
    products = ("CFFEX.IF",)
    primary_instrument = "CFFEX.IF*1"
    timezone = "Asia/Shanghai"
    clock = "spot-bar-minute"
    planning = "calendar"
    decision_timing = "next_open"
    session_admission = False

    def __init__(self, product):
        super().__init__()
        self.products = (product,)
        self.primary_instrument = product + "*1"
        self.additional_instruments = ()

    def decide(self, as_of, view):
        return []

    def publish(self, as_of, view, *, strategy_id):
        return None


def host():
    return FuturesHost({name: Role("CFFEX." + name) for name in ("IF", "IC", "IM")}, EqualWeight())


def test_only_real_host_can_use_multi_instrument_composite():
    cfg = SimpleNamespace(dal=SimpleNamespace(sources={"execution-terms": ["fixture"]}))
    declaration = SimpleNamespace(clock="spot-bar-minute")
    actual = host()
    validate_strategy(cfg, actual, declaration, "next_open")
    impostor = SimpleNamespace(
        primary_instrument="CFFEX.IF*1",
        additional_instruments=("CFFEX.IC*1",),
        decide_composite=lambda *args: [],
    )
    with pytest.raises(BatchError, match="single fixed"):
        validate_strategy(cfg, impostor, declaration, "next_open")
    daily = SimpleNamespace(clock="future-bar")
    with pytest.raises(BatchError, match="single fixed"):
        validate_strategy(cfg, impostor, daily, "next_open")
    with pytest.raises(BatchError, match="requires explicit clocks"):
        validate_strategy(cfg, actual, daily, "next_open")


class State:
    def catalog_roster(self, day, products, **kwargs):
        return {p: {p + "2502"} for p in products}

    def admit_cached(self, capability, cells, **kwargs):
        return "fixture", cells

    def bar_context(self, cells, history):
        return None


def _planned():
    return SimpleNamespace(
        strategy=host(), settings=SimpleNamespace(timing="next_open"), minute_interval=5
    )


def _open_rows(missing=None):
    for symbol in SYMBOLS:
        if symbol != missing:
            stamp = datetime.fromisoformat(shanghai(DAY.isoformat(), "09:35"))
            yield stamp, {"day": DAY, "symbol": symbol, "timestamp": stamp, "interval": 5}


def test_all_host_legs_have_first_day_open_and_late_terms_rejected(tmp_path, monkeypatch):
    from joseph_mini import batch

    monkeypatch.setattr(batch, "_merged_events", lambda *args: _open_rows())
    opens = _host_opening_cutoffs(_planned(), State(), tmp_path, None, {DAY})
    assert opens[DAY] == datetime.fromisoformat(shanghai(DAY.isoformat(), "09:30"))
    catalog, known = sample_row(CAT, DAY)
    terms, _ = sample_row(TERMS, DAY)
    late = datetime.fromisoformat(shanghai(DAY.isoformat(), "09:32"))
    subject = FuturesTerms(
        [stamped(catalog, DAY, SYMBOLS[0], "CFFEX.IF", known)],
        [stamped(terms, DAY, SYMBOLS[0], None, late)],
        "speculative",
        opening_cutoffs=opens,
    )
    with pytest.raises(ValueError):
        subject.validate(
            DAY, SYMBOLS[0], datetime.fromisoformat(shanghai(DAY.isoformat(), "09:35"))
        )


def test_missing_nonprimary_host_leg_open_is_rejected(tmp_path, monkeypatch):
    from joseph_mini import batch

    monkeypatch.setattr(batch, "_merged_events", lambda *args: _open_rows(missing=SYMBOLS[2]))
    with pytest.raises(BatchError, match="missing opening bar for CFFEX.IM2502"):
        _host_opening_cutoffs(_planned(), State(), tmp_path, None, {DAY})


def _bar_row(day, symbol, stamp):
    return stamp, {"day": day, "symbol": symbol, "timestamp": stamp, "interval": 5}


def test_next_bar_opening_at_the_decision_point_is_not_a_first_bar(tmp_path, monkeypatch):
    from joseph_mini import batch

    decision = datetime.fromisoformat(shanghai(DAY.isoformat(), "09:35"))
    physical = {DAY: set(SYMBOLS)}

    def later_rows():
        for symbol in SYMBOLS:
            for clock in ("09:40", "09:45", "15:00"):
                yield _bar_row(
                    DAY, symbol, datetime.fromisoformat(shanghai(DAY.isoformat(), clock))
                )

    monkeypatch.setattr(batch, "_merged_events", lambda *args: later_rows())
    # Without the decision point only the day's first visible bar can be reported.
    opens = _host_opening_cutoffs(_planned(), State(), tmp_path, None, {DAY}, physical)
    assert opens == {(DAY, symbol): decision for symbol in SYMBOLS}
    with pytest.raises(BatchError, match="missing opening bar for CFFEX.IC2502 on 2025-01-02"):
        _host_opening_cutoffs(
            _planned(), State(), tmp_path, None, {DAY}, physical, decisions={DAY: decision}
        )


def test_missing_first_bar_on_any_later_session_or_leg_is_rejected(tmp_path, monkeypatch):
    from joseph_mini import batch

    second = date(2025, 1, 3)
    decisions = {
        day: datetime.fromisoformat(shanghai(day.isoformat(), "09:35")) for day in (DAY, second)
    }
    physical = {day: set(SYMBOLS) for day in decisions}

    def rows():
        for symbol in SYMBOLS:
            if symbol != SYMBOLS[2]:
                yield _bar_row(DAY, symbol, decisions[DAY])
            for clock in ("09:40", "15:00"):
                yield _bar_row(
                    second, symbol, datetime.fromisoformat(shanghai(second.isoformat(), clock))
                )

    monkeypatch.setattr(batch, "_merged_events", lambda *args: rows())
    with pytest.raises(BatchError, match="missing opening bar for CFFEX.IC2502 on 2025-01-03"):
        _host_opening_cutoffs(
            _planned(), State(), tmp_path, None, {second}, physical, decisions=decisions
        )
    with pytest.raises(BatchError, match="missing opening bar for CFFEX.IM2502 on 2025-01-02"):
        _host_opening_cutoffs(
            _planned(), State(), tmp_path, None, {DAY}, physical, decisions=decisions
        )


def test_night_session_and_async_opens_keep_their_own_first_bar(tmp_path, monkeypatch):
    from joseph_mini import batch

    decision = datetime.fromisoformat(shanghai(DAY.isoformat(), "09:35"))
    night = datetime.fromisoformat(shanghai((DAY - timedelta(days=1)).isoformat(), "21:00"))

    def rows():
        # A night bar attributed to the trading day, a leg opening earlier and one at 09:30.
        for stamp in (
            night,
            night + timedelta(minutes=5),
            decision - timedelta(minutes=5),
            decision,
        ):
            yield _bar_row(DAY, SYMBOLS[0], stamp)
        for clock in ("09:00", "09:05", "09:30"):
            yield _bar_row(
                DAY, SYMBOLS[1], datetime.fromisoformat(shanghai(DAY.isoformat(), clock))
            )
        for clock in ("09:30", "09:35"):
            yield _bar_row(
                DAY, SYMBOLS[2], datetime.fromisoformat(shanghai(DAY.isoformat(), clock))
            )

    monkeypatch.setattr(batch, "_merged_events", lambda *args: rows())
    opens = _host_opening_cutoffs(
        _planned(), State(), tmp_path, None, {DAY}, {DAY: set(SYMBOLS)}, decisions={DAY: decision}
    )
    assert opens == {
        (DAY, SYMBOLS[0]): night - timedelta(minutes=5),
        (DAY, SYMBOLS[1]): datetime.fromisoformat(shanghai(DAY.isoformat(), "09:00"))
        - timedelta(minutes=5),
        (DAY, SYMBOLS[2]): datetime.fromisoformat(shanghai(DAY.isoformat(), "09:30"))
        - timedelta(minutes=5),
    }


def test_member_terms_refuse_a_missing_first_bar_before_any_terms_admission(tmp_path, monkeypatch):
    from joseph_mini import batch, batch_futures_v2

    decision = datetime.fromisoformat(shanghai(DAY.isoformat(), "09:35"))

    def later_rows():
        for symbol in SYMBOLS:
            yield _bar_row(DAY, symbol, datetime.fromisoformat(shanghai(DAY.isoformat(), "09:40")))

    monkeypatch.setattr(batch, "_merged_events", lambda *args: later_rows())

    class Admission:
        config = SimpleNamespace(dal=SimpleNamespace(manifest=SimpleNamespace()))

        def admit_cached(self, capability, cells, **kwargs):
            return "fixture", cells

        def bar_context(self, cells, history):
            return None

        def _admit_raw(self, *args, **kwargs):
            raise AssertionError("terms must not be admitted before the first bar is verified")

    terms = batch_futures_v2._HostMemberTerms(
        _planned(), "speculative", Admission(), tmp_path, None, []
    )
    with pytest.raises(BatchError, match="missing opening bar for CFFEX.IC2502 on 2025-01-02"):
        terms.admit_day(DAY, set(SYMBOLS), decision)


def test_prepare_checks_each_selected_or_carried_contract(monkeypatch):
    from joseph_mini.batch_weight_replay import SelectorPrepareError, _validate_host_prepare_terms

    calls = []
    cutoff = datetime.fromisoformat(shanghai(DAY.isoformat(), "09:35"))
    subject = object.__new__(FuturesTerms)

    def validate(self, day, contract, at):
        calls.append((day, contract, at))
        if contract == "CFFEX.IM2502":
            raise ValueError("missing or late margin")
        return {}

    monkeypatch.setattr(FuturesTerms, "validate", validate)
    with pytest.raises(SelectorPrepareError, match="CFFEX.IM2502.*missing or late margin"):
        _validate_host_prepare_terms(subject, DAY, set(SYMBOLS), [cutoff])
    assert {item[1] for item in calls} == set(SYMBOLS)
    assert all(item[0] == DAY and item[2] == cutoff for item in calls)


def test_host_term_groups_use_each_session_actual_earliest_cutoff(tmp_path, monkeypatch):
    from joseph_dal import CoverageCell

    from joseph_mini import batch, batch_futures_v2

    second = date(2025, 1, 3)
    at = lambda day, clock: datetime.fromisoformat(shanghai(day.isoformat(), clock))
    cutoffs = {DAY: at(DAY, "09:35"), second: at(second, "09:35")}
    openings = {DAY: at(DAY, "09:30"), second: at(second, "09:30")}
    calls = []

    class Admission:
        config = SimpleNamespace(dal=SimpleNamespace(manifest=None))

        def context_for(self, session_days, **kwargs):
            return SimpleNamespace(session_days=set(session_days), **kwargs)

        def admit_group(self, demands, path, *, cache_dir, context):
            calls.append((demands, context))
            return {cap: ("fixture", ()) for cap in demands}

        def read_provenance(self, capability, provider, preflight):
            return {"capability": capability}

    class Terms:
        def __init__(self, catalog, terms, margin_class, **kwargs):
            self.opening_cutoffs = kwargs["opening_cutoffs"]

    def empty_events(*args):
        yield from ()

    monkeypatch.setattr(batch_futures_v2, "_host_opening_cutoffs", lambda *args: openings)
    monkeypatch.setattr(batch_futures_v2, "FuturesTerms", Terms)
    monkeypatch.setattr(batch, "_merged_events", empty_events)
    planned = _planned()
    planned.declaration = SimpleNamespace()
    cost_cells = {CoverageCell("execution-costs", day, None) for day in cutoffs}
    result = batch_futures_v2.admit_terms(
        planned, "speculative", Admission(), tmp_path, None, [], cutoffs, cost_cells
    )
    assert result.opening_cutoffs == openings
    assert len(calls) == 2
    for demands, context in calls:
        (day,) = context.session_days
        assert context.cutoff == openings[day]
        assert {cell.day for group in demands.values() for cell in group} == {day}
        assert {cell.symbol for cell in demands["future-contract-catalog"]} == {
            "CFFEX.IF",
            "CFFEX.IC",
            "CFFEX.IM",
        }


def test_member_opening_reuses_exact_execution_admission_and_rechecks_decision(
    tmp_path, monkeypatch
):
    from joseph_dal import FUTURE_BAR_MINUTE

    from joseph_mini import batch
    from joseph_mini.batch_admission import AdmissionState
    from joseph_mini.batch_config import DalConfig
    from joseph_mini.batch_weight_replay import WeightReplayPlanner

    planned = _planned()
    second = DAY + timedelta(days=1)
    warmup = DAY - timedelta(days=1)
    planned.strategy.plan([DAY, second], [warmup])
    config = SimpleNamespace(
        dal=DalConfig(
            sources={FUTURE_BAR_MINUTE: ["bars"]},
            manifest={"path": "bundle.json", "sha256": "a" * 64},
        )
    )
    state = AdmissionState(config, {}, tmp_path, None, {})
    calls = []

    def admit(capability, cells, work_dir, *, cache_dir, context):
        assert capability == FUTURE_BAR_MINUTE
        calls.append((cells, context.session_days))
        return "bars", cells

    def events(capability, admitted, cells):
        assert admitted == cells
        for cell in cells:
            stamp = datetime.fromisoformat(shanghai(cell.day.isoformat(), "09:35"))
            yield _bar_row(cell.day, cell.symbol, stamp)

    monkeypatch.setattr(state, "admit_single", admit)
    monkeypatch.setattr(state, "read_provenance", lambda *args: {})
    monkeypatch.setattr(batch, "_merged_events", events)
    planner = SimpleNamespace(
        strategy=planned.strategy,
        calendar=(warmup, DAY, second),
        inputs=SimpleNamespace(windows={}, cells={}, minute_interval=5),
        config=config,
        admission_cache=state,
        work_dir=tmp_path,
        cache=None,
        manifests={},
        provenance=[],
    )

    def openings(day, symbols, decision):
        return _host_opening_cutoffs(
            planned, state, tmp_path, None, {day}, {day: symbols}, decisions={day: decision}
        )

    for day in (DAY, second):
        decision = datetime.fromisoformat(shanghai(day.isoformat(), "09:35"))
        WeightReplayPlanner.execution_bars(planner, day, set(SYMBOLS), [], market_loaded=False)
        assert openings(day, set(SYMBOLS), decision) == {
            (day, symbol): decision - timedelta(minutes=5) for symbol in SYMBOLS
        }
        with pytest.raises(BatchError, match="missing opening bar"):
            openings(day, set(SYMBOLS), decision - timedelta(seconds=1))

    assert len(calls) == 2
    assert all(days == set(planner.calendar) for _, days in calls)
    openings(second, {SYMBOLS[0]}, decision)
    assert len(calls) == 3

    # A different strategy calendar cannot share the original context.
    planned.strategy.plan([second], [DAY])
    openings(second, set(SYMBOLS), decision)
    assert len(calls) == 4
    assert calls[-1][1] == {DAY, second}
