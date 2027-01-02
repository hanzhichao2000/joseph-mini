"""Mini AdmissionContext session_days and memoization for DAL catalog contract binding."""

import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import joseph_dal
import pytest
import yaml
from canonical_fixture import (
    CATALOG_CAPABILITY,
    DAY1,
    OTHER,
    PRIMARY,
    PRODUCT,
    canonical_sources,
    install_env,
    is_session,
    make_data,
)
from joseph_dal import AdmissionContext, CoverageCell
from joseph_dal.preflight import PreflightResult
from test_prepare_only_selector_resolve import (
    PREV_DAY1,
    _install_binding_probe,
    _write_config,
)
from weight_stub import WeightStub

from joseph_mini.batch import BatchError, _admit_daily_product_bars, _load_plugins, batch_sources
from joseph_mini.batch_admission import AdmissionState, _previous_sessions
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config
from joseph_mini.capabilities import EXECUTION_TERMS, FUTURE_BAR, FUTURE_BAR_MINUTE

T1 = date(2025, 1, 2)
T2 = date(2025, 1, 3)


@pytest.mark.parametrize(
    ("history", "days", "expected"),
    [
        ((T1, T2), (T1, T2), [T1]),
        ((T1, T2, T1), (T2, T1, T2), [T1, T1]),
        ((T1,), (), []),
    ],
)
def test_previous_sessions_preserves_order_and_first_occurrence(history, days, expected):
    assert _previous_sessions(history, days) == expected


def test_previous_sessions_rejects_missing_day():
    with pytest.raises(ValueError, match="not in tuple"):
        _previous_sessions((T1,), (T2,))


def test_previous_sessions_uses_raw_warmup_and_replay_order():
    later = T2 + timedelta(days=1)
    warmup = (later, T1)
    days = (T2, T1, later, T2)
    assert _previous_sessions(warmup + days, days) == [T1, later, T1]


def test_previous_sessions_stops_at_first_missing_day():
    class Days(tuple):
        def __iter__(self):
            yield from super().__iter__()
            pytest.fail("requested another session after the missing day")

    with pytest.raises(ValueError, match="not in tuple"):
        _previous_sessions((T1, T2), Days((T2, T2 + timedelta(days=1))))


@pytest.fixture
def binding_probe(monkeypatch):
    return _install_binding_probe(monkeypatch)


def _bare_state(tmp_path: Path) -> AdmissionState:
    config = SimpleNamespace(
        dal=SimpleNamespace(
            sources={}, corporate_actions=None, revisions={}, expected_records={}, providers={}
        )
    )
    return AdmissionState(
        config=config,  # type: ignore[arg-type]
        providers={},
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        manifests={},
    )


@pytest.mark.parametrize("pin_kind", ["revisions", "manifests"])
@pytest.mark.parametrize("symbol", [PRODUCT, PRIMARY])
def test_pinned_bar_request_keeps_catalog_for_product_binding(tmp_path, pin_kind, symbol):
    state = _bare_state(tmp_path)
    state.config.dal.sources = {
        FUTURE_BAR: ["bar-source"],
        CATALOG_CAPABILITY: ["catalog-source"],
        EXECUTION_TERMS: ["terms-source"],
    }
    pins = {FUTURE_BAR: "bar-pin", CATALOG_CAPABILITY: "catalog-pin"}
    if pin_kind == "revisions":
        state.config.dal.revisions = pins
    else:
        state.manifests = pins
    request = state._request(
        {FUTURE_BAR: (CoverageCell(FUTURE_BAR, T1, symbol),)},
        tmp_path,
        allow_partial=False,
        required_demands=None,
        context=AdmissionContext(session_days=frozenset({T1})),
        capability_contexts=None,
        cache_dir=None,
        expected_records={},
    )
    expected = {FUTURE_BAR, CATALOG_CAPABILITY} if symbol == PRODUCT else {FUTURE_BAR}
    assert set(request.sources) == expected
    retained = request.revisions if pin_kind == "revisions" else request.replay_manifests
    assert set(retained) == expected


def test_product_request_keeps_expected_catalog_record(tmp_path, monkeypatch):
    state = _bare_state(tmp_path)
    state.config.dal.sources = {FUTURE_BAR: ["bar-source"], CATALOG_CAPABILITY: ["catalog-source"]}
    state.config.dal.revisions = {FUTURE_BAR: ["bar-pin"], CATALOG_CAPABILITY: ["catalog-pin"]}
    state.config.dal.expected_records = {CATALOG_CAPABILITY: "catalog-record.json"}
    seen = []

    def capture(request):
        seen.append(request)
        return SimpleNamespace(windows={})

    monkeypatch.setattr(joseph_dal, "admit_capabilities", capture)
    state._admit_raw(
        {FUTURE_BAR: {CoverageCell(FUTURE_BAR, T1, PRODUCT)}},
        tmp_path,
        cache_dir=None,
        context=AdmissionContext(session_days=frozenset({T1})),
    )
    assert seen[0].expected_records == {CATALOG_CAPABILITY: "catalog-record.json"}
    assert CATALOG_CAPABILITY in seen[0].revisions


@pytest.mark.parametrize("warmup_hour", [None, 16, 20])
def test_research_product_clock_uses_each_day_including_weekend_warmup(tmp_path, warmup_hour):
    friday, monday = date(2024, 12, 27), date(2024, 12, 30)
    zone = ZoneInfo("Asia/Shanghai")
    cutoffs = {monday: datetime(2024, 12, 30, 17, tzinfo=zone)}
    if warmup_hour is not None:
        cutoffs[friday] = datetime(2024, 12, 27, warmup_hour, tzinfo=zone)
    state = _bare_state(tmp_path)
    state.config.start = monday
    state.config.decision_cutoffs = cutoffs
    state.config.dal.research_inputs = object()
    seen = []

    def admit(capability, cells, work_dir, *, cache_dir, context):
        seen.append((next(iter(cells)).day, context.cutoff))
        return "fixture", PreflightResult((), [], {"revisions": []})

    state.admit_single = admit
    cells = {CoverageCell(FUTURE_BAR, day, PRODUCT) for day in (friday, monday)}
    _, _, provenance = _admit_daily_product_bars(
        state, cells, (friday, monday), "Asia/Shanghai", tmp_path, None
    )
    assert seen == [
        (friday, datetime(2024, 12, 27, min(warmup_hour or 18, 18), tzinfo=zone)),
        (monday, cutoffs[monday]),
    ]
    assert ("admission_cutoff_assumption" in provenance[0]) == (warmup_hour != 16)


def test_strict_product_warmup_without_cutoff_is_rejected(tmp_path):
    state = _bare_state(tmp_path)
    state.config.start = T1
    state.config.decision_cutoffs = {}
    state.config.dal.research_inputs = None
    cell = CoverageCell(FUTURE_BAR, date(2024, 12, 31), PRODUCT)
    with pytest.raises(BatchError, match="missing or invalid explicit decision cutoff"):
        _admit_daily_product_bars(state, {cell}, {cell.day}, "Asia/Shanghai", tmp_path, None)


def test_product_admission_keeps_carried_physical_leg_separate(tmp_path):
    state = _bare_state(tmp_path)
    state.config.start = T1
    state.config.decision_cutoffs = {T1: datetime(2025, 1, 2, 9, tzinfo=UTC)}
    state.config.dal.research_inputs = None
    product = CoverageCell(FUTURE_BAR, T1, PRODUCT)
    carried = CoverageCell(FUTURE_BAR, T1, "CFFEX.IF2412")
    requests = []

    def admit(capability, cells, work_dir, *, cache_dir, context):
        requests.append(frozenset(cells))
        return "fixture", PreflightResult((), [], {"revisions": []})

    state.admit_single = admit
    _admit_daily_product_bars(state, {product, carried}, {T1}, "Asia/Shanghai", tmp_path, None)
    assert requests == [frozenset({product}), frozenset({carried})]


def test_admit_cached_memoizes_and_forwards_optional_context(tmp_path, monkeypatch):
    state = _bare_state(tmp_path)
    cell = CoverageCell(FUTURE_BAR, T1, PRODUCT)
    other = CoverageCell(FUTURE_BAR, T2, PRODUCT)
    calls: list[Any] = []

    def fake_admit(capability, cells, work_dir, *, cache_dir, context=None):
        calls.append((capability, frozenset(cells), context, cache_dir))
        return "prov", PreflightResult((), [], {"status": "success"})

    monkeypatch.setattr(state, "admit_single", fake_admit)
    c1 = AdmissionContext(session_days=frozenset({T1}), selector=f"{PRODUCT}%1")
    c2 = AdmissionContext(session_days=frozenset({T1, T2}), selector=f"{PRODUCT}%1")
    c3 = AdmissionContext(
        session_days=frozenset({T1}), selector=f"{PRODUCT}%1", scope=frozenset({cell})
    )

    state.admit_cached(FUTURE_BAR, {cell}, work_dir=tmp_path / "w1", context=c1)
    state.admit_cached(FUTURE_BAR, {cell}, work_dir=tmp_path / "w2", context=c2)
    state.admit_cached(FUTURE_BAR, {cell}, work_dir=tmp_path / "w3", context=c3)
    state.admit_cached(FUTURE_BAR, {cell}, work_dir=tmp_path / "w4", context=c1)
    state.admit_cached(FUTURE_BAR, {cell}, work_dir=tmp_path / "w5")
    state.admit_cached(FUTURE_BAR, {other}, work_dir=tmp_path / "w6", context=c1)

    assert len(calls) == 5
    assert [entry[2] for entry in calls] == [c1, c2, c3, None, c1]
    assert calls[0][2] is c1


class TwoWarmupStrategy(WeightStub):
    warmup_sessions = 2


def _session_config(tmp_path: Path, monkeypatch, data: dict, *, start=DAY1, end=T2) -> Path:
    install_env(tmp_path, monkeypatch, data)
    plugin_name = "two_warmup_binding_plugin"
    module = ModuleType(plugin_name)
    module.STRATEGIES = {"TwoWarmupStrategy": TwoWarmupStrategy}
    monkeypatch.setitem(sys.modules, plugin_name, module)
    config = {
        "plugins": [plugin_name, "canonical_fixture"],
        "start": start.isoformat(),
        "end": end.isoformat(),
        "universe": {
            "symbols": [{"symbol": f"{PRODUCT}%1"}],
            "filters": {"futures": {"min_volume": 0}},
        },
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "TwoWarmupStrategy",
                "params": {"weight": 0.6},
            }
        ],
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
        "dal": {
            "cache_dir": "cache",
            "sources": canonical_sources(),
        },
    }
    path = tmp_path / "sessions-config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_session_days_cover_warmup_and_formal_for_bars_minutes_and_costs(
    tmp_path, monkeypatch, binding_probe
):
    start, end = DAY1, date(2025, 1, 6)
    data = make_data(start - timedelta(days=45), end + timedelta(days=5))
    path = _session_config(tmp_path, monkeypatch, data, start=start, end=end)

    requests = []
    real_admit = joseph_dal.admit_capabilities

    def spy_admit(request):
        result = real_admit(request)
        requests.append(request)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy_admit)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    assert code == 0

    formal = tuple(
        day
        for day in (start + timedelta(days=n) for n in range((end - start).days + 1))
        if is_session(day)
    )
    assert formal == (date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6))
    warmup = (date(2024, 12, 30), date(2024, 12, 31))
    planning = set(formal) | set(warmup)

    bar_reqs = [req for req in requests if FUTURE_BAR in req.demands]
    minute_reqs = [
        req
        for req in requests
        if FUTURE_BAR_MINUTE in req.demands
        and any(c.symbol == PRODUCT for c in req.demands[FUTURE_BAR_MINUTE])
    ]
    cost_reqs = [req for req in requests if EXECUTION_TERMS in req.demands]
    assert bar_reqs and minute_reqs and cost_reqs
    for group in (bar_reqs, minute_reqs):
        for req in group:
            assert req.context is not None and req.context.session_days is not None
            assert planning <= req.context.session_days
    for req in cost_reqs:
        assert req.context is not None and req.context.session_days is not None
        assert set(formal) <= req.context.session_days

    first_day_resolved = [r for r in binding_probe["resolved"] if r["day"] == start]
    assert first_day_resolved
    assert all(r["previous_day"] == PREV_DAY1 for r in first_day_resolved)
    assert all(r["previous_day"] != date(2025, 1, 1) for r in first_day_resolved)


def test_day_only_cost_binding_has_selector_product_evidence_and_lineage(
    tmp_path, monkeypatch, capsys, binding_probe
):
    from canonical_fixture import CanonicalFixtureProvider

    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=T2)
    contexts = []
    windows = []
    real_admit = joseph_dal.admit_capabilities

    def spy_admit(request):
        contexts.append((set(request.demands), request.context))
        result = real_admit(request)
        if EXECUTION_TERMS in request.demands:
            windows.append(result.window(EXECUTION_TERMS))
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy_admit)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    capsys.readouterr()
    assert code == 0

    cost_contexts = [ctx for caps, ctx in contexts if EXECUTION_TERMS in caps]
    assert cost_contexts
    for ctx in cost_contexts:
        assert ctx.session_days is not None and {DAY1, T2} <= ctx.session_days
        assert ctx.catalog_products == frozenset({PRODUCT})

    assert windows
    assert not hasattr(CanonicalFixtureProvider, "contracts_by_day")
    for window in windows:
        lineage = window.catalog_binding
        assert lineage is not None
        assert lineage["binding"]["products"] == [PRODUCT]
        assert lineage["catalog"]["revisions"]
        for day in (DAY1, T2):
            assert lineage["binding"]["day_counts"][day.isoformat()] == 2
            assert window.result.manifest["catalog_binding"] == lineage


def test_product_bar_binding_without_session_days_fails_explicitly(tmp_path, monkeypatch):
    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=T2)
    cfg = load_config(path)
    state = _bare_state(tmp_path)
    state.config = cfg
    modules, _ = _load_plugins(cfg.plugins)
    providers, _ = batch_sources(cfg, modules, None)
    state.providers = providers
    state.declared = {}
    state.__post_init__()

    cell = CoverageCell(FUTURE_BAR, DAY1, PRODUCT)
    with pytest.raises(BatchError, match="session_days"):
        state.admit_single(FUTURE_BAR, {cell}, work_dir=tmp_path / "no-days")

    with pytest.raises(BatchError):
        state.admit_cached(
            FUTURE_BAR,
            {cell},
            work_dir=tmp_path / "partial-days",
            context=AdmissionContext(session_days=frozenset({date(2025, 1, 9)})),
        )


def test_product_daily_bar_admission_requires_visible_catalog_cutoff(tmp_path, monkeypatch):
    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=T2)
    cfg = load_config(path)
    modules, _ = _load_plugins(cfg.plugins)
    providers, _ = batch_sources(cfg, modules, None)
    state = AdmissionState(
        config=cfg,
        providers=providers,
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        manifests={},
    )
    cell = CoverageCell(FUTURE_BAR, DAY1, PRODUCT)
    context = state.bar_context({cell}, {DAY1})
    with pytest.raises(BatchError, match="requires a cutoff"):
        state.admit_single(
            FUTURE_BAR, {cell}, work_dir=tmp_path / "without-cutoff", context=context
        )
    cutoff = datetime(2025, 1, 3, tzinfo=UTC)
    _, result = state.admit_single(
        FUTURE_BAR,
        {cell},
        work_dir=tmp_path / "with-cutoff",
        context=state.context_for({DAY1}, cutoff=cutoff),
    )
    assert not result.gaps


def test_settled_host_verifies_both_admitted_daily_contracts(tmp_path, monkeypatch):
    from joseph_mini.batch_admission import _merged_events
    from joseph_mini.batch_weight_replay import BatchDayPlanner
    from joseph_mini.futures_host import FuturesHost

    cfg = load_config(_write_config(tmp_path, monkeypatch, make_data(), start=DAY1, end=T2))
    stamp = datetime(2025, 1, 2, 7, tzinfo=UTC)
    cutoff = stamp + timedelta(hours=3)
    cfg = cfg.model_copy(
        update={
            "session_close": {DAY1: stamp},
            "settlement_cutoffs": {DAY1: stamp + timedelta(hours=2)},
            "decision_cutoffs": {DAY1: cutoff},
        }
    )
    modules, _ = _load_plugins(cfg.plugins)
    providers, _ = batch_sources(cfg, modules, None)
    state = AdmissionState(cfg, providers, tmp_path, tmp_path / "cache", {})
    cell = CoverageCell(FUTURE_BAR, DAY1, PRODUCT)
    _, admitted, _ = _admit_daily_product_bars(
        state, {cell}, (DAY1,), "Asia/Shanghai", tmp_path, tmp_path / "cache"
    )
    assert {member.symbol for member in admitted.members[cell]} == {PRIMARY, OTHER}
    planner = object.__new__(BatchDayPlanner)
    planner.config = cfg
    calls = []

    class Child(WeightStub):
        clock = FUTURE_BAR
        decision_timing = "next_open"
        build_composite_targets = None

        def incremental_clock_request(self):
            return {cell: {stamp}}, {"close"}

        def publish(self, as_of, view, *, strategy_id):
            calls.append((as_of, {row["symbol"] for row in view.rows(self.clock)}))

    child = Child(products=(PRODUCT,))
    planner.strategy = FuturesHost({"child": child}, None)
    planner.strategy.plan([DAY1], [])
    planner.declaration = SimpleNamespace(clock=FUTURE_BAR)
    planner.inputs = SimpleNamespace(
        strategy_cells={FUTURE_BAR: {cell}}, admitted={FUTURE_BAR: admitted}
    )
    assert planner._verified_settled_clock() == FUTURE_BAR
    rows = [row for _, row in _merged_events(FUTURE_BAR, admitted, {cell})]
    view = SimpleNamespace(verified_clock=FUTURE_BAR, session_day=DAY1, rows=lambda clock: rows)
    planner.strategy.decide_composite(cutoff - timedelta(minutes=1), view)
    assert not calls
    planner.strategy.decide_composite(cutoff, view)
    assert calls == [(cutoff, {PRIMARY, OTHER})]
    planner.strategy.plan([DAY1], [])
    planner.strategy.incremental_clock_request()
    planner.strategy.decide_composite(cutoff, view)
    assert len(calls) == 1


def test_admit_cached_memo_key_distinguishes_catalog_products(tmp_path, monkeypatch):
    state = _bare_state(tmp_path)
    cell = CoverageCell(EXECUTION_TERMS, T1, None)
    calls = []

    def fake_admit(capability, cells, work_dir, *, cache_dir, context=None):
        calls.append(context)
        return "prov", PreflightResult((), [], {"status": "success"})

    monkeypatch.setattr(state, "admit_single", fake_admit)
    c1 = AdmissionContext(session_days=frozenset({T1}), catalog_products=frozenset({"CFFEX.IF"}))
    c2 = AdmissionContext(
        session_days=frozenset({T1}), catalog_products=frozenset({"CFFEX.IF", "SHFE.rb"})
    )
    state.admit_cached(EXECUTION_TERMS, {cell}, work_dir=tmp_path / "a", context=c1)
    state.admit_cached(EXECUTION_TERMS, {cell}, work_dir=tmp_path / "b", context=c2)
    state.admit_cached(EXECUTION_TERMS, {cell}, work_dir=tmp_path / "c", context=c1)
    assert len(calls) == 2 and calls == [c1, c2]


def test_bar_context_session_days_covers_demanded_cell_days(tmp_path):
    state = _bare_state(tmp_path)
    cell = CoverageCell(FUTURE_BAR, T2, PRODUCT)
    ctx = state.bar_context({cell}, {T1})
    assert ctx.session_days is not None and {T1, T2} <= ctx.session_days


def test_batch_pin_provenance_forwards_catalog_binding(tmp_path, monkeypatch):
    from test_prepare_only_selector_resolve import _write_config

    from joseph_mini.batch import run_batch
    from joseph_mini.batch_pin import _provenance

    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=T2)
    cfg = load_config(path)

    captured_cost = []
    real_admit = joseph_dal.admit_capabilities

    def spy(request):
        result = real_admit(request)
        if EXECUTION_TERMS in request.demands:
            captured_cost.append(result)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy)
    report = run_batch(cfg, base_dir=tmp_path, prepare_only=True)
    assert report["status"] == "prepared"
    assert captured_cost
    window = captured_cost[-1].window(EXECUTION_TERMS)
    entry = _provenance(EXECUTION_TERMS, window.provider_id, window.result)
    lineage = entry["catalog_binding"]
    expected = window.result.manifest["catalog_binding"]
    assert lineage["binding"] == expected["binding"]
    assert lineage["catalog"]["revisions"] == expected["catalog"]["revisions"]
    assert lineage["catalog"]["revisions"]


def _fixed_contract_config(tmp_path: Path, monkeypatch, data: dict) -> Path:
    install_env(tmp_path, monkeypatch, data)
    config = {
        "plugins": ["canonical_fixture"],
        "start": DAY1.isoformat(),
        "end": T2.isoformat(),
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "WeightStub",
                "params": {"weight": 0.6, "products": [PRODUCT], "primary_instrument": PRIMARY},
            }
        ],
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
        "dal": {"cache_dir": "cache", "sources": canonical_sources()},
    }
    path = tmp_path / "fixed-contract.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _unlist_primary(data: dict, keep) -> None:
    for capability in (CATALOG_CAPABILITY, FUTURE_BAR, FUTURE_BAR_MINUTE, EXECUTION_TERMS):
        data[capability] = [
            row
            for row in data[capability]
            if row.get("symbol") != PRIMARY or keep(date.fromisoformat(row["day"]))
        ]


def test_fixed_contract_cost_binding_is_t_catalog_checked_and_recorded(
    tmp_path, monkeypatch, capsys, binding_probe
):
    from canonical_fixture import CALLS_ENV, read_calls

    from joseph_mini.batch import run_batch
    from joseph_mini.batch_results import read_results

    path = _fixed_contract_config(tmp_path, monkeypatch, make_data())
    results = []
    real_admit = joseph_dal.admit_capabilities

    def spy(request):
        result = real_admit(request)
        if EXECUTION_TERMS in request.demands:
            results.append(result)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code == 0, captured.out

    assert results
    window = results[-1].window(EXECUTION_TERMS)
    summary = window.result.manifest["catalog_binding"]["binding"]
    assert summary["products"] == [PRODUCT]
    assert summary["days"] == [DAY1.isoformat(), T2.isoformat()]
    assert summary["binding_digest"]

    out = tmp_path / "out"
    calls = tmp_path / "warm.calls"
    monkeypatch.setenv(CALLS_ENV, str(calls))
    run_batch(load_config(path), base_dir=tmp_path, output=out)
    assert read_calls(calls) == []
    costs = [
        entry
        for entry in read_results(out).manifest["instances"][0]["provenance"]
        if entry["capability"] == EXECUTION_TERMS
    ]
    assert costs and costs[-1]["catalog_binding"]["binding"] == summary


def test_fixed_contract_missing_from_t_catalog_fails_with_diagnostic(tmp_path, monkeypatch):
    from joseph_mini.batch import run_batch

    data = make_data()
    _unlist_primary(data, lambda day: day != T2)
    path = _fixed_contract_config(tmp_path, monkeypatch, data)
    report = run_batch(load_config(path), base_dir=tmp_path, prepare_only=True)
    assert report["status"] != "prepared"
    assert "insufficient coverage" in report["error"]
    assert PRIMARY in report["error"] and T2.isoformat() in report["error"]
