"""Mini AdmissionContext session_days and memoization for DAL catalog contract binding."""

import sys
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import joseph_dal
import pytest
import yaml
from canonical_fixture import (
    BASIC_CAPABILITIES,
    CATALOG_CAPABILITY,
    DAY1,
    OBSERVATION_CAPABILITY,
    PRIMARY,
    PRODUCT,
    SOURCE,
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

from joseph_mini.batch import BatchError, _load_plugins, batch_sources
from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config
from joseph_mini.capabilities import EXECUTION_COSTS, FUTURE_BAR, FUTURE_BAR_MINUTE

T1 = date(2025, 1, 2)
T2 = date(2025, 1, 3)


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
            "sources": {
                name: [SOURCE]
                for name in (*BASIC_CAPABILITIES, CATALOG_CAPABILITY, OBSERVATION_CAPABILITY)
            },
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
    cost_reqs = [req for req in requests if EXECUTION_COSTS in req.demands]
    assert bar_reqs and minute_reqs and cost_reqs
    for group in (bar_reqs, minute_reqs, cost_reqs):
        for req in group:
            assert req.context is not None and req.context.session_days is not None
            assert planning <= req.context.session_days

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
        if EXECUTION_COSTS in request.demands:
            windows.append(result.window(EXECUTION_COSTS))
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy_admit)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    capsys.readouterr()
    assert code == 0

    cost_contexts = [ctx for caps, ctx in contexts if caps == {EXECUTION_COSTS}]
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


def test_admit_cached_memo_key_distinguishes_catalog_products(tmp_path, monkeypatch):
    state = _bare_state(tmp_path)
    cell = CoverageCell(EXECUTION_COSTS, T1, None)
    calls = []

    def fake_admit(capability, cells, work_dir, *, cache_dir, context=None):
        calls.append(context)
        return "prov", PreflightResult((), [], {"status": "success"})

    monkeypatch.setattr(state, "admit_single", fake_admit)
    c1 = AdmissionContext(session_days=frozenset({T1}), catalog_products=frozenset({"CFFEX.IF"}))
    c2 = AdmissionContext(
        session_days=frozenset({T1}), catalog_products=frozenset({"CFFEX.IF", "SHFE.rb"})
    )
    state.admit_cached(EXECUTION_COSTS, {cell}, work_dir=tmp_path / "a", context=c1)
    state.admit_cached(EXECUTION_COSTS, {cell}, work_dir=tmp_path / "b", context=c2)
    state.admit_cached(EXECUTION_COSTS, {cell}, work_dir=tmp_path / "c", context=c1)
    assert len(calls) == 2 and calls == [c1, c2]


def test_bar_context_session_days_covers_demanded_cell_days(tmp_path):
    state = _bare_state(tmp_path)
    cell = CoverageCell(FUTURE_BAR, T2, PRODUCT)
    ctx = state.bar_context({cell}, {T1})
    assert ctx.session_days is not None and {T1, T2} <= ctx.session_days


def test_cost_context_passes_all_strategy_products_for_multi_product_binding(
    tmp_path, monkeypatch, capsys, binding_probe
):
    import sys as _sys
    from copy import deepcopy
    from types import ModuleType

    data = make_data()
    # Add SHFE.rb product rows mirroring the CFFEX.IF rows on every trading day.
    extra = []
    for row in data["example-bars"]:
        extra.append(("example-bars", {**deepcopy(row), "symbol": "SHFE.rb", "subject": "SHFE.rb"}))
    for cap in (
        CATALOG_CAPABILITY,
        "future-bar",
        "future-bar-minute",
        "execution-costs",
        OBSERVATION_CAPABILITY,
    ):
        for row in list(data[cap]):
            for old_s, new_s in (("CFFEX.IF2502", "SHFE.rb2502"), ("CFFEX.IF2503", "SHFE.rb2503")):
                if row.get("symbol") == old_s:
                    copy = deepcopy(row)
                    copy["symbol"] = new_s
                    if cap in (CATALOG_CAPABILITY, "future-bar", "future-bar-minute"):
                        copy["product"] = "SHFE.rb"
                        copy["subject"] = "SHFE.rb"
                    elif cap == OBSERVATION_CAPABILITY:
                        copy["subject"] = new_s
                        copy["open_interest"]["value"] = 800.0
                    extra.append((cap, copy))
    for cap, row in extra:
        data[cap].append(row)
    install_env(tmp_path, monkeypatch, data)

    class MultiProductSelector(WeightStub):
        def decide_composite(self, *args, **kwargs):
            raise AssertionError("decide_composite must not run during preparation")

        def decide(self, *args, **kwargs):
            raise AssertionError("decide must not run during preparation")

    mod_name = "multi_product_selector_plugin"
    module = ModuleType(mod_name)
    module.STRATEGIES = {"MultiProductSelector": MultiProductSelector}
    monkeypatch.setitem(_sys.modules, mod_name, module)
    import yaml

    products_sel = ["CFFEX.IF%1", "SHFE.rb%1"]
    config = {
        "plugins": [mod_name, "canonical_fixture"],
        "start": DAY1.isoformat(),
        "end": T2.isoformat(),
        "universe": {
            "symbols": [{"symbol": s} for s in products_sel],
            "filters": {"futures": {"min_volume": 0}},
        },
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "MultiProductSelector",
                "params": {"weight": 0.5},
            }
        ],
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
        "dal": {
            "cache_dir": "cache",
            "sources": {
                name: [SOURCE]
                for name in (*BASIC_CAPABILITIES, CATALOG_CAPABILITY, OBSERVATION_CAPABILITY)
            },
        },
    }
    path = tmp_path / "multi-product-cost.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    cost_requests = []
    cost_windows = []
    real_admit = joseph_dal.admit_capabilities

    def spy(request):
        result = real_admit(request)
        if EXECUTION_COSTS in request.demands:
            cost_requests.append(request)
            cost_windows.append(result.window(EXECUTION_COSTS))
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    capsys.readouterr()
    assert code == 0

    assert cost_requests
    for req in cost_requests:
        assert set(req.demands) == {EXECUTION_COSTS}
        assert req.context is not None
        assert req.context.catalog_products == frozenset({"CFFEX.IF", "SHFE.rb"})
        assert req.context.session_days is not None and {DAY1, T2} <= req.context.session_days
    assert cost_windows
    for window in cost_windows:
        assert window.catalog_binding["binding"]["products"] == ["CFFEX.IF", "SHFE.rb"]
    for (cap, day), roster in binding_probe["bindings"].items():
        if cap == EXECUTION_COSTS:
            assert set(roster) == {
                "CFFEX.IF2502",
                "CFFEX.IF2503",
                "SHFE.rb2502",
                "SHFE.rb2503",
            }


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
        if EXECUTION_COSTS in request.demands:
            captured_cost.append(result)
        return result

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy)
    report = run_batch(cfg, base_dir=tmp_path, prepare_only=True)
    assert report["status"] == "prepared"
    assert captured_cost
    window = captured_cost[-1].window(EXECUTION_COSTS)
    entry = _provenance(EXECUTION_COSTS, window.provider_id, window.result)
    lineage = entry["catalog_binding"]
    expected = window.result.manifest["catalog_binding"]
    assert lineage["binding"] == expected["binding"]
    assert lineage["catalog"]["revisions"] == expected["catalog"]["revisions"]
    assert lineage["catalog"]["revisions"]


def _fixed_contract_config(tmp_path: Path, monkeypatch, data: dict) -> Path:
    install_env(tmp_path, monkeypatch, data)
    sources = (*BASIC_CAPABILITIES, CATALOG_CAPABILITY)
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
        "dal": {"cache_dir": "cache", "sources": {name: [SOURCE] for name in sources}},
    }
    path = tmp_path / "fixed-contract.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _unlist_primary(data: dict, keep) -> None:
    for capability in (CATALOG_CAPABILITY, FUTURE_BAR, FUTURE_BAR_MINUTE, EXECUTION_COSTS):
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
    contexts = []
    real_admit = joseph_dal.admit_capabilities

    def spy(request):
        if set(request.demands) == {EXECUTION_COSTS}:
            contexts.append(request.context)
        return real_admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", spy)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code == 0, captured.out

    assert contexts
    binding = contexts[0].contract_binding
    # The binding domain is the cost days only, not the warm-up history in session_days.
    assert PREV_DAY1 in contexts[0].session_days
    assert dict(binding.by_product_day) == {(PRODUCT, DAY1): (PRIMARY,), (PRODUCT, T2): (PRIMARY,)}
    assert {
        day: roster
        for (capability, day), roster in binding_probe["bindings"].items()
        if capability == EXECUTION_COSTS
    } == {DAY1: (PRIMARY,), T2: (PRIMARY,)}

    out = tmp_path / "out"
    calls = tmp_path / "warm.calls"
    monkeypatch.setenv(CALLS_ENV, str(calls))
    run_batch(load_config(path), base_dir=tmp_path, output=out)
    assert read_calls(calls) == []
    costs = [
        entry
        for entry in read_results(out).manifest["instances"][0]["provenance"]
        if entry["capability"] == EXECUTION_COSTS
    ]
    assert costs and costs[0]["catalog_binding"]["binding"] == binding.summary()
    assert costs[0]["catalog_binding"]["binding"]["binding_digest"]


def test_fixed_contract_missing_from_t_catalog_fails_with_diagnostic(tmp_path, monkeypatch):
    from joseph_mini.batch import run_batch

    data = make_data()
    _unlist_primary(data, lambda day: day != T2)
    path = _fixed_contract_config(tmp_path, monkeypatch, data)
    report = run_batch(load_config(path), base_dir=tmp_path, prepare_only=True)
    assert report["status"] != "prepared"
    assert f"fixed contract {PRIMARY} on {T2} is not listed" in report["error"]
