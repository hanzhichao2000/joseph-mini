"""Prepare-only selector resolution, product coverage and prepare_coverage boundaries."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, date, datetime, time
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

import pytest
import yaml
from canonical_fixture import (
    CALLS_ENV,
    CATALOG_CAPABILITY,
    DAILY_SIGNAL_CAPABILITY,
    DAY1,
    DAY2,
    FUTURES_OPEN_CAPABILITY,
    OBSERVATION_CAPABILITY,
    OTHER,
    PRIMARY,
    PRODUCT,
    canonical_sources,
    install_env,
    make_data,
    read_calls,
    shanghai,
)
from joseph_dal import CoverageCell
from weight_stub import WeightStub

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_cli import main
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

ROOT = Path(__file__).resolve().parents[1]
DAY3 = date(2025, 1, 6)
PREV_DAY1 = date(2024, 12, 31)
EXTRA = "CFFEX.IF2504"
GONE = "CFFEX.IF2506"


def _json_report(text: str) -> dict:
    value, end = json.JSONDecoder().raw_decode(text.lstrip())
    assert text.lstrip()[end:].strip() == ""
    assert isinstance(value, dict)
    return value


def _stage_map(report: dict) -> dict[str, str]:
    return {stage["name"]: stage["status"] for stage in report["stages"]}


def _day_rows(rows: list[dict], day: date, field: str = "day") -> list[dict]:
    return [row for row in rows if row.get(field) == day.isoformat()]


def _copy_for_symbol(template: dict, symbol: str) -> dict:
    row = deepcopy(template)
    row["symbol"] = symbol
    if row.get("subject") not in (None, PRODUCT):
        row["subject"] = symbol
    if "trading_date" in row:
        row["trading_date"] = row["day"]
    return row


def add_contract(data: dict, symbol: str, days: list[date], *, oi: float = 500.0) -> None:
    for day in days:
        templates = {
            cap: _day_rows(rows, day)
            for cap, rows in data.items()
            if cap != "trading-calendar" and cap != "example-bars"
        }
        bar_templates = [r for r in templates["future-bar"] if r["symbol"] == PRIMARY]
        cat_templates = [r for r in templates[CATALOG_CAPABILITY] if r["symbol"] == PRIMARY]
        if not cat_templates or not bar_templates:
            raise AssertionError(f"missing template rows on {day}")
        data[CATALOG_CAPABILITY].append(_copy_for_symbol(cat_templates[0], symbol))
        for row in bar_templates:
            data["future-bar"].append(_copy_for_symbol(row, symbol))
        for row in templates["future-bar-minute"]:
            if row["symbol"] == PRIMARY:
                data["future-bar-minute"].append(_copy_for_symbol(row, symbol))
        for row in templates["execution-terms"]:
            if row["symbol"] == PRIMARY:
                data["execution-terms"].append(_copy_for_symbol(row, symbol))
        for row in data["future-bar"]:
            if row["day"] == day.isoformat() and row["symbol"] == symbol:
                row["open_interest"] = float(oi)
        obs_templates = [r for r in templates[OBSERVATION_CAPABILITY] if r["symbol"] == PRIMARY]
        if obs_templates:
            obs = _copy_for_symbol(obs_templates[0], symbol)
            obs["open_interest"]["value"] = oi
            data[OBSERVATION_CAPABILITY].append(obs)


def remove_contract(
    data: dict, symbol: str, days: list[date], *, capabilities: tuple[str, ...]
) -> None:
    targets = set(days)
    for cap in capabilities:
        data[cap] = [
            row
            for row in data[cap]
            if not (row.get("symbol") == symbol and date.fromisoformat(row["day"]) in targets)
        ]


def set_oi(data: dict, day: date, oi_by_symbol: dict[str, float]) -> None:
    for row in data[OBSERVATION_CAPABILITY]:
        if row["day"] == day.isoformat() and row["symbol"] in oi_by_symbol:
            row["open_interest"]["value"] = oi_by_symbol[row["symbol"]]
    for row in data["future-bar"]:
        if row["day"] == day.isoformat() and row["symbol"] in oi_by_symbol:
            row["open_interest"] = float(oi_by_symbol[row["symbol"]])


def _write_config(
    tmp_path: Path,
    monkeypatch,
    data: dict,
    *,
    start: date = DAY1,
    end: date = DAY2,
    selectors: tuple[str, ...] = (f"{PRODUCT}%1",),
    filter_options: dict | None = None,
    prepare_coverage: list[str] | None = None,
    strategy_class: str = "WeightStub",
    plugins: list[str] | None = None,
) -> Path:
    install_env(tmp_path, monkeypatch, data)
    strategy: dict = {
        "id": "strategy-1",
        "portfolio": "equal",
        "accounts": ["main"],
        "klass": strategy_class,
        "params": {"weight": 0.6},
    }
    if prepare_coverage is not None:
        strategy["prepare_coverage"] = prepare_coverage
    config = {
        "plugins": plugins or ["canonical_fixture"],
        "start": start.isoformat(),
        "end": end.isoformat(),
        "universe": {
            "symbols": [{"symbol": selector} for selector in selectors],
            "filters": {
                "futures": filter_options if filter_options is not None else {"min_volume": 0}
            },
        },
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}],
        "strategies": [strategy],
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
        "dal": {
            "cache_dir": "cache",
            "sources": canonical_sources(),
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture
def binding_probe(monkeypatch):
    return _install_binding_probe(monkeypatch)


def _install_binding_probe(monkeypatch):
    import canonical_fixture as cf
    from joseph_dal import current_contract_binding
    from joseph_dal.futures_universe import FuturesUniverseFilter

    records: dict = {"bindings": {}, "cells": [], "resolved": [], "catalog_days": []}
    orig_acquire = cf.CanonicalFixtureProvider.acquire
    orig_resolve = FuturesUniverseFilter.resolve

    def acquire(self, cells, *, target_dir):
        binding = current_contract_binding()
        for cell in cells:
            records["cells"].append(cell)
            if binding is not None and binding.for_cell(cell) is not None:
                records["bindings"][(cell.capability_id, cell.day)] = binding.for_cell(cell)
        return orig_acquire(self, cells, target_dir=target_dir)

    monkeypatch.setattr(cf.CanonicalFixtureProvider, "acquire", acquire)

    def wrap_spec(spec):
        from dataclasses import replace

        orig_fetch = spec.fetch

        def fetch(cells):
            binding = current_contract_binding()
            for cell in cells:
                records["cells"].append(cell)
                if binding is not None:
                    bound = binding.for_cell(cell)
                    if bound is None and cell.capability_id == "future-bar":
                        bound = binding.for_day(cell.day)
                    if bound is not None:
                        records["bindings"][(cell.capability_id, cell.day)] = bound
            return orig_fetch(cells)

        return replace(spec, fetch=fetch)

    monkeypatch.setitem(
        cf.DAL_PROVIDERS, cf.BAR_PROVIDER, wrap_spec(cf.DAL_PROVIDERS[cf.BAR_PROVIDER])
    )
    monkeypatch.setitem(
        cf.DAL_PROVIDERS, cf.CAT_PROVIDER, wrap_spec(cf.DAL_PROVIDERS[cf.CAT_PROVIDER])
    )
    monkeypatch.setitem(
        cf.DAL_PROVIDERS, cf.TERMS_PROVIDER, wrap_spec(cf.DAL_PROVIDERS[cf.TERMS_PROVIDER])
    )

    def resolve(self, day, previous_day, admitted_inputs, selector, instance, config):
        result = orig_resolve(self, day, previous_day, admitted_inputs, selector, instance, config)
        catalog_result = admitted_inputs.get("catalog")
        obs_result = admitted_inputs.get("observations")
        cat_days = sorted(
            {scope_cell.day for item in catalog_result.revisions for scope_cell in item.scope}
        )
        obs_days = sorted(
            {
                scope_cell.day
                for item in (
                    obs_result.revisions
                    if obs_result is not None and hasattr(obs_result, "revisions")
                    else ()
                )
                for scope_cell in item.scope
            }
        )
        records["catalog_days"].append((day, tuple(cat_days), tuple(obs_days)))
        records["resolved"].append(
            {
                "day": day,
                "previous_day": previous_day,
                "selector": selector,
                "instance": instance,
                "contract": getattr(result, "contract", None),
                "kind": type(result).__name__,
                "cutoff": admitted_inputs.get("cutoff"),
            }
        )
        return result

    monkeypatch.setattr(FuturesUniverseFilter, "resolve", resolve)
    return records


def _run_cli_prepare(path: Path, capsys) -> tuple[int, dict]:
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    assert captured.out.strip(), f"code={code} stderr={captured.err}"
    return code, _json_report(captured.out)


def test_resolved_prepare_only_resolves_without_physical_fetches_and_warms_new_process(
    tmp_path, monkeypatch, capsys, binding_probe
):
    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=DAY2)
    calls = tmp_path / "prepare.calls"
    monkeypatch.setenv(CALLS_ENV, str(calls))

    code, report = _run_cli_prepare(path, capsys)
    assert code == 0, report.get("error")
    assert report["status"] == "prepared"
    assert report["deferred"] == []
    stages = _stage_map(report)
    assert stages["observation-admission"] == "completed"
    assert all(status in {"completed", "skipped"} for status in stages.values())
    assert report["capabilities"]["future-bar"]["status"] == "completed"
    assert report["capabilities"][CATALOG_CAPABILITY]["status"] == "completed"
    assert report["capabilities"]["future-bar"]["cells"] >= 2

    by_day = {entry["day"]: entry for entry in binding_probe["resolved"]}
    assert by_day[DAY1]["contract"] == PRIMARY
    assert by_day[DAY2]["contract"] == PRIMARY
    assert all(entry["kind"] == "Resolved" for entry in binding_probe["resolved"])
    assert all(entry["instance"] == "strategy-1" for entry in binding_probe["resolved"])

    for day in (PREV_DAY1, DAY1, DAY2):
        day_entries = [entry for entry in binding_probe["catalog_days"] if entry[0] == day]
        for entry_day, cat_days, obs_days in day_entries:
            expected_prev = PREV_DAY1 if entry_day == DAY1 else DAY1
            assert cat_days and set(cat_days) == {expected_prev}
            assert all(day_value == expected_prev for day_value in obs_days)

    bar_min_caps = ("future-bar", "future-bar-minute")
    bar_min_fetches = [c for c in binding_probe["cells"] if c.capability_id in bar_min_caps]
    assert bar_min_fetches
    assert all(c.symbol for c in bar_min_fetches)
    assert binding_probe["bindings"][("future-bar-minute", DAY1)] == (PRIMARY, OTHER)
    assert binding_probe["bindings"][("future-bar-minute", DAY2)] == (PRIMARY, OTHER)

    warm_out = tmp_path / "warm-out"
    warm_calls = tmp_path / "warm.calls"
    env = os.environ.copy()
    env[CALLS_ENV] = str(warm_calls)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "tests"), env.get("PYTHONPATH", "")]
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from joseph_mini.batch_cli import main; raise SystemExit(main(sys.argv[1:]))",
            "batch",
            "--path-config",
            str(path),
            "--dir-output",
            str(warm_out),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    assert not warm_calls.exists(), warm_calls.read_text() if warm_calls.exists() else ""
    warm = read_results(warm_out)

    cold_dir = tmp_path / "cold"
    cold_dir.mkdir()
    cold_path = cold_dir / "config.yaml"
    cold_path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    cold_calls = tmp_path / "cold.calls"
    monkeypatch.setenv(CALLS_ENV, str(cold_calls))
    run_batch(load_config(cold_path), base_dir=cold_dir, output=cold_dir / "out")
    assert read_calls(cold_calls)
    cold = read_results(cold_dir / "out")
    assert cold.instances == warm.instances
    assert cold.run["strategies"][0]["universe"] == warm.run["strategies"][0]["universe"]
    assert cold.run.get("account_daily") == warm.run.get("account_daily")
    universe_contracts = {
        entry["contract"]
        for entry in warm.run["strategies"][0]["universe"]
        if entry["contract"] is not None
    }
    assert universe_contracts == {PRIMARY}


def test_normal_null_is_empty_selection_without_selected_contract_demand(
    tmp_path, monkeypatch, capsys, binding_probe
):
    data = make_data()
    path = _write_config(
        tmp_path,
        monkeypatch,
        data,
        filter_options={"min_open_interest": 100_000},
    )
    hooks = []
    orig_decide = WeightStub.decide
    monkeypatch.setattr(
        WeightStub,
        "decide",
        lambda self, *a, **k: hooks.append("decide") or orig_decide(self, *a, **k),
    )

    code, report = _run_cli_prepare(path, capsys)
    assert code == 0, report.get("error")
    assert report["status"] == "prepared"
    assert report["deferred"] == []
    assert _stage_map(report)["observation-admission"] == "completed"
    assert binding_probe["resolved"]
    assert all(
        entry["kind"] == "NormalNull" and entry["contract"] is None
        for entry in binding_probe["resolved"]
    )
    assert hooks == []

    bar_min_cells = [
        c for c in binding_probe["cells"] if c.capability_id in ("future-bar", "future-bar-minute")
    ]
    assert bar_min_cells
    obs_admitted = [
        c for c in binding_probe["cells"] if c.capability_id == "future-bar" and c.day == PREV_DAY1
    ]
    assert obs_admitted, "T-1 daily inputs are still admitted before resolve returns NormalNull"

    out = tmp_path / "normal-out"
    run_batch(load_config(path), base_dir=tmp_path, output=out)
    assert hooks
    assert (out / "manifest.json").exists()


def test_data_error_fails_without_substitution_or_hooks(tmp_path, monkeypatch, capsys):
    data = make_data()
    for row in data["future-bar"]:
        if row["day"] == PREV_DAY1.isoformat() and row["symbol"] == PRIMARY:
            row["open_interest"] = None
            row["missing"] = ["open_interest"]
    path = _write_config(tmp_path, monkeypatch, data)
    hooks = []
    orig_decide = WeightStub.decide
    monkeypatch.setattr(
        WeightStub,
        "decide",
        lambda self, *a, **k: hooks.append("decide") or orig_decide(self, *a, **k),
    )

    code, report = _run_cli_prepare(path, capsys)
    assert code != 0
    assert report["status"] in {"partial", "failed"}
    assert report["deferred"] == []
    stages = _stage_map(report)
    assert stages["observation-admission"] in {"failed", "unresolved"}
    assert stages["demand-admission"] in {"completed", "failed"}
    assert hooks == []

    with pytest.raises(BatchError):
        run_batch(load_config(path), base_dir=tmp_path, output=tmp_path / "failed-out")
    assert not (tmp_path / "failed-out" / "manifest.json").exists()


def test_listing_day_uses_t_minus_1_for_selection_and_t_for_product_binding(
    tmp_path, monkeypatch, capsys, binding_probe
):
    data = make_data()
    add_contract(data, EXTRA, [DAY2], oi=9_999.0)
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=DAY2)

    code, report = _run_cli_prepare(path, capsys)
    assert code == 0, report.get("error")
    assert _stage_map(report)["observation-admission"] == "completed"

    day2_resolved = [r for r in binding_probe["resolved"] if r["day"] == DAY2]
    assert day2_resolved and all(r["contract"] == PRIMARY for r in day2_resolved)
    assert all(r["previous_day"] == DAY1 for r in day2_resolved)

    minute_roster_day2 = binding_probe["bindings"][("future-bar-minute", DAY2)]
    assert minute_roster_day2 == tuple(sorted((PRIMARY, OTHER, EXTRA)))
    cost_roster_day2 = binding_probe["bindings"][("execution-terms", DAY2)]
    assert EXTRA in cost_roster_day2
    bar_roster_day2 = binding_probe["bindings"][("future-bar", DAY2)]
    assert EXTRA in bar_roster_day2
    # Listing-day contract had no T-1 bar/selection cell of its own.
    assert not [
        c
        for c in binding_probe["cells"]
        if c.symbol == EXTRA and c.capability_id == "future-bar" and c.day < DAY2
    ]


def test_roll_with_old_holding_keeps_previous_contract_in_product_cells(
    tmp_path, monkeypatch, capsys, binding_probe
):
    data = make_data()
    set_oi(data, PREV_DAY1, {PRIMARY: 2000.0, OTHER: 1000.0})
    set_oi(data, DAY1, {PRIMARY: 1000.0, OTHER: 3000.0})
    set_oi(data, DAY2, {PRIMARY: 1000.0, OTHER: 3000.0})
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=DAY3)

    code, report = _run_cli_prepare(path, capsys)
    assert code == 0, report.get("error")
    selected = {r["day"]: r["contract"] for r in binding_probe["resolved"]}
    assert selected[DAY1] == PRIMARY
    assert selected[DAY2] == OTHER
    assert selected[DAY3] == OTHER

    # Previously selected IF2502 is still listed on DAY3 and stays in DAY3 product binding.
    assert set(binding_probe["bindings"][("future-bar-minute", DAY3)]) == {PRIMARY, OTHER}
    assert set(binding_probe["bindings"][("future-bar", DAY3)]) == {PRIMARY, OTHER}
    assert any(
        c.symbol in (PRIMARY, OTHER)
        for c in binding_probe["cells"]
        if c.capability_id == "future-bar"
    )


def test_expired_contract_does_not_roll_forward_into_later_demand(
    tmp_path, monkeypatch, capsys, binding_probe
):
    data = make_data()
    for row in data[CATALOG_CAPABILITY]:
        if row["symbol"] == PRIMARY:
            row["maturity_date"] = DAY1.isoformat()
    # Expired after DAY1: absent from catalog and market/fee rows on DAY2.
    later_days = sorted(
        {
            date.fromisoformat(r["day"])
            for r in data["future-bar"]
            if date.fromisoformat(r["day"]) > DAY1
        }
    )
    remove_contract(
        data,
        PRIMARY,
        later_days,
        capabilities=(
            "future-bar",
            "future-bar-minute",
            "execution-terms",
            CATALOG_CAPABILITY,
        ),
    )
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=DAY2)

    code, report = _run_cli_prepare(path, capsys)
    assert code == 0, report.get("error")
    assert report["status"] == "prepared"
    selected = {r["day"]: r["contract"] for r in binding_probe["resolved"]}
    assert selected[DAY1] == PRIMARY
    assert selected[DAY2] == OTHER

    assert PRIMARY not in binding_probe["bindings"][("future-bar-minute", DAY2)]
    assert PRIMARY not in binding_probe["bindings"][("future-bar", DAY2)]
    assert PRIMARY not in binding_probe["bindings"][("execution-terms", DAY2)]
    assert binding_probe["bindings"][("future-bar-minute", DAY2)] == (OTHER,)


def test_prepare_coverage_deduplicates_and_stays_out_of_strategy_runtime(
    tmp_path, monkeypatch, capsys, binding_probe
):
    data = make_data()
    all_days = sorted(
        {
            date.fromisoformat(r["day"])
            for r in data[CATALOG_CAPABILITY]
            if date.fromisoformat(r["day"]) >= PREV_DAY1
        }
    )
    add_contract(data, EXTRA, all_days, oi=100.0)

    kwargs_seen: list[dict] = []
    instances: list = []

    class CoverageProbeStrategy(WeightStub):
        def __init__(self, **kwargs):
            kwargs_seen.append(dict(kwargs))
            super().__init__(**kwargs)
            instances.append(self)

    plugin_name = "prepare_coverage_probe_plugin"
    module = ModuleType(plugin_name)
    module.STRATEGIES = {"CoverageProbeStrategy": CoverageProbeStrategy}
    monkeypatch.setitem(sys.modules, plugin_name, module)

    path = _write_config(
        tmp_path,
        monkeypatch,
        data,
        prepare_coverage=[EXTRA, EXTRA],
        strategy_class="CoverageProbeStrategy",
        plugins=[plugin_name, "canonical_fixture"],
    )
    loaded = load_config(path)
    assert loaded.strategies[0].prepare_coverage == [EXTRA]
    assert "prepare_coverage" not in loaded.strategies[0].params
    assert all("prepare_coverage" not in kw for kw in kwargs_seen)

    code, report = _run_cli_prepare(path, capsys)
    assert code == 0, report.get("error")
    assert report["status"] == "prepared"
    assert hooks_empty(instances)
    assert all("prepare_coverage" not in kw for kw in kwargs_seen)
    assert all("prepare_coverage" not in vars(inst) for inst in instances)
    assert EXTRA in binding_probe["bindings"][("future-bar-minute", DAY1)]
    assert any(
        c.symbol in (PRIMARY, OTHER)
        for c in binding_probe["cells"]
        if c.capability_id == "future-bar"
    )

    # Empty default is a plain optional list and does not assert flat/no-order state.
    default_path = _write_config(tmp_path / "default", monkeypatch, data)
    raw_default = yaml.safe_load(default_path.read_text(encoding="utf-8"))
    assert "prepare_coverage" not in raw_default["strategies"][0]
    default_cfg = load_config(default_path)
    assert default_cfg.strategies[0].prepare_coverage == []
    assert "prepare_coverage" not in default_cfg.model_dump()["strategies"][0]

    # Runtime never sees the declared supplement contract as a selected/held contract.
    out = tmp_path / "normal-out"
    run_batch(load_config(path), base_dir=tmp_path, output=out)
    result = read_results(out)
    universe_contracts = {
        entry["contract"]
        for entry in result.run["strategies"][0]["universe"]
        if entry["contract"] is not None
    }
    assert universe_contracts == {PRIMARY}
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert EXTRA not in {row["symbol"] for row in fills}


def hooks_empty(instances: list) -> bool:
    return all(not getattr(inst, "decisions", None) for inst in instances)


@pytest.mark.parametrize(
    "bad",
    [
        ["IF2502"],
        [f"{PRODUCT}"],
        [f"{PRODUCT}%1"],
        ["CFFEX.IF2502.CFE"],
        ["shfe.rb2505"],
        [""],
    ],
)
def test_prepare_coverage_rejects_non_canonical_physical_symbols(tmp_path, monkeypatch, bad):
    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data, prepare_coverage=bad)
    with pytest.raises(ValueError):
        load_config(path)


def test_prepare_coverage_product_outside_scope_is_unresolved_and_nonzero(
    tmp_path, monkeypatch, capsys
):
    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data, prepare_coverage=["SHFE.rb2505"])
    code, report = _run_cli_prepare(path, capsys)
    assert code != 0
    assert report["status"] in {"partial", "failed"}
    assert _stage_map(report)["observation-admission"] != "completed"


def test_prepare_coverage_missing_from_catalog_is_conflict_and_nonzero(
    tmp_path, monkeypatch, capsys
):
    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data, prepare_coverage=[GONE])
    code, report = _run_cli_prepare(path, capsys)
    assert code != 0
    assert report["status"] in {"partial", "failed"}
    assert _stage_map(report)["observation-admission"] != "completed"


def test_selected_contract_missing_from_t_catalog_is_conflict_and_nonzero(
    tmp_path, monkeypatch, capsys
):
    data = make_data()
    # IF2502 is in T-1 catalog on DAY1 (selected on DAY2) but missing from T catalog on DAY2.
    later_days = sorted(
        {
            date.fromisoformat(r["day"])
            for r in data["future-bar"]
            if date.fromisoformat(r["day"]) > DAY1
        }
    )
    remove_contract(
        data,
        PRIMARY,
        later_days,
        capabilities=("future-bar", "future-bar-minute", CATALOG_CAPABILITY),
    )
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=DAY2)
    code, report = _run_cli_prepare(path, capsys)
    assert code != 0
    assert report["status"] in {"partial", "failed"}
    assert _stage_map(report)["observation-admission"] != "completed"


def test_no_future_information_and_cutoff_mismatch_fails(
    tmp_path, monkeypatch, capsys, binding_probe
):
    data = make_data()
    # Make T-1 catalog completeness known_at later than any same-day selection cutoff by
    # moving the catalog row's known_at to day T itself (future relative to T-1 admission).
    for row in data[CATALOG_CAPABILITY]:
        if row["day"] == PREV_DAY1.isoformat():
            future_known = datetime.combine(DAY1, time(23, 0), tzinfo=UTC).isoformat()
            row["known_at"] = future_known
            row["timestamp"] = future_known
            row["field_known_at"] = {
                key: future_known for key in ("symbol", "product", "listing_date", "maturity_date")
            }
    # Also publish catalog completeness clock later than cutoff via coverage evidence:
    # canonical fixture coverage derives known_at from row known_at, so row future clock suffices.
    path = _write_config(tmp_path, monkeypatch, data, start=DAY1, end=DAY2)
    code, report = _run_cli_prepare(path, capsys)
    assert code != 0
    assert _stage_map(report)["observation-admission"] != "completed"


ZONE = ZoneInfo("Asia/Shanghai")


class DailyPhysicalSelector(WeightStub):
    clock = "daily-signal"
    decision_timing = "next_open"
    warmup_sessions = 1

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, "CFFEX.IF2502") for day in self.sessions]

    def decide(self, as_of, view):
        records = view.rows(self.clock)
        day = date.fromisoformat(records[-1]["day"])
        self.decisions.append(
            {
                "decision_id": f"{day.isoformat()}#0",
                "trading_date": day,
                "timestamp": as_of.astimezone(ZONE).replace(tzinfo=None),
                "symbol": self.products[0],
                "weight": self.weight,
                "inputs": {},
            }
        )
        return [(self.products[0], self.weight)]


class DailyHistorySelector(DailyPhysicalSelector):
    selection_history = True
    lookback_sessions = 1


class DailyDeepHistorySelector(DailyHistorySelector):
    warmup_sessions = 3
    lookback_sessions = 3

    def demands(self, start, end):
        return [
            CoverageCell(self.clock, day, "CFFEX.IF2502")
            for day in (*self.warmup_dates, *self.sessions)
        ]


class DailySessionOnlyClockHistorySelector(DailyHistorySelector):
    warmup_sessions = 3
    lookback_sessions = 3


class DailySignalClockSelector(WeightStub):
    clock = "daily-signal"
    decision_timing = "same_close"

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, "CFFEX.IF2502") for day in self.sessions]


STRATEGIES = {
    "DailyPhysicalSelector": DailyPhysicalSelector,
    "DailyHistorySelector": DailyHistorySelector,
    "DailyDeepHistorySelector": DailyDeepHistorySelector,
    "DailySessionOnlyClockHistorySelector": DailySessionOnlyClockHistorySelector,
    "DailySignalClockSelector": DailySignalClockSelector,
}
THIS_PLUGIN = Path(__file__).stem


def test_session_only_history_clock_fails_with_and_without_prepare_only(
    tmp_path, monkeypatch, capsys
):
    data = make_data()
    install_env(tmp_path, monkeypatch, data)
    config = {
        "plugins": [THIS_PLUGIN, "canonical_fixture"],
        "start": DAY1.isoformat(),
        "end": DAY3.isoformat(),
        "universe": {
            "symbols": [{"symbol": f"{PRODUCT}%1"}],
            "filters": {"futures": {"min_volume": 0}},
        },
        "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": False}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "DailySessionOnlyClockHistorySelector",
                "params": {"weight": 0.6},
            }
        ],
        "trading_gateway": {"params": {"participation": 1.0, "fill_timing": "next_open"}},
        "dal": {
            "cache_dir": "cache",
            "sources": canonical_sources(DAILY_SIGNAL_CAPABILITY, FUTURES_OPEN_CAPABILITY),
        },
    }
    path = tmp_path / "session-only-clock.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    message = "futures execution requires an intraday clock for next_open"

    with pytest.raises(BatchError, match=message):
        run_batch(load_config(path), base_dir=tmp_path, output=tmp_path / "out")
    code, report = _run_cli_prepare(path, capsys)
    assert code != 0
    assert report["status"] != "prepared"
    assert message in json.dumps(report)


def test_midnight_cutoff_falls_back_to_execution_bars_like_replay(
    tmp_path, monkeypatch, capsys, binding_probe
):
    from joseph_mini.batch_weight_replay import (
        _prepare_clock_cutoffs,
        resolve_with_cutoff_fallback,
    )

    # Direct unit contract of the shared cutoff/fallback helper.
    events = []
    prov = ["keep"]

    def midnight_only_fail(stamp):
        events.append(stamp)
        if stamp.hour == 0 and stamp.minute == 0:
            prov.append("transient")
            raise BatchError("midnight catalog unavailable")
        return "resolved-at-bar"

    out = resolve_with_cutoff_fallback(
        DAY1,
        ZONE,
        None,
        uses_selector=True,
        resolve_at=midnight_only_fail,
        load_day_stamps=lambda: [
            datetime.combine(DAY1, time(15, 0), tzinfo=ZONE),
            datetime.combine(DAY1, time(9, 35), tzinfo=ZONE),
        ],
        provenance=prov,
    )
    assert out == "resolved-at-bar" and prov == ["keep"]
    assert [s.time().isoformat() for s in events] == ["00:00:00", "09:35:00"]
    called = []
    assert (
        resolve_with_cutoff_fallback(
            DAY1,
            ZONE,
            datetime.combine(DAY1, time(10, 15), tzinfo=ZONE),
            uses_selector=True,
            resolve_at=lambda s: called.append(s) or "direct",
            load_day_stamps=lambda: pytest.fail("bars must not load for non-None cutoff"),
            provenance=[],
        )
        == "direct"
    )
    assert len(called) == 1

    # Integration: first formal selection day gets a None clock cutoff and must retry at bar cutoff.
    data = make_data(date(2024, 12, 10), date(2025, 1, 24))
    for row in data["trading-calendar"]:
        row["known_at"] = shanghai(DAY1, "08:00")
    path = _write_config(
        tmp_path,
        monkeypatch,
        data,
        start=DAY1,
        end=DAY2,
        filter_options={"min_volume": 0, "min_sessions_before_expiry": 1},
    )
    import joseph_mini.batch as _batch_mod

    def none_cutoffs(instances, admission_cache, **kwargs):
        return {
            index: {day: None for day in mapping}
            for index, mapping in _prepare_clock_cutoffs(
                instances, admission_cache, **kwargs
            ).items()
        }

    monkeypatch.setattr(_batch_mod, "_prepare_clock_cutoffs", none_cutoffs, raising=True)
    import joseph_mini.batch_weight_replay as _bwr

    real_admit_sel = _bwr._admit_selector_inputs
    attempts: list = []

    def spy_admit_sel(selector, **kwargs):
        attempts.append((kwargs["day"], kwargs["cutoff"]))
        return real_admit_sel(selector, **kwargs)

    monkeypatch.setattr(_bwr, "_admit_selector_inputs", spy_admit_sel)
    code, report = _run_cli_prepare(path, capsys)
    assert code == 0, report.get("error")
    assert _stage_map(report)["observation-admission"] == "completed"
    midnight = datetime.combine(DAY1, time.min, tzinfo=ZONE)
    bar_cutoff = datetime.fromisoformat(shanghai(DAY1, "09:35"))
    day1_attempts = [cut for day, cut in attempts if day == DAY1]
    assert day1_attempts == [midnight, bar_cutoff], day1_attempts
    day1_calls = [r for r in binding_probe["resolved"] if r["day"] == DAY1]
    assert day1_calls and all(r["kind"] == "Resolved" for r in day1_calls)
    assert all(r["cutoff"] == bar_cutoff for r in day1_calls)

    # Normal replay with the same inputs also succeeds and selects the same contract.
    out_normal = tmp_path / "normal-midnight"
    run_batch(load_config(path), base_dir=tmp_path, output=out_normal)
    result = read_results(out_normal)
    contracts = {
        e["contract"]
        for e in result.run["strategies"][0]["universe"]
        if e["day"] == DAY1.isoformat() and e["contract"]
    }
    assert contracts == {PRIMARY}


def test_co_bound_instances_use_minimum_clock_cutoff(tmp_path, monkeypatch, capsys, binding_probe):
    data = make_data()
    install_env(tmp_path, monkeypatch, data)
    config = {
        "plugins": [THIS_PLUGIN, "canonical_fixture"],
        "start": DAY1.isoformat(),
        "end": DAY2.isoformat(),
        "universe": {
            "plugins": ["futures"],
            "filters": {"futures": {"min_volume": 0}},
        },
        "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
        "accounts": [{"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}],
        "strategies": [
            {
                "id": "strategy-1",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "DailySignalClockSelector",
                "params": {
                    "weight": 0.3,
                    "products": [PRODUCT],
                    "primary_instrument": f"{PRODUCT}%1",
                },
            },
            {
                "id": "strategy-2",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "WeightStub",
                "params": {
                    "weight": 0.3,
                    "products": [PRODUCT],
                    "primary_instrument": "CFFEX.IF2503",
                },
            },
        ],
        "trading_gateway": {"params": {"fill_timing": "same_close"}},
        "dal": {
            "cache_dir": "cache",
            "sources": canonical_sources(DAILY_SIGNAL_CAPABILITY, FUTURES_OPEN_CAPABILITY),
        },
    }
    path = tmp_path / "co-bound.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    report = run_batch(load_config(path), base_dir=tmp_path, prepare_only=True)
    assert report["status"] == "prepared", report.get("error")
    expected_cutoff = datetime.fromisoformat(shanghai(DAY1, "09:35"))
    day1_s1 = [
        r for r in binding_probe["resolved"] if r["day"] == DAY1 and r["instance"] == "strategy-1"
    ]
    # strategy-1's own clock starts at 15:00 local; co-bound minimum clock cutoff is 09:35.
    assert day1_s1 and all(r["cutoff"] == expected_cutoff for r in day1_s1), day1_s1

    binding_probe["resolved"].clear()
    out = tmp_path / "co-bound-normal"
    run_batch(load_config(path), base_dir=tmp_path, output=out)
    day1_normal = [
        r for r in binding_probe["resolved"] if r["day"] == DAY1 and r["instance"] == "strategy-1"
    ]
    assert day1_normal and all(r["cutoff"] == expected_cutoff for r in day1_normal), day1_normal


def test_plugin_resolve_exception_emits_single_json_report(tmp_path, monkeypatch, capsys):
    from joseph_dal.futures_universe import FuturesUniverseFilter

    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data)

    def boom(*args, **kwargs):
        raise ValueError("plugin internal resolve failure")

    monkeypatch.setattr(FuturesUniverseFilter, "resolve", boom)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    assert code != 0
    report = _json_report(captured.out)
    assert report["status"] != "prepared"
    assert _stage_map(report)["observation-admission"] in {"failed", "unresolved"}


def test_stream_decode_exception_emits_single_json_report(tmp_path, monkeypatch, capsys):
    import joseph_mini.batch_admission as batch_mod

    data = make_data()
    path = _write_config(tmp_path, monkeypatch, data)
    real_merged = batch_mod._merged_events
    calls = {"n": 0}

    def flaky_merged(capability, result, cells=None):
        if capability == CATALOG_CAPABILITY and cells and all(c.day == DAY2 for c in cells):
            calls["n"] += 1
            raise ValueError("catalog stream decode failure")
        return real_merged(capability, result, cells)

    monkeypatch.setattr(batch_mod, "_merged_events", flaky_merged)
    code = main(["batch", "--path-config", str(path), "--prepare-only"])
    captured = capsys.readouterr()
    assert calls["n"] >= 1
    assert code != 0
    report = _json_report(captured.out)
    assert report["status"] != "prepared"
    assert _stage_map(report)["observation-admission"] in {"failed", "unresolved"}


@pytest.mark.parametrize(
    "host,empty,declared,product_clock",
    [
        (host, empty, declared, False)
        for host in (False, True)
        for empty, declared in [(False, False), (True, False), (True, True)]
    ]
    + [(True, False, False, True)],
)
def test_next_open_execution_follows_selection(
    tmp_path, monkeypatch, binding_probe, host, empty, declared, product_clock
):
    from canonical_fixture import STRATEGIES as fixtures
    from test_futures_host_v2_terms import Role

    class Child(Role):
        clock = "future-bar-minute" if product_clock else "example-bars"
        warmup_sessions = 1

        def __init__(self):
            super().__init__(PRODUCT)
            self.primary_instrument = PRODUCT + "%1"

        def demands(self, start, end):
            return [
                CoverageCell(self.clock, d, PRODUCT, 5 if product_clock else None)
                for d in self.sessions
            ]

        def describe(self):
            return {}

    monkeypatch.setitem(fixtures, "Child", Child)
    monkeypatch.setattr(WeightStub, "decision_timing", "next_open")
    data = make_data()
    for row in data["example-bars"]:
        row["known_at"] = row["timestamp"]
    if not product_clock:
        remove_contract(data, OTHER, [DAY1, DAY2], capabilities=("future-bar-minute",))
    minutes = data["future-bar-minute"]
    for row in minutes:
        row["known_at"] = row["timestamp"]
    minutes.extend([dict(row, subject=row["symbol"]) for row in minutes])
    path = _write_config(
        tmp_path,
        monkeypatch,
        data,
        strategy_class="Child" if host else "WeightStub",
        filter_options={"min_open_interest": 100000} if empty else None,
        prepare_coverage=[OTHER] if declared else None,
    )
    raw = yaml.safe_load(path.read_text())
    if host:
        raw["strategies"][0]["params"] = {}
        raw["portfolios"][0]["klass"] = "joseph_alpha.components.EqualWeight"
    raw["trading_gateway"]["params"]["fill_timing"] = "next_open"
    path.write_text(yaml.safe_dump(raw))
    for prepare in (True, False):
        binding_probe["cells"].clear()
        binding_probe["bindings"].clear()
        report = run_batch(
            load_config(path),
            base_dir=tmp_path / str(prepare),
            output=None if prepare else tmp_path / "out",
            prepare_only=prepare,
        )
        if prepare and declared:
            assert report["status"] != "prepared" and OTHER in report["error"]
            continue
        if prepare:
            assert report["status"] == "prepared", report.get("error")
        requested = {
            (c.day, c.symbol)
            for c in binding_probe["cells"]
            if c.capability_id == "future-bar-minute"
        }
        expected = set() if empty else {(DAY1, PRIMARY), (DAY2, PRIMARY)}
        if product_clock:
            expected.update({(DAY1, PRODUCT), (DAY2, PRODUCT)})
        assert requested == expected
        terms = {
            day: names
            for (cap, day), names in binding_probe["bindings"].items()
            if cap == "execution-terms"
        }
        assert terms == ({} if empty else {DAY1: (PRIMARY,), DAY2: (PRIMARY,)})


@pytest.mark.parametrize(
    "day,known,late_open,allowed",
    [(DAY1, "09:32", False, False), (DAY2, "09:37", True, True), (DAY2, "09:42", True, False)],
)
def test_selector_terms_visible_by_first_opportunity_and_decision(
    tmp_path, monkeypatch, day, known, late_open, allowed
):
    monkeypatch.setattr(WeightStub, "decision_timing", "next_open")
    data = make_data()
    for row in _day_rows(data["execution-terms"], day):
        if row["symbol"] == PRIMARY:
            stamp = shanghai(day, known)
            row.update(
                timestamp=stamp,
                known_at=stamp,
                field_known_at=dict.fromkeys(row["field_known_at"], stamp),
            )
    for row in data["future-bar-minute"]:
        row["subject"] = row["symbol"]
        if (
            late_open
            and row["day"] == day.isoformat()
            and row["timestamp"] == shanghai(day, "09:35")
        ):
            row["timestamp"] = shanghai(day, "09:45")
    path = _write_config(tmp_path, monkeypatch, data)
    raw = yaml.safe_load(path.read_text())
    raw["trading_gateway"]["params"]["fill_timing"] = "next_open"
    path.write_text(yaml.safe_dump(raw))
    report = run_batch(load_config(path), base_dir=tmp_path, output=None, prepare_only=True)
    if allowed:
        # No opportunity at the early signal. The later physical open governs.
        assert report["status"] == "prepared"
        run_batch(load_config(path), base_dir=tmp_path, output=tmp_path / "out")
        return
    assert (
        report["status"] != "prepared"
        and PRIMARY in report["error"]
        and day.isoformat() in report["error"]
    )
    with pytest.raises(BatchError, match=PRIMARY):
        run_batch(load_config(path), base_dir=tmp_path, output=tmp_path / "out")


@pytest.mark.parametrize("settled", [False, True])
@pytest.mark.parametrize("iterator", [False, True])
@pytest.mark.parametrize("declared,expected", [(16, 16), (20, 18), (None, 18)])
def test_research_warmup_cutoff_before_formal_selection(
    tmp_path, monkeypatch, settled, iterator, declared, expected
):
    from types import SimpleNamespace

    from joseph_mini import batch_weight_replay as replay

    class Strategy:
        sessions = (DAY2,)
        primary_instrument = PRODUCT + "%1"
        products = (PRODUCT,)
        timezone = "Asia/Shanghai"
        selection_history = True

        @property
        def warmup_dates(self):
            days = (PREV_DAY1, DAY1)
            return iter(days) if iterator else days

    clock = replay.FUTURE_BAR if settled else DAILY_SIGNAL_CAPABILITY
    instance = SimpleNamespace(
        strategy=Strategy(),
        security=None,
        declaration=SimpleNamespace(clock=clock, lookback_sessions=2),
        settings=SimpleNamespace(timing="next_open"),
        daily_clock=True,
        strategy_cells={clock: {CoverageCell(clock, d, PRIMARY) for d in (DAY1, DAY2)}},
        expiry_schedule={},
    )
    zone = ZoneInfo(Strategy.timezone)
    formal = datetime.combine(DAY2, time(15), zone)
    config = SimpleNamespace(
        dal=SimpleNamespace(research_futures_catalog=True),
        decision_cutoffs={DAY2: formal.replace(hour=10)},
        settlement_cutoffs=None,
        session_close=None,
    )
    if declared is not None:
        config.decision_cutoffs[DAY1] = datetime.combine(DAY1, time(declared), zone)
    seen = []

    def admit(selector, *, day, cutoff, **kwargs):
        seen.append((day, cutoff))
        if day == DAY2:
            raise BatchError("formal admission")
        return None, {}, {}, ()

    monkeypatch.setattr(replay, "_admit_selector_inputs", admit)
    monkeypatch.setattr(replay, "_resolve_snapshot", lambda *args: SimpleNamespace(contract=OTHER))
    with pytest.raises(BatchError, match="formal admission"):
        replay.prepare_selector_coverage(
            config,
            instance,
            instance_id="one",
            day_cutoffs={DAY2: formal},
            work_dir=tmp_path,
            admission_cache=SimpleNamespace(manifests={}),
            universe_plugins={},
            cache=None,
            futures_terms=replay.FuturesTerms([], [], "speculative") if settled else None,
        )
    assert seen == [(DAY1, datetime.combine(DAY1, time(expected), zone)), (DAY2, formal)]


@pytest.mark.parametrize("research", [False, True])
def test_history_cannot_create_carry_before_first_session(tmp_path, monkeypatch, research):
    from types import SimpleNamespace

    from joseph_mini import batch_weight_replay as replay

    strategy = SimpleNamespace(
        sessions=[DAY2],
        warmup_dates=[PREV_DAY1, DAY1],
        primary_instrument=PRODUCT + "%1",
        products=(PRODUCT,),
        timezone="Asia/Shanghai",
        selection_history=True,
    )
    clock = DAILY_SIGNAL_CAPABILITY
    instance = SimpleNamespace(
        strategy=strategy,
        security=None,
        declaration=SimpleNamespace(clock=clock, lookback_sessions=2),
        settings=SimpleNamespace(timing="next_open"),
        daily_clock=True,
        strategy_cells={clock: {CoverageCell(clock, d, PRIMARY) for d in (DAY1, DAY2)}},
        expiry_schedule={},
    )
    warmup = datetime.combine(DAY1, time(16), ZoneInfo("Asia/Shanghai"))
    formal = datetime.combine(DAY2, time(15), ZoneInfo("Asia/Shanghai"))
    config = SimpleNamespace(
        dal=SimpleNamespace(research_futures_catalog=research),
        decision_cutoffs={DAY1: warmup, DAY2: formal.replace(hour=10)},
        settlement_cutoffs=None,
        session_close=None,
    )
    market = set()

    class State:
        def __init__(self):
            self.manifests = {}

        def catalog_roster(self, *args, **kwargs):
            assert kwargs["cutoff"] == (formal if research else None)
            return {PRODUCT: {PRIMARY, OTHER}}

        def admit_cached(self, capability, cells, **kwargs):
            market.update((capability, c.day, c.symbol) for c in cells)

    monkeypatch.setattr(replay, "_admit_selector_inputs", lambda *a, **kw: (None, {}, {}, ()))

    def resolve(inputs, day, previous_day, cutoff, selector, *args):
        if research:
            assert cutoff == (warmup if day == DAY1 else formal)
        contract = OTHER if day == DAY1 else PRIMARY
        snapshot = replay.DailySnapshot(day, previous_day, selector, cutoff, contract)
        inputs.bind_selector(snapshot)
        return snapshot

    monkeypatch.setattr(replay, "_resolve_snapshot", resolve)
    replay.prepare_selector_coverage(
        config,
        instance,
        instance_id="one",
        day_cutoffs={DAY1: warmup.replace(hour=14), DAY2: formal} if research else None,
        work_dir=tmp_path,
        admission_cache=State(),
        universe_plugins={},
        cache=None,
    )
    assert market == {
        (clock, PREV_DAY1, OTHER),
        (clock, DAY1, OTHER),
        (clock, DAY1, PRIMARY),
        (clock, DAY2, PRIMARY),
        (FUTURES_OPEN_CAPABILITY, DAY2, PRIMARY),
    }


@pytest.mark.parametrize(
    "symbol,missing", [(PRIMARY, True), (PRIMARY, False), ("CFFEX.IC2502", False)]
)
def test_strategy_evidence_still_checks_declared_coverage(tmp_path, monkeypatch, symbol, missing):
    def runtime_only(*args):
        pytest.fail("preparation must not run selection hooks")

    monkeypatch.setattr(WeightStub, "selection_evidence", runtime_only, raising=False)
    monkeypatch.setattr(WeightStub, "decision_timing", "next_open")
    data = make_data()
    data["example-bars"] = [
        row for row in data["example-bars"] if row["timestamp"] != shanghai(DAY1, "09:35")
    ]
    for row in data["future-bar-minute"]:
        row["subject"] = row["symbol"]
    for row in _day_rows(data["execution-terms"], DAY1):
        stamp = shanghai(DAY1, "09:32")
        row.update(
            timestamp=stamp,
            known_at=stamp,
            field_known_at=dict.fromkeys(row["field_known_at"], stamp),
        )
    if missing:
        remove_contract(data, PRIMARY, [DAY1], capabilities=("future-bar-minute",))
    path = _write_config(tmp_path, monkeypatch, data, prepare_coverage=[symbol])
    raw = yaml.safe_load(path.read_text())
    raw["trading_gateway"]["params"]["fill_timing"] = "next_open"
    path.write_text(yaml.safe_dump(raw))
    report = run_batch(load_config(path), base_dir=tmp_path, output=None, prepare_only=True)
    if symbol != PRIMARY:
        assert (
            report["status"] != "prepared" and "outside prepared product scope" in report["error"]
        )
        return
    if not missing:
        assert report["status"] == "prepared", report.get("error")
        return
    assert (
        report["status"] != "prepared"
        and PRIMARY in report["error"]
        and DAY1.isoformat() in report["error"]
    )
