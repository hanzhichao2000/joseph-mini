"""Fixed-contract baseline cases over six cache states with a row-provider fixture."""

import json
import sys
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from canonical_fixture import (
    CALLS_ENV,
    canonical_sources,
    install_env,
    make_data,
    read_calls,
    write_data,
)
from joseph_dal import CoverageCell
from joseph_dal.row_provider import RowProviderSpec
from joseph_dal.row_store import iter_rows

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_replay import ReplayDay
from joseph_mini.batch_results import read_results
from joseph_mini.trading.models import Bar

CAPABILITY = "spot-bar"
COSTS = "execution-terms"
PRODUCT = "CFFEX.IF"
PRIMARY = "CFFEX.IF2502"
OTHER = "CFFEX.IF2503"
DAY1 = date(2025, 1, 2)
DAY2 = date(2025, 1, 3)


@dataclass
class _RowState:
    bars: dict[date, list[dict]] = field(default_factory=dict)
    omit_bar_days: set[date] = field(default_factory=set)
    missing_close: bool = False
    calls_file: Path | None = None
    calls: list[dict] = field(default_factory=list)

    def log(self, provider: str, cells: frozenset[CoverageCell]) -> None:
        entry = {
            "provider": provider,
            "days": sorted({cell.day.isoformat() for cell in cells if cell.day is not None}),
            "cells": len(cells),
        }
        self.calls.append(entry)
        if self.calls_file is not None:
            with self.calls_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")


def _stamp(day: date) -> datetime:
    return datetime.combine(day, time(7, 0), tzinfo=UTC)


def _bar_row(day: date, symbol: str, close: float) -> dict:
    return {
        "day": day.isoformat(),
        "product": PRODUCT,
        "symbol": symbol,
        "timestamp": _stamp(day),
        "known_at": _stamp(day),
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": 100.0,
    }


def _default_bars(days=(DAY1, DAY2), contracts=(PRIMARY, OTHER)) -> dict[date, list[dict]]:
    return {
        day: [_bar_row(day, symbol, 3000.0 + index) for index, symbol in enumerate(contracts)]
        for day in days
    }


def _cost_row(day: date) -> dict:
    from joseph_dal.schemas import default_registry

    fields = default_registry().for_capability(COSTS).fields
    stamp = _stamp(day - timedelta(days=1))
    row = dict.fromkeys(fields, 0.0)
    row.update(
        day=day,
        effective_from=day,
        effective_to=day,
        rate=0.0001,
        fixed_per_lot=0.0,
        close_rate=0.0001,
        close_today_rate=0.0001,
        margin_rate_long=0.1,
        margin_rate_short=0.1,
        hedge_margin_rate_long=0.1,
        hedge_margin_rate_short=0.1,
        timestamp=stamp,
        known_at=stamp,
        field_known_at=dict.fromkeys(fields, stamp),
        symbol=PRIMARY,
    )
    return row


def _bar_cell(row: dict) -> CoverageCell:
    return CoverageCell(CAPABILITY, date.fromisoformat(row["day"]), row["product"])


def _cost_cell(row: dict) -> CoverageCell:
    return CoverageCell(COSTS, date.fromisoformat(row["day"]), None)


class RowCaseStrategy:
    session_admission = False
    decision_timing = "same_close"
    timezone = "Asia/Shanghai"
    product = PRODUCT

    def execution_cutoff(self, day):
        return _stamp(day)

    def __init__(self, *, primary_instrument: str):
        self.primary_instrument = primary_instrument

    def demands(self, start: date, end: date):
        return [CoverageCell(CAPABILITY, day, self.product) for day in dict.fromkeys((start, end))]

    def prepare(self, start: date, end: date, events):
        plans = {}
        for cell in self.demands(start, end):
            day = cell.day
            row = next(
                (
                    item
                    for item in events[CAPABILITY]
                    if date.fromisoformat(str(item.get("day"))) == day
                    and item.get("symbol") == self.primary_instrument
                ),
                None,
            )
            if row is None or row.get("close") is None or row.get("missing"):
                raise ValueError("demanded physical contract row or required field is incomplete")
            close = float(row["close"])
            stamp = _stamp(day)
            bar = Bar(
                symbol=self.primary_instrument,
                timestamp=stamp,
                open_time=stamp - timedelta(minutes=5),
                trading_date=day,
                open=close,
                high=close,
                low=close,
                close=close,
                volume=100,
            )
            plan = ReplayDay(
                opportunities=[
                    (
                        self.primary_instrument,
                        1,
                        {self.primary_instrument},
                        {self.primary_instrument: bar},
                    )
                ],
                settlement_price={self.primary_instrument: close},
                margin_rates={self.primary_instrument: 0.1},
                multiplier={self.primary_instrument: 300},
                settlement_timestamp=stamp,
            )
            plans[day] = lambda positions, plan=plan: plan
        return plans


def _day_obj(row):
    d = row["day"]
    return d if isinstance(d, date) else date.fromisoformat(str(d)[:10])


def _terms_fields():
    from joseph_dal.schemas import default_registry

    return default_registry().for_capability(COSTS).fields


def _term_key(row):
    return CoverageCell(COSTS, _day_obj(row), row.get("subject"))


def _make_module(name: str, state: _RowState) -> ModuleType:
    def fetch_bars(cells):
        state.log("rowbars", cells)
        requested_days = {cell.day for cell in cells}
        rows = []
        for day in sorted(requested_days):
            if day in state.omit_bar_days:
                continue
            for source in state.bars.get(day, ()):
                row = dict(source)
                if state.missing_close:
                    row["close"] = None
                    row["missing"] = ["close"]
                if _bar_cell(row) in cells:
                    rows.append(row)
        return rows

    def fetch_costs(cells):
        from joseph_dal import current_contract_binding

        state.log("rowcosts", cells)
        out = []
        seen = set()
        for cell in sorted(cells, key=lambda c: (c.day, str(c.symbol))):
            binding = current_contract_binding()
            bound = binding.for_cell(cell) if binding is not None else (PRIMARY,)
            for symbol in bound or (PRIMARY,):
                if (cell.day, symbol) in seen:
                    continue
                seen.add((cell.day, symbol))
                row = _cost_row(cell.day)
                row["symbol"] = symbol
                out.append(row)
        return out

    cat_schema_fields = (
        "product",
        "listing_date",
        "maturity_date",
        "multiplier",
        "tick_size",
    )

    def fetch_cat(cells):
        out = []
        for cell in sorted(cells, key=lambda c: (c.day, str(c.symbol))):
            for symbol in (PRIMARY, OTHER):
                stamp = _stamp(cell.day - timedelta(days=1))
                out.append(
                    {
                        "day": cell.day,
                        "product": cell.symbol,
                        "subject": cell.symbol,
                        "symbol": symbol,
                        "listing_date": date(2024, 6, 1),
                        "maturity_date": date(2025, 2, 21),
                        "multiplier": 300.0,
                        "tick_size": 0.2,
                        "timestamp": stamp,
                        "known_at": stamp,
                        "field_known_at": dict.fromkeys(cat_schema_fields, stamp),
                    }
                )
        return out

    def _cat_key(row):
        return CoverageCell("future-contract-catalog", row["day"], row["product"])

    specs = (
        RowProviderSpec(
            "rowbars",
            CAPABILITY,
            ("open", "high", "low", "close", "volume"),
            ("close",),
            _bar_cell,
            fetch_bars,
        ),
        RowProviderSpec(
            "rowcosts",
            COSTS,
            _terms_fields(),
            (),
            _term_key,
            fetch_costs,
        ),
        RowProviderSpec(
            "rowcat",
            "future-contract-catalog",
            cat_schema_fields,
            cat_schema_fields,
            _cat_key,
            fetch_cat,
        ),
    )
    module = ModuleType(name)
    module.DAL_PROVIDERS = {spec.provider_id: spec for spec in specs}
    module.STRATEGIES = {"RowCaseStrategy": RowCaseStrategy}
    return module


@pytest.fixture
def case_env(tmp_path, monkeypatch):
    counter = 0

    def make(state: _RowState | None = None, *, cache_name: str = "cache", start=DAY1, end=DAY2):
        nonlocal counter
        counter += 1
        state = state or _RowState()
        module_name = f"row_case_plugin_{counter}"
        module = _make_module(module_name, state)
        monkeypatch.setitem(sys.modules, module_name, module)
        cache = tmp_path / cache_name
        data = {
            "plugins": [module_name],
            "start": start.isoformat(),
            "end": end.isoformat(),
            "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
            "accounts": [{"id": "main", "initial_capital": 1_000_000}],
            "strategies": [
                {
                    "id": "strategy-1",
                    "portfolio": "equal",
                    "accounts": ["main"],
                    "klass": "RowCaseStrategy",
                    "params": {"primary_instrument": PRIMARY},
                }
            ],
            "trading_gateway": {
                "klass": "NaiveBarGateway",
                "params": {"fill_timing": "same_close"},
            },
            "dal": {
                "cache_dir": str(cache),
                "sources": {
                    CAPABILITY: ["rowbars"],
                    COSTS: ["rowcosts"],
                    "future-contract-catalog": ["rowcat"],
                },
            },
        }
        path = tmp_path / f"case-{counter}.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path, state

    return make


def _run(path: Path, output: Path, base_dir: Path):
    run_batch(load_config(path), base_dir=base_dir, output=output, date_source="config")
    return read_results(output)


def test_fixture_persists_missing_diagnostics(tmp_path, case_env):
    from joseph_dal.row_registration import register_row_provider
    from joseph_dal.schemas import default_registry
    from joseph_dal.verify import admit_receipt_file

    state = _RowState(bars=_default_bars(), missing_close=True)
    path, _ = case_env(state)
    raw = yaml.safe_load(path.read_text())
    module = sys.modules[raw["plugins"][0]]
    bars_spec = module.DAL_PROVIDERS["rowbars"]
    cells = {_bar_cell(row) for row in state.bars[DAY1]}

    wrapped = register_row_provider(bars_spec, registry=default_registry()).provider()
    (tmp_path / "published").mkdir()
    roots = list(wrapped.acquire(cells, target_dir=tmp_path / "published"))
    assert len(roots) == 1
    admitted = admit_receipt_file(roots[0], "receipt.json")
    rows = [row for _, _, row in iter_rows(admitted, spec=bars_spec)]
    assert rows and all(
        row.get("missing") == ["close"] and row.get("close") is None for row in rows
    )


def test_product_day_missing_demanded_contract_is_incomplete(tmp_path, case_env):
    state = _RowState(
        bars={
            day: [row for row in rows if row["symbol"] != PRIMARY]
            for day, rows in _default_bars().items()
        },
        calls_file=tmp_path / "missing-contract.calls",
    )
    path, state = case_env(state)
    with pytest.raises(BatchError, match="replay failed for strategy-1") as caught:
        _run(path, tmp_path / "out", tmp_path)
    assert isinstance(caught.value.__cause__, ValueError)
    assert "demanded physical contract" in str(caught.value.__cause__)
    bar_calls = [entry for entry in state.calls if entry["provider"] == "rowbars"]
    assert len(bar_calls) == 1
    logged = [
        json.loads(line) for line in (tmp_path / "missing-contract.calls").read_text().splitlines()
    ]
    assert logged == state.calls
    assert [entry for entry in logged if entry["provider"] == "rowbars"] == bar_calls
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_product_day_row_missing_required_field_is_incomplete(tmp_path, case_env):
    state = _RowState(bars=_default_bars(), missing_close=True)
    path, _ = case_env(state)
    with pytest.raises(BatchError, match="insufficient coverage"):
        _run(path, tmp_path / "out", tmp_path)
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_missing_field_bounded_requery_still_fails_closed(tmp_path, case_env):
    state = _RowState(bars=_default_bars(), missing_close=True)
    path, state = case_env(state)
    with pytest.raises(BatchError, match="insufficient coverage"):
        _run(path, tmp_path / "out", tmp_path)
    bar_calls = [entry for entry in state.calls if entry["provider"] == "rowbars"]
    assert 1 <= len(bar_calls) <= 2
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_cold_then_warm_reuses_cache_without_fetch(tmp_path, case_env):
    state = _RowState(bars=_default_bars(), calls_file=tmp_path / "cold.calls")
    path, state = case_env(state)
    cold = _run(path, tmp_path / "cold", tmp_path)
    cold_calls = list(state.calls)
    assert cold_calls
    cold_file_lines = (tmp_path / "cold.calls").read_text().splitlines()
    assert cold_file_lines

    state.calls.clear()
    state.calls_file = tmp_path / "warm.calls"
    warm = _run(path, tmp_path / "warm", tmp_path)
    assert state.calls == []
    assert not (tmp_path / "warm.calls").exists()
    assert warm == cold


def test_partial_cache_fetches_only_missing_days(tmp_path, case_env):
    seed_path, _ = case_env(
        _RowState(bars=_default_bars()), cache_name="cache", start=DAY1, end=DAY1
    )
    _run(seed_path, tmp_path / "seed-out", tmp_path)

    state = _RowState(bars=_default_bars(), calls_file=tmp_path / "partial.calls")
    path, state = case_env(state, cache_name="cache")
    partial = _run(path, tmp_path / "partial", tmp_path)
    bar_calls = [entry for entry in state.calls if entry["provider"] == "rowbars"]
    assert bar_calls == [{"provider": "rowbars", "days": [DAY2.isoformat()], "cells": 1}]
    cold_state = _RowState(bars=_default_bars())
    cold_path, _ = case_env(cold_state, cache_name="cold-cache")
    cold = _run(cold_path, tmp_path / "cold-full", tmp_path)
    assert partial.instances["strategy-1"].tables["daily"].to_pylist() == (
        cold.instances["strategy-1"].tables["daily"].to_pylist()
    )
    assert partial.instances["strategy-1"].tables["fills"].to_pylist() == (
        cold.instances["strategy-1"].tables["fills"].to_pylist()
    )


def test_conflicting_cache_revisions_fail_without_fetch(tmp_path, case_env):
    _run(
        case_env(_RowState(bars=_default_bars()), cache_name="cache")[0],
        tmp_path / "seed",
        tmp_path,
    )

    other_rows = _default_bars()
    for rows in other_rows.values():
        for row in rows:
            row["close"] = 3999.0
            row["open"] = 3999.0
            row["high"] = 3999.0
            row["low"] = 3999.0
    other_cache = tmp_path / "other-cache"
    _run(
        case_env(_RowState(bars=other_rows), cache_name="other-cache")[0],
        tmp_path / "other-seed",
        tmp_path,
    )
    import hashlib
    import shutil

    namespace = f"provider-{hashlib.sha256(b'rowbars').hexdigest()}"
    source_ns = other_cache / namespace
    target_ns = tmp_path / "cache" / namespace
    for revision_dir in source_ns.iterdir():
        if revision_dir.is_dir():
            shutil.copytree(revision_dir, target_ns / revision_dir.name, dirs_exist_ok=True)

    state = _RowState(bars=_default_bars(), calls_file=tmp_path / "conflict.calls")
    path, state = case_env(state, cache_name="cache")
    with pytest.raises(BatchError, match="overlap conflict"):
        _run(path, tmp_path / "conflict-out", tmp_path)
    assert not (tmp_path / "conflict.calls").exists()
    assert not (tmp_path / "conflict-out" / "manifest.json").exists()


def test_still_missing_after_fill_dispatches_once_and_fails(tmp_path, case_env):
    state = _RowState(
        bars=_default_bars(), omit_bar_days={DAY2}, calls_file=tmp_path / "missing.calls"
    )
    path, state = case_env(state)
    with pytest.raises(BatchError, match="insufficient coverage"):
        _run(path, tmp_path / "out", tmp_path)
    assert not (tmp_path / "out" / "manifest.json").exists()
    bar_calls = [entry for entry in state.calls if entry["provider"] == "rowbars"]
    assert len(bar_calls) == 1
    lines = (tmp_path / "missing.calls").read_text().splitlines()
    assert (
        len([json.loads(line) for line in lines if json.loads(line)["provider"] == "rowbars"]) == 1
    )


def test_offline_pins_run_under_strict_local_with_zero_live_calls(tmp_path, case_env, monkeypatch):
    _run(
        case_env(_RowState(bars=_default_bars()), cache_name="seed-cache")[0],
        tmp_path / "seed",
        tmp_path,
    )
    seed_cache = tmp_path / "seed-cache"
    pins = {}
    for receipt in sorted(seed_cache.rglob("receipt.json")):
        capability = json.loads(receipt.read_text())["capability_id"]
        pins[capability] = [str(receipt.parent)]
    assert set(pins) == {CAPABILITY, COSTS, "future-contract-catalog"}

    import joseph_dal.admission as dal_admission
    import joseph_dal.preflight as dal_preflight

    policies = []

    for module in (dal_admission, dal_preflight):
        original = module._preflight

        def recording_preflight(requested, spec, *args, _original=original, **kwargs):
            result = _original(requested, spec, *args, **kwargs)
            policies.append(result.manifest["read_policy"])
            return result

        monkeypatch.setattr(module, "_preflight", recording_preflight)

    state = _RowState(bars=_default_bars(), calls_file=tmp_path / "offline.calls")
    path, state = case_env(state)
    raw = yaml.safe_load(path.read_text())
    raw["dal"].pop("cache_dir")
    raw["dal"]["revisions"] = pins
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    result = _run(path, tmp_path / "offline-out", tmp_path)
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0
    assert state.calls == []
    assert not (tmp_path / "offline.calls").exists()
    assert policies and set(policies) == {"strict_local"}

    raw["dal"]["revisions"][CAPABILITY] = []
    # An empty pin list is refused by configuration before any live call.
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    from joseph_mini.batch_config import ConfigError

    with pytest.raises((ConfigError, ValueError)):
        load_config(path)
    assert state.calls == []


@pytest.fixture
def selector_env(tmp_path, monkeypatch):
    counter = 0
    data_path = install_env(tmp_path, monkeypatch, make_data())

    def make(
        data: dict | None = None,
        *,
        cache_name: str = "cache",
        start: date = DAY1,
        end: date = DAY2,
        calls_name: str | None = None,
    ):
        nonlocal counter
        counter += 1
        write_data(monkeypatch, data_path, data if data is not None else make_data())
        calls_file = tmp_path / f"{calls_name or f'run-{counter}'}.calls"
        monkeypatch.setenv(CALLS_ENV, str(calls_file))
        config = {
            "plugins": ["canonical_fixture"],
            "start": start.isoformat(),
            "end": end.isoformat(),
            "universe": {
                "symbols": [{"symbol": f"{PRODUCT}%1"}],
                "filters": {"futures": {"min_volume": 0}},
            },
            "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
            "accounts": [
                {"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}
            ],
            "strategies": [
                {
                    "id": "strategy-1",
                    "portfolio": "equal",
                    "accounts": ["main"],
                    "klass": "WeightStub",
                    "params": {"weight": 0.6},
                }
            ],
            "trading_gateway": {"params": {"fill_timing": "same_close"}},
            "dal": {
                "cache_dir": str(tmp_path / cache_name),
                "sources": canonical_sources(),
            },
        }
        path = tmp_path / f"selector-case-{counter}.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return path, calls_file

    return make


def test_selector_cold_then_warm_reuses_canonical_product_cache(selector_env, tmp_path):
    path, cold_file = selector_env(calls_name="selector-cold")
    cold = _run(path, tmp_path / "selector-cold", tmp_path)
    cold_entries = read_calls(cold_file)
    assert cold_entries and (tmp_path / "selector-cold.calls").exists()
    bar_entries = [entry for entry in cold_entries if entry["capability"] == "future-bar"]
    minute_entries = [entry for entry in cold_entries if entry["capability"] == "future-bar-minute"]
    assert bar_entries and minute_entries
    assert all(entry["subjects"] for entry in (*bar_entries, *minute_entries))
    fills = cold.instances["strategy-1"].tables["fills"]
    assert fills.num_rows > 0
    assert set(fills["symbol"].to_pylist()) <= {PRIMARY, OTHER}
    universe = cold.run["strategies"][0]["universe"]
    assert any(entry["receipt"]["selector"] == f"{PRODUCT}%1" for entry in universe)

    warm_path, warm_file = selector_env(calls_name="selector-warm")
    warm = _run(warm_path, tmp_path / "selector-warm", tmp_path)
    assert read_calls(warm_file) == []
    assert not warm_file.exists()
    assert warm == cold


def test_selector_partial_cache_fetches_only_missing_days(selector_env, tmp_path):
    seed_path, _ = selector_env(cache_name="cache", start=DAY1, end=DAY1)
    _run(seed_path, tmp_path / "selector-seed-out", tmp_path)

    path, partial_file = selector_env(calls_name="selector-partial")
    partial = _run(path, tmp_path / "selector-partial", tmp_path)
    minute_calls = [
        entry for entry in read_calls(partial_file) if entry["capability"] == "future-bar-minute"
    ]
    assert minute_calls
    assert all(entry["days"] == [DAY2.isoformat()] for entry in minute_calls)
    assert all(entry["subjects"] == [PRODUCT] for entry in minute_calls)

    cold_path, _ = selector_env(cache_name="cold-cache")
    cold = _run(cold_path, tmp_path / "selector-cold-full", tmp_path)
    assert partial.instances["strategy-1"].tables["daily"].to_pylist() == (
        cold.instances["strategy-1"].tables["daily"].to_pylist()
    )
    assert partial.instances["strategy-1"].tables["fills"].to_pylist() == (
        cold.instances["strategy-1"].tables["fills"].to_pylist()
    )


def test_selector_conflicting_cache_revisions_fail_without_fetch(selector_env, tmp_path):
    import shutil

    _run(selector_env(cache_name="cache")[0], tmp_path / "selector-seed", tmp_path)
    other_data = make_data()
    for row in other_data["future-bar"]:
        for name in ("open", "high", "low", "close"):
            row[name] = 3999.0
    _run(
        selector_env(data=other_data, cache_name="other-cache")[0],
        tmp_path / "selector-other-seed",
        tmp_path,
    )

    def namespace(cache_root: Path, capability: str) -> Path:
        for receipt in cache_root.rglob("receipt.json"):
            if json.loads(receipt.read_text(encoding="utf-8"))["capability_id"] == capability:
                return receipt.parent.parent
        raise AssertionError(f"no receipt for {capability}")

    source_ns = namespace(tmp_path / "other-cache", "future-bar")
    target_ns = namespace(tmp_path / "cache", "future-bar")
    for revision_dir in source_ns.iterdir():
        if revision_dir.is_dir():
            shutil.copytree(revision_dir, target_ns / revision_dir.name, dirs_exist_ok=True)

    path, conflict_file = selector_env(cache_name="cache", calls_name="selector-conflict")
    with pytest.raises(BatchError, match="overlap conflict"):
        _run(path, tmp_path / "selector-conflict-out", tmp_path)
    assert not conflict_file.exists()
    assert not (tmp_path / "selector-conflict-out" / "manifest.json").exists()


def test_selector_product_day_missing_demanded_contract_is_incomplete(selector_env, tmp_path):
    data = make_data()
    data["future-bar-minute"] = [
        row
        for row in data["future-bar-minute"]
        if not (row["day"] == DAY2.isoformat() and row["symbol"] == PRIMARY)
    ]
    path, calls_file = selector_env(data=data, calls_name="selector-missing-contract")
    with pytest.raises(
        BatchError, match="missing future-bar-minute|insufficient coverage for future-bar-minute"
    ) as caught:
        _run(path, tmp_path / "selector-missing-contract-out", tmp_path)
    assert PRIMARY in str(caught.value)
    assert read_calls(calls_file)
    assert not (tmp_path / "selector-missing-contract-out" / "manifest.json").exists()


def test_selector_still_missing_after_fill_dispatches_once_and_fails(selector_env, tmp_path):
    data = make_data()
    data["future-bar"] = [row for row in data["future-bar"] if row["day"] != DAY2.isoformat()]
    path, calls_file = selector_env(data=data, calls_name="selector-missing")
    with pytest.raises(BatchError, match="insufficient coverage"):
        _run(path, tmp_path / "selector-missing-out", tmp_path)
    assert not (tmp_path / "selector-missing-out" / "manifest.json").exists()
    bar_calls = [entry for entry in read_calls(calls_file) if entry["capability"] == "future-bar"]
    assert len(bar_calls) == 1
    assert DAY2.isoformat() in bar_calls[0]["days"]
    assert (tmp_path / "selector-missing.calls").exists()


def test_selector_product_day_row_missing_required_field_is_incomplete(selector_env, tmp_path):
    data = make_data()
    for row in data["future-bar-minute"]:
        row["close"] = None
        row["missing"] = ["close"]
    path, _ = selector_env(data=data)
    with pytest.raises(BatchError, match="insufficient coverage"):
        _run(path, tmp_path / "selector-field-gap-out", tmp_path)
    assert not (tmp_path / "selector-field-gap-out" / "manifest.json").exists()


def test_selector_missing_field_bounded_requery_still_fails_closed(selector_env, tmp_path):
    data = make_data()
    for row in data["future-bar-minute"]:
        row["close"] = None
        row["missing"] = ["close"]
    path, calls_file = selector_env(data=data, calls_name="selector-field-requery")
    with pytest.raises(BatchError, match="insufficient coverage"):
        _run(path, tmp_path / "selector-field-requery-out", tmp_path)
    minute_calls = [
        entry for entry in read_calls(calls_file) if entry["capability"] == "future-bar-minute"
    ]
    assert 1 <= len(minute_calls) <= 2
    assert not (tmp_path / "selector-field-requery-out" / "manifest.json").exists()
