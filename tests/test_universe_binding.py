"""Selector clocks consume the very decision that bound the admitted minute rows."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from joseph_dal import CoverageCell
from joseph_dal.futures_universe import FuturesUniverseFilter
from joseph_dal.universe_filter import activate_filters
from test_batch_futures_v2 import _selector_bundle
from test_batch_weights import shanghai

from joseph_mini.batch_providers import BatchError
from joseph_mini.batch_universe import bind_minute_clock, bind_minute_grid, bound_minute_snapshot

MINUTE = "future-bar-minute"


def test_manifest_minute_binding_preserves_resolution_across_warmup_and_session(
    tmp_path, monkeypatch
):
    state, days = _selector_bundle(tmp_path)
    state.calendar_sessions.update(days)
    selector = "CFFEX.IF*1"
    strategy = SimpleNamespace(
        products=("CFFEX.IF",), primary_instrument=selector, timezone="Asia/Shanghai"
    )
    cutoffs = {day: datetime.fromisoformat(shanghai(day.isoformat(), "09:30")) for day in days[1:]}
    config = SimpleNamespace(dal=state.config.dal, filters=None, decision_cutoffs=cutoffs)
    requests = {CoverageCell(MINUTE, day, "CFFEX.IF", 5) for day in days[1:]}
    cells, demands = {MINUTE: requests}, {MINUTE: requests.copy()}
    calls = []
    resolve = FuturesUniverseFilter.resolve

    def counted(self, *args, **kwargs):
        calls.append(args[:2])
        return resolve(self, *args, **kwargs)

    monkeypatch.setattr(FuturesUniverseFilter, "resolve", counted)
    bind_minute_clock(
        config,
        strategy,
        SimpleNamespace(clock=MINUTE),
        cells,
        demands,
        days[1:],
        instance_id="one",
        state=state,
        universe_plugins=activate_filters(["futures"]),
        expiry_schedule={},
        work_dir=tmp_path / "bind",
        provenance=[],
    )
    assert (
        cells
        == demands
        == {MINUTE: {CoverageCell(MINUTE, day, "CFFEX.IF2503", 5) for day in days[1:]}}
    )
    for day, prev in zip(days[1:], days[:-1], strict=True):
        snapshot = bound_minute_snapshot(state, "one", day, prev, selector, cutoffs[day])
        assert snapshot is state.minute_bindings["one"][day]
        assert snapshot.receipt and snapshot.contract == "CFFEX.IF2503"
        assert bound_minute_snapshot(state, "other", day, prev, selector, cutoffs[day]) is None
        with pytest.raises(BatchError, match="cutoff mismatch"):
            bound_minute_snapshot(
                state, "one", day, prev, selector, cutoffs[day] - timedelta(seconds=1)
            )
    assert calls == list(zip(days[1:], days[:-1], strict=True))


def test_minute_grid_uses_each_days_binding_and_rejects_alias_collisions():
    from test_batch_futures_v2 import BAR, LAKE_DAYS

    from joseph_mini.weight_types import DailySnapshot

    warmup, first, second = LAKE_DAYS[BAR]
    old, new = "CFFEX.IF2502", "CFFEX.IF2503"
    bindings = {}
    grid = {}
    expected = {}
    for day, prior, contract in ((first, warmup, old), (second, first, new)):
        cutoff = datetime.fromisoformat(shanghai(day.isoformat(), "09:30"))
        bindings[day] = DailySnapshot(day, prior, "CFFEX.IF*1", cutoff, contract)
        stamps = {cutoff.astimezone(UTC) + timedelta(minutes=5)}
        grid[CoverageCell(MINUTE, day, "CFFEX.IF", 5)] = stamps
        expected[CoverageCell(MINUTE, day, contract, 5)] = stamps
    assert bind_minute_grid(grid, bindings) == expected
    assert bind_minute_grid(grid, {}) == grid
    with pytest.raises(ValueError, match="duplicate incremental clock cell"):
        bind_minute_grid(grid | expected, bindings)


def _product_minute_clock(tmp_path, monkeypatch, mode, *, grid_symbol=None, error=None):
    import weight_stub
    import yaml
    from test_batch_futures_v2 import CAT, TERMS, configure_bundle
    from test_batch_weights import run
    from test_prepare_only_margin_fields import _prepare

    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, _, _ = configure_bundle(
        tmp_path,
        monkeypatch,
        minute_snapshot=mode == "manifest",
        contracts={CAT: ("CFFEX.IF2502",), TERMS: ("CFFEX.IF2502",)},
    )
    doc = yaml.safe_load(path.read_text())
    if mode == "pinned":
        from joseph_dal.verify import admit_receipt_file

        seed = tmp_path / "seed-bundle"
        doc = yaml.safe_load((seed / "config.yaml").read_text())
        from importlib import import_module

        from test_batch_futures_v2 import LAKE_DAYS

        from joseph_mini.batch import batch_sources
        from joseph_mini.batch_admission import AdmissionState
        from joseph_mini.batch_config import load_config

        cfg = load_config(seed / "config.yaml", start="2025-01-02", end="2025-01-03")
        providers, _ = batch_sources(cfg, [import_module(name) for name in cfg.plugins], None)
        cache = seed / "out-work/cache"
        state = AdmissionState(cfg, providers, seed, cache, {})
        state.admit_single(
            CAT, {CoverageCell(CAT, day, "CFFEX.IF") for day in LAKE_DAYS[CAT]}, seed / "catalog"
        )
        doc["dal"].pop("cache_dir")
        doc["dal"]["sources"][MINUTE] = ["sample-physical-minute"]
        doc["dal"]["revisions"] = {
            MINUTE: [
                str(path.parent)
                for path in (tmp_path / "minute-cache-bundle").rglob("receipt.json")
            ]
        }
        assert doc["dal"]["revisions"][MINUTE]
        for receipt in (seed / "out-work/cache").rglob("receipt.json"):
            cap = admit_receipt_file(receipt.parent, receipt.name).record.capability_id
            if cap != MINUTE:
                doc["dal"]["revisions"].setdefault(cap, []).append(str(receipt.parent))
    doc["strategies"][0]["params"].pop("primary_instrument")
    doc["strategies"][0]["params"].pop("products")
    doc["universe"] = {
        "symbols": [{"symbol": "CFFEX.IF*1"}],
        "filters": {"futures": {"min_volume": 0}},
    }
    doc["decision_cutoffs"] = {day: shanghai(day, "09:30") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(doc))
    calls = []
    resolve = FuturesUniverseFilter.resolve

    def counted(self, *args, **kwargs):
        calls.append(args[0])
        return resolve(self, *args, **kwargs)

    def demands(self, start, end):
        return [CoverageCell(MINUTE, day, "CFFEX.IF", 5) for day in self.sessions]

    seen = []

    def decide(self, as_of, view):
        if grid_symbol is not None:
            assert view.verified_clock == MINUTE
        for row in view.rows(MINUTE):
            seen.append(row["symbol"])
        from weight_stub import ZONE

        stamp = as_of.astimezone(ZONE).replace(tzinfo=None)
        self.decisions.append(
            {
                "decision_id": f"{stamp.date()}#{len(self.decisions)}",
                "trading_date": stamp.date(),
                "timestamp": stamp,
                "symbol": "CFFEX.IF",
                "weight": 0.6,
                "inputs": {},
            }
        )
        return [("CFFEX.IF", 0.6)]

    monkeypatch.setattr(weight_stub.WeightStub, "clock", MINUTE)
    monkeypatch.setattr(weight_stub.WeightStub, "demands", demands)
    monkeypatch.setattr(weight_stub.WeightStub, "decide", decide)
    monkeypatch.setattr(FuturesUniverseFilter, "resolve", counted)
    if grid_symbol is not None:
        # The seed run above uses a separate example-bars clock.
        def clock_request(self):
            return {
                CoverageCell(MINUTE, day, grid_symbol, 5): {
                    datetime.fromisoformat(shanghai(day.isoformat(), clock)).astimezone(UTC)
                    for clock in ("09:35", "15:00")
                }
                for day in self.sessions
            }, {"close"}

        monkeypatch.setattr(
            weight_stub.WeightStub, "incremental_clock_request", clock_request, raising=False
        )
    report = _prepare(tmp_path, path)
    assert report["status"] == "prepared", report.get("error")
    assert len(calls) == len(set(calls)) == 2
    calls.clear()
    if error:
        with pytest.raises(BatchError, match=error):
            run(tmp_path, path)
        assert not seen
        assert not (tmp_path / "out/run.json").exists()
        return
    result = run(tmp_path, path)
    assert len(calls) == len(set(calls)) == 2
    assert set(seen) == {"CFFEX.IF2502"}
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert {fill["symbol"] for fill in fills} == {"CFFEX.IF2502"}


@pytest.mark.parametrize("mode", ["manifest", "pinned"])
def test_product_minute_clock_uses_one_dal_decision_per_session(tmp_path, monkeypatch, mode):
    _product_minute_clock(tmp_path, monkeypatch, mode)


@pytest.mark.parametrize("mode", ["manifest", "pinned"])
@pytest.mark.parametrize("symbol", ["CFFEX.IF", "CFFEX.IF2502"])
def test_incremental_minute_grid_uses_the_bound_contract(tmp_path, monkeypatch, mode, symbol):
    _product_minute_clock(tmp_path, monkeypatch, mode, grid_symbol=symbol)


@pytest.mark.parametrize("symbol", ["CFFEX.IC", "CFFEX.IF2503"])
def test_incremental_minute_grid_rejects_unbound_symbols(tmp_path, monkeypatch, symbol):
    _product_minute_clock(
        tmp_path, monkeypatch, "manifest", grid_symbol=symbol, error="grid must cover"
    )


def test_product_minute_grid_rejects_late_close_before_deciding(tmp_path, monkeypatch):
    from joseph_mini import _clock_admission

    events = _clock_admission._merged_events

    def late_close(*args):
        for stamp, row in events(*args):
            clocks = dict(row.get("field_known_at", {}), close=stamp + timedelta(seconds=1))
            yield stamp, dict(row, field_known_at=clocks)

    monkeypatch.setattr(_clock_admission, "_merged_events", late_close)
    _product_minute_clock(
        tmp_path,
        monkeypatch,
        "pinned",
        grid_symbol="CFFEX.IF",
        error="required signal field .*late",
    )


@pytest.mark.parametrize("has_old_bar", [True, False])
def test_pinned_roll_keeps_old_execution_leg_optional_and_out_of_signal(
    tmp_path, monkeypatch, has_old_bar
):
    from importlib import import_module

    import yaml
    from test_batch_futures_v2 import BAR, LAKE_DAYS, configure_bundle

    from joseph_mini.batch import batch_sources
    from joseph_mini.batch_admission import AdmissionState, prepare_pinned_admissions
    from joseph_mini.batch_config import load_config
    from joseph_mini.weight_types import DailySnapshot

    configure_bundle(tmp_path, monkeypatch)
    path = tmp_path / "direct-minute-bundle.yaml"
    cfg = load_config(path, start="2025-01-02", end="2025-01-03")
    providers, _ = batch_sources(cfg, [import_module(name) for name in cfg.plugins], None)
    cache = tmp_path / "roll-cache"
    seed = AdmissionState(cfg, providers, tmp_path, cache, {})
    warmup, first, second = LAKE_DAYS[BAR]
    old, new = "CFFEX.IF2502", "CFFEX.IF2503"
    signal = {CoverageCell(MINUTE, first, old, 5), CoverageCell(MINUTE, second, new, 5)}
    exit_cell = CoverageCell(MINUTE, second, old, 5)
    seed.admit_single(MINUTE, signal | ({exit_cell} if has_old_bar else set()), tmp_path / "seed")
    doc = yaml.safe_load(path.read_text())
    doc["dal"] = {
        "sources": {MINUTE: doc["dal"]["sources"][MINUTE]},
        "revisions": {MINUTE: [str(p.parent) for p in cache.rglob("receipt.json")]},
    }
    path.write_text(yaml.safe_dump(doc))
    pinned = load_config(path, start="2025-01-02", end="2025-01-03")
    state = AdmissionState(pinned, providers, tmp_path, None, {})
    state.minute_bindings[pinned.strategies[0].id] = {
        day: DailySnapshot(
            day,
            prior,
            "CFFEX.IF*1",
            datetime.fromisoformat(shanghai(day.isoformat(), "09:30")),
            symbol,
        )
        for day, prior, symbol in ((first, warmup, old), (second, first, new))
    }
    instance = SimpleNamespace(
        strategy=SimpleNamespace(sessions=(first, second), warmup_dates=(warmup,)),
        uses_selector=True,
        demands={MINUTE: signal.copy()},
        minute_interval=5,
    )
    prepare_pinned_admissions(state, [instance], {}, work_dir=tmp_path / "admit")
    assert instance.demands[MINUTE] == signal
    state.scope_pinned(MINUTE, signal)
    if has_old_bar:
        state.scope_pinned(MINUTE, {exit_cell})
    else:
        with pytest.raises(BatchError, match="insufficient coverage"):
            state.scope_pinned(MINUTE, {exit_cell})
    with pytest.raises(BatchError, match="invalid scoped demand"):
        state.scope_pinned(MINUTE, {CoverageCell(MINUTE, first, new, 5)})
