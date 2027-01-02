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


def test_account_cutoff_aggregation_matches_original_scan():
    from datetime import date

    from joseph_mini.batch import _account_day_cutoffs

    first, second, third = (date(2025, 1, n) for n in (2, 3, 6))
    early = datetime.fromisoformat(shanghai(first.isoformat(), "08:30"))
    late = early + timedelta(hours=1)
    bindings = ["a", "a", "b", "a", "c"]
    raw = {
        0: {first: late, second: None},
        1: {first: early, third: late},
        2: {first: early - timedelta(hours=1), second: early},
        3: {first: None, second: None},
        4: {},
    }
    original = {
        index: {
            day: min(
                (
                    stamp
                    for other, stamps in raw.items()
                    for other_day, stamp in stamps.items()
                    if other_day == day and bindings[other] == bindings[index] and stamp is not None
                ),
                default=None,
            )
            for day in mapping
        }
        for index, mapping in raw.items()
    }
    before = {index: stamps.copy() for index, stamps in raw.items()}
    earliest = _account_day_cutoffs(
        (bindings[index], day, stamp)
        for index, mapping in raw.items()
        for day, stamp in mapping.items()
    )
    grouped = {
        index: {day: earliest[bindings[index], day] for day in mapping}
        for index, mapping in raw.items()
    }
    assert grouped == original
    assert grouped[0] == {first: early, second: None}
    assert grouped[1] == {first: early, third: late}
    assert grouped[2][first] == early - timedelta(hours=1)
    assert grouped[4] == {}
    assert raw == before  # Individual decision clocks remain untouched.

    # Run scheduling only includes workers present on that day.
    active = {0: late, 2: early - timedelta(hours=1), 3: None}
    run_earliest = _account_day_cutoffs(
        (bindings[index], first, stamp) for index, stamp in active.items()
    )
    assert {index: run_earliest[bindings[index], first] for index in active} == {
        index: min(
            (
                stamp
                for other, stamp in active.items()
                if bindings[other] == bindings[index] and stamp is not None
            ),
            default=None,
        )
        for index in active
    }
    assert run_earliest["a", first] == late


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


def _product_minute_clock(
    tmp_path,
    monkeypatch,
    mode,
    *,
    grid_symbol=None,
    error=None,
    contracts=None,
    cutoff="09:30",
    expected=("CFFEX.IF2502",),
    prepare_error=None,
):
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
        contracts=contracts or {CAT: ("CFFEX.IF2502",), TERMS: ("CFFEX.IF2502",)},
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
    doc["decision_cutoffs"] = {day: shanghai(day, cutoff) for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(doc))
    calls = []
    resolve = FuturesUniverseFilter.resolve

    def counted(self, *args, **kwargs):
        calls.append(args[0])
        return resolve(self, *args, **kwargs)

    def demands(self, start, end):
        return [CoverageCell(MINUTE, day, "CFFEX.IF", 5) for day in self.sessions]

    seen = {}

    def decide(self, as_of, view):
        if grid_symbol is not None:
            assert view.verified_clock == MINUTE
        for row in view.rows(MINUTE):
            seen.setdefault(str(row["day"]), set()).add(row["symbol"])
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
    if prepare_error:
        assert report["status"] != "prepared"
        assert prepare_error in report["error"]
        with pytest.raises(BatchError, match="CFFEX.IF2502.*2025-01-03|2025-01-03.*CFFEX.IF2502"):
            run(tmp_path, path)
        return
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
    assert seen == {"2025-01-02": {expected[0]}, "2025-01-03": {expected[-1]}}
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    assert {fill["symbol"] for fill in fills} == set(expected)
    return result.instances["strategy-1"].tables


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
    initial = CoverageCell(MINUTE, first, "CFFEX.IF2506", 5)
    seed.admit_single(
        MINUTE, signal | {initial} | ({exit_cell} if has_old_bar else set()), tmp_path / "seed"
    )
    doc = yaml.safe_load(path.read_text())
    doc["dal"] = {
        "sources": {MINUTE: doc["dal"]["sources"][MINUTE]},
        "revisions": {MINUTE: [str(p.parent) for p in cache.rglob("receipt.json")]},
    }
    doc["strategies"][0]["prepare_coverage"] = [initial.symbol]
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
    state.scope_pinned(MINUTE, {initial})
    if has_old_bar:
        state.scope_pinned(MINUTE, {exit_cell})
    else:
        with pytest.raises(BatchError, match="insufficient coverage"):
            state.scope_pinned(MINUTE, {exit_cell})
    with pytest.raises(BatchError, match="invalid scoped demand"):
        state.scope_pinned(MINUTE, {CoverageCell(MINUTE, first, new, 5)})


def test_minute_binding_ignores_unselected_contract_at_execution(tmp_path, monkeypatch):
    from test_batch_futures_v2 import BAR, CONTRACTS

    def replay(label, contracts):
        root = tmp_path / label
        root.mkdir()
        with monkeypatch.context() as patch:
            return _product_minute_clock(
                root, patch, "manifest", contracts=contracts, cutoff="08:30", grid_symbol="CFFEX.IF"
            )

    # Only the selected contract has minutes in the first run. Both have daily history.
    sparse = replay("sparse", {BAR: CONTRACTS})
    full = replay("full", {BAR: CONTRACTS, MINUTE: CONTRACTS})
    for name in ("orders", "fills", "positions", "daily", "ledger"):
        assert sparse[name].equals(full[name]), name


@pytest.mark.parametrize("missing_old", [False, True])
def test_minute_binding_roll_keeps_old_leg_out_of_signal(tmp_path, monkeypatch, missing_old):
    import test_batch_futures_v2 as fixture

    from joseph_mini.batch_weight_replay import BatchDayPlanner

    old, new = fixture.CONTRACTS
    sample = fixture.sample_row

    def rolled(cap, day, symbol=old):
        row, stamp = sample(cap, day, symbol)
        if cap == fixture.BAR and symbol == new and day.isoformat() == "2025-01-02":
            row["volume"] = 200.0
        return row, stamp

    requests = []
    execute = BatchDayPlanner.execution_bars

    def record(self, day, contracts, *args, **kwargs):
        requests.append((day.isoformat(), set(contracts)))
        return execute(self, day, contracts, *args, **kwargs)

    if missing_old:
        write = fixture._write_bundle

        def missing(path, roles):
            roles[MINUTE]["scope"] = [
                cell
                for cell in roles[MINUTE]["scope"]
                if (cell["day"], cell["symbol"]) != ("2025-01-03", old)
            ]
            return write(path, roles)

        monkeypatch.setattr(fixture, "_write_bundle", missing)

    monkeypatch.setattr(fixture, "sample_row", rolled)
    monkeypatch.setattr(BatchDayPlanner, "execution_bars", record)
    tables = _product_minute_clock(
        tmp_path,
        monkeypatch,
        "manifest",
        cutoff="08:30",
        contracts={fixture.BAR: fixture.CONTRACTS, MINUTE: fixture.CONTRACTS},
        expected=(old, new),
        grid_symbol="CFFEX.IF",
        prepare_error="2025-01-03: selected ['CFFEX.IF2503'], possible carry ['CFFEX.IF2502']"
        if missing_old
        else None,
    )
    if missing_old:
        return
    assert requests == [("2025-01-02", {old}), ("2025-01-03", {old, new})]
    assert {row["symbol"] for row in tables["fills"].to_pylist()} == {old, new}


def test_bound_minutes_retain_only_possible_and_declared_legs_through_expiry(tmp_path, monkeypatch):
    from datetime import date

    from joseph_mini import batch_futures_v2
    from joseph_mini.batch_weight_replay import _prepare_bound_minutes

    first, roll, last, after = (date(2025, 1, n) for n in (2, 3, 6, 7))
    old, new, recent, declared = ("CFFEX.IF" + m for m in ("2501", "2502", "2503", "2506"))
    calls = []

    def clocks(instance, state, root, cache, days, physical, decisions):
        (day,) = days
        calls.append(physical[day])
        return {(day, name): decisions[day] - timedelta(minutes=5) for name in physical[day]}

    monkeypatch.setattr(batch_futures_v2, "_host_opening_cutoffs", clocks)
    terms = SimpleNamespace(
        bind_opening_cutoffs=lambda opens: None,
        validate=lambda day, name, at: {"maturity_date": last if name == old else after},
    )
    maturities = {}
    for day, name in ((first, old), (roll, new), (last, recent), (after, recent)):
        decision = datetime.fromisoformat(shanghai(day.isoformat(), "09:35"))
        _prepare_bound_minutes(
            SimpleNamespace(
                strategy=SimpleNamespace(primary_instrument="CFFEX.IF*1"),
                bound_minute_open=True,
                minute_interval=5,
            ),
            None,
            tmp_path,
            None,
            terms,
            day,
            decision,
            {name},
            [declared],
            maturities,
        )
    assert calls == [
        {old, declared},
        {old, new, declared},
        {old, new, recent, declared},
        {new, recent, declared},
    ]


def test_opening_clocks_follow_positions_and_pending_orders_independently():
    from datetime import date

    from joseph_mini.batch_futures_v2 import _minute_openings
    from joseph_mini.batch_weight_replay import _carried_contracts

    day = date(2025, 1, 2)
    old, chosen, other = "CFFEX.IF2501", "CFFEX.IF2502", "CFFEX.IC2503"
    decision = datetime.fromisoformat(shanghai(day.isoformat(), "09:35"))
    held = SimpleNamespace(symbol=old, quantity=2)

    def bar(symbol, end):
        return end, {"day": day, "symbol": symbol, "timestamp": end, "interval": 5}

    stream = [
        bar(old, decision - timedelta(minutes=10)),
        bar(chosen, decision),
        bar(other, decision - timedelta(hours=1)),
    ]
    for positions, pending in (([held], set()), ([], {old}), ([held], {old})):
        required = {chosen} | _carried_contracts(positions, pending)
        cells = {CoverageCell(MINUTE, day, name, 5) for name in required}
        assert _minute_openings(stream, cells, 5, {day: decision}) == {
            (day, old): decision - timedelta(minutes=15),
            (day, chosen): decision - timedelta(minutes=5),
        }
        with pytest.raises(BatchError, match="missing opening bar for CFFEX.IF2501"):
            _minute_openings(
                stream[1:] + [bar(old, decision + timedelta(minutes=5))], cells, 5, {day: decision}
            )
    assert not _carried_contracts([], set())


@pytest.mark.parametrize("member_terms", [False, True])
def test_bound_instances_share_funding_but_open_at_their_own_minutes(
    tmp_path, monkeypatch, member_terms
):
    import weight_stub
    import yaml
    from test_batch_futures_v2 import BAR, CONTRACTS, configure_bundle
    from test_batch_weights import run
    from test_prepare_only_margin_fields import _prepare

    monkeypatch.setattr(weight_stub.WeightStub, "decision_timing", "next_open")
    path, _, _ = configure_bundle(
        tmp_path,
        monkeypatch,
        minute_snapshot=True,
        contracts={BAR: CONTRACTS, MINUTE: CONTRACTS},
        first_minutes={CONTRACTS[1]: "09:45"},
    )
    doc = yaml.safe_load(path.read_text())
    doc["universe"] = {"plugins": ["futures"], "filters": {"futures": {"min_volume": 0}}}
    doc["decision_cutoffs"] = {day: shanghai(day, "08:30") for day in ("2025-01-02", "2025-01-03")}
    # Exercise the per-member callback separately from the ordinary catalog path.
    if member_terms:
        from joseph_mini.futures_terms import FuturesTerms

        def admit_day(self, day, symbols, at):
            expected = "09:35" if symbols == {CONTRACTS[0]} else "09:45"
            assert at == datetime.fromisoformat(shanghai(day.isoformat(), expected))

        monkeypatch.setattr(FuturesTerms, "admit_day", admit_day, raising=False)
        monkeypatch.setattr(
            FuturesTerms, "prepare_candidates", lambda self, day: set(), raising=False
        )
    template = doc["strategies"][0]
    doc["strategies"] = [
        {
            **template,
            "id": f"leg-{i}",
            "params": {"primary_instrument": f"CFFEX.IF*{i}", "products": ["CFFEX.IF"]},
        }
        for i in (1, 2)
    ]
    path.write_text(yaml.safe_dump(doc))
    monkeypatch.setattr(weight_stub.WeightStub, "clock", MINUTE)
    monkeypatch.setattr(
        weight_stub.WeightStub,
        "demands",
        lambda self, start, end: [
            CoverageCell(MINUTE, day, "CFFEX.IF", 5) for day in self.sessions
        ],
    )
    seen = {}

    def decide(self, as_of, view):
        for row in view.rows(MINUTE):
            seen.setdefault(self.primary_instrument, set()).add(row["symbol"])
        return []

    monkeypatch.setattr(weight_stub.WeightStub, "decide", decide)
    report = _prepare(tmp_path, path)
    assert report["status"] == "prepared", report.get("error")
    run(tmp_path, path)
    assert seen == {"CFFEX.IF*1": {CONTRACTS[0]}, "CFFEX.IF*2": {CONTRACTS[1]}}


def test_failed_roll_retains_demand_until_last_exit():
    from test_batch_next_open import engine_bar, engine_day, make_engine

    from joseph_mini.batch_weight_replay import _carried_contracts

    old, new = "CFFEX.IF2502", "CFFEX.IF2503"
    engine = make_engine(capital=1000, gateway_inputs={"participation": 0.5})
    pending = engine_day(
        engine, 1, [(old, 2, {old}, {old: engine_bar(1, "15:00", old)})], [], symbols=(old, new)
    )
    assert not pending.positions
    assert _carried_contracts(pending.positions, engine.unfinished_contracts) == {old}
    entry = engine_day(
        engine,
        2,
        [(old, 2, {old}, {old: engine_bar(2, stamp, old)}) for stamp in ("09:35", "10:00")],
        [],
        symbols=(old, new),
    )
    previous = entry
    for day in (3, 4, 5):
        assert old in _carried_contracts(previous.positions, engine.unfinished_contracts)

        def bars(stamp, day=day):
            return {
                old: engine_bar(day, stamp, old).model_copy(
                    update={"volume": 0.0 if day < 5 else 100.0}
                ),
                new: engine_bar(day, stamp, new),
            }

        previous = engine_day(
            engine,
            day,
            [(new, 2, {old, new}, bars(stamp)) for stamp in ("09:35", "10:00")],
            [],
            symbols=(old, new),
        )
    assert old not in _carried_contracts(previous.positions, engine.unfinished_contracts)
