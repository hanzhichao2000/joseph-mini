"""Synthetic fixed futures observations with distinct close and publication clocks."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
import test_batch_futures_v2 as futures
import weight_stub
import yaml
from joseph_dal import CapabilityDeclaration, CoverageCell, admit_memory
from test_batch_futures_v2 import BAR, CAT, TERMS, sample_row, stamped

from joseph_mini.batch import run_batch
from joseph_mini.batch_config import BatchConfig, load_config
from joseph_mini.batch_providers import BatchError, has_uncached_source
from joseph_mini.batch_results import read_results
from joseph_mini.daily_futures import contract_day_execution_events, plan_execution_inputs
from joseph_mini.trading.oms import OrderManager
from joseph_mini.trading.session_clock import PhysicalSession

DAY = date(2025, 1, 2)
SYMBOL = "CFFEX.IF2502"
CELL = CoverageCell(BAR, DAY, SYMBOL)
CLOSE = datetime(2025, 1, 2, 15, tzinfo=ZoneInfo("Asia/Shanghai"))
PUBLICATION = CLOSE + timedelta(hours=2)
LATE = PUBLICATION + timedelta(seconds=1)


def daily_row(at=PUBLICATION):
    row, _ = sample_row(BAR, DAY, SYMBOL)
    row.update(close=3001.0, extra={"tradable": True})
    return stamped(row, DAY, SYMBOL, SYMBOL, at)


def admission(*rows, arrival=PUBLICATION):
    class Source:
        provider_id = "synthetic"
        availability = "assumed_publication"
        declaration = CapabilityDeclaration(
            capability_id=BAR, source="synthetic", schema_version="1", history_mode="by_date"
        )
        allow_multiple_rows = True

        def rows(self, demand):
            for row in rows:
                yield CELL, arrival.astimezone(UTC), row

    source = Source()
    source.empty = frozenset() if rows else frozenset({CELL})
    return admit_memory({CELL}, source)


def test_confirmation_is_opt_in_and_inclusive():
    source = daily_row()
    source["availability"] = {"close": PUBLICATION}
    result = admission(source)
    with pytest.raises(BatchError, match="unavailable at close"):
        list(contract_day_execution_events(result, {CELL}))
    for at in (PUBLICATION, LATE):
        [(stamp, row)] = contract_day_execution_events(result, {CELL}, confirmation=at)
        assert stamp == datetime.fromisoformat(row["timestamp"]) == at
        assert datetime.fromisoformat(row["physical_close"]) == CLOSE
        assert row["source_timestamp"] == row["known_at"] == PUBLICATION
        assert row["availability"] == source["field_known_at"]
        assert source["availability"] == {"close": PUBLICATION}
        assert row["close"] == source["close"] != source["settle"]
    assert list(result.events()) == [(PUBLICATION, source)]


def test_strict_close_accepts_on_time_observation():
    result = admission(daily_row(CLOSE), arrival=CLOSE)
    [(stamp, row)] = contract_day_execution_events(result, {CELL})
    assert stamp == datetime.fromisoformat(row["timestamp"]) == CLOSE
    assert row["known_at"] == CLOSE


def test_confirmation_uses_actual_physical_session():
    end = CLOSE + timedelta(minutes=15)
    window = PhysicalSession(DAY, CLOSE.replace(hour=9), end, False)
    result = admission(daily_row(CLOSE), arrival=CLOSE)
    with pytest.raises(BatchError, match="unavailable at confirmation"):
        list(contract_day_execution_events(result, {CELL}, (window,), end))
    [(_, row)] = contract_day_execution_events(result, {CELL}, (window,), PUBLICATION)
    assert datetime.fromisoformat(row["physical_close"]) == end
    assert datetime.fromisoformat(row["start"]) == window.start


@pytest.mark.parametrize("at", [CLOSE - timedelta(seconds=1), CLOSE, CLOSE + timedelta(days=1)])
def test_confirmation_must_follow_close_on_trading_day(at):
    result = admission(daily_row(CLOSE), arrival=CLOSE)
    with pytest.raises(BatchError, match="unavailable at confirmation"):
        list(contract_day_execution_events(result, {CELL}, confirmation=at))


@pytest.mark.parametrize("count,reason", [(0, "missing"), (2, "duplicate")])
def test_exactly_one_physical_row_required(count, reason):
    result = admission(*(daily_row() for _ in range(count)))
    with pytest.raises(BatchError, match=f"{reason} future-bar"):
        list(contract_day_execution_events(result, {CELL}, confirmation=PUBLICATION))


@pytest.mark.parametrize(
    "field", ["timestamp", "known_at", "open", "high", "low", "close", "volume", "open_interest"]
)
def test_missing_execution_field_fails_closed(field):
    row = daily_row()
    del row[field]
    with pytest.raises(
        BatchError, match="unavailable at confirmation|missing or invalid daily row"
    ):
        list(contract_day_execution_events(admission(row), {CELL}, confirmation=PUBLICATION))


@pytest.mark.parametrize(
    "field",
    ["timestamp", "known_at", "open", "high", "low", "close", "volume", "open_interest", "extra"],
)
def test_late_row_or_execution_field_fails_closed(field):
    row = daily_row()
    row["availability"] = {"close": PUBLICATION}
    if field in ("timestamp", "known_at"):
        row[field] = LATE
    else:
        row["availability"][field] = LATE
        row["field_known_at"][field] = LATE
    with pytest.raises(BatchError, match="unavailable at confirmation"):
        list(contract_day_execution_events(admission(row), {CELL}, confirmation=PUBLICATION))


@pytest.mark.parametrize("confirmation", [None, PUBLICATION])
def test_late_dal_arrival_cannot_be_backdated(confirmation):
    result = admission(daily_row(CLOSE), arrival=LATE)
    with pytest.raises(BatchError, match="late execution event"):
        list(contract_day_execution_events(result, {CELL}, confirmation=confirmation))


def config(**options):
    dal = {
        "sources": {
            BAR: ["bars"],
            CAT: ["catalog"],
            TERMS: ["terms"],
            "trading-calendar": ["calendar"],
        },
        "providers": {"bars": {"cache": False}},
        **options.pop("dal", {}),
    }
    return BatchConfig.model_validate(
        {
            "start": DAY,
            "end": DAY,
            "portfolios": [{"id": "p", "klass": "EqualNotional"}],
            "accounts": [{"id": "a", "initial_capital": 100000}],
            "strategies": [{"id": "s", "klass": "Example", "portfolio": "p", "accounts": ["a"]}],
            "trading_gateway": {
                "params": {"fill_timing": "next_close", "bar_class": "daily", "participation": 1}
            },
            "dal": dal,
            **options,
        }
    )


def plan(cfg, *, timing="next_close", selector=False, clock=BAR):
    strategy = SimpleNamespace(
        primary_instrument=SYMBOL, additional_instruments=(), decision_timing=timing, clock=clock
    )
    plan_execution_inputs(cfg, strategy, ("CFFEX.IF",), (DAY,), selector, {BAR: {CELL}})


def test_options_are_explicit_and_preserve_default_serialization():
    default = config().model_dump()
    assert "close_confirmation_cutoffs" not in default
    assert "memory_future_bars" not in default["dal"]
    cfg = config(
        close_confirmation_cutoffs={DAY.isoformat(): PUBLICATION.isoformat()},
        dal={"memory_future_bars": True},
    )
    assert cfg.close_confirmation_cutoffs == {DAY: PUBLICATION}
    assert cfg.dal.memory_future_bars is True
    plan(cfg)
    with pytest.raises(ValueError, match="timezone-aware"):
        config(close_confirmation_cutoffs={DAY: PUBLICATION.replace(tzinfo=None)})
    with pytest.raises(ValueError, match="memory_future_bars"):
        config(dal={"memory_future_bars": "true"})


@pytest.mark.parametrize(
    "cutoffs", [{}, {DAY: PUBLICATION, DAY + timedelta(days=1): LATE + timedelta(days=1)}]
)
def test_confirmation_requires_exact_session_coverage(cutoffs):
    with pytest.raises(BatchError, match="one close confirmation per session"):
        plan(config(close_confirmation_cutoffs=cutoffs))


@pytest.mark.parametrize(
    "options",
    [{"close_confirmation_cutoffs": {DAY: PUBLICATION}}, {"dal": {"memory_future_bars": True}}],
)
@pytest.mark.parametrize(
    "strategy", [{"timing": "next_open"}, {"selector": True}, {"clock": "future-bar-minute"}]
)
def test_daily_options_require_fixed_next_close(options, strategy):
    with pytest.raises(BatchError, match="fixed daily next_close"):
        plan(config(**options), **strategy)


def uncached(**dal):
    cfg = config(dal=dal)
    providers = {
        name: SimpleNamespace(provider_id=name, provider=object())
        for name in ("bars", "calendar", "terms", "catalog")
    }
    return has_uncached_source(cfg, providers)


def test_mixed_cache_modes_require_explicit_memory_future_bars():
    with pytest.raises(BatchError, match="cannot mix"):
        uncached()
    assert uncached(memory_future_bars=True)


@pytest.mark.parametrize(
    "changes",
    [
        {"providers": {}},
        {"providers": {"bars": {"cache": False}, "calendar": {"cache": False}}},
        {"cache_dir": "cache"},
        {"sources": {BAR: ["bars"]}},
    ],
)
def test_memory_bars_require_isolated_unpinned_reference_sources(changes):
    with pytest.raises(BatchError, match="memory_future_bars"):
        uncached(memory_future_bars=True, **changes)


def test_memory_bars_cannot_pin_published_revisions():
    revisions = {cap: ["revision.json"] for cap in (BAR, CAT, TERMS, "trading-calendar")}
    with pytest.raises(BatchError, match="pinned revisions"):
        uncached(memory_future_bars=True, revisions=revisions)


def test_missing_contract_in_requested_scope_fails_before_yield():
    result = admission(daily_row())
    other = CoverageCell(BAR, DAY, "CFFEX.IF2503")
    events = contract_day_execution_events(result, {CELL, other}, confirmation=PUBLICATION)
    with pytest.raises(BatchError, match="missing future-bar for CFFEX.IF2503"):
        next(events)


@pytest.mark.parametrize("field", ["volume", "open", "extra", "open_interest"])
def test_strict_close_blocks_late_fields(field):
    row = daily_row(CLOSE)
    row["availability"] = {field: LATE}
    row["field_known_at"][field] = LATE
    with pytest.raises(BatchError, match="unavailable at close"):
        list(contract_day_execution_events(admission(row, arrival=CLOSE), {CELL}))


@pytest.mark.parametrize("field", ["symbol", "day"])
def test_malformed_identity_is_a_batch_error(field):
    row = daily_row()
    del row[field]
    with pytest.raises(BatchError, match="identity"):
        list(contract_day_execution_events(admission(row), {CELL}, confirmation=PUBLICATION))


def test_reject_separate_settlement_schedule():
    with pytest.raises(BatchError, match="without separate cutoffs"):
        plan(
            config(
                close_confirmation_cutoffs={DAY: PUBLICATION},
                session_close={DAY: CLOSE},
                settlement_cutoffs={DAY: LATE},
            )
        )


def test_revision_arrival_after_confirmation(monkeypatch):
    class LateStream:
        def peek(self):
            return LATE

        def next(self):
            return daily_row()

        def close(self):
            pass

    monkeypatch.setattr("joseph_mini.daily_futures.open_stream", lambda *args: LateStream())
    revision = SimpleNamespace(record=SimpleNamespace(revision_id="1"))
    scoped = SimpleNamespace(scope={CELL}, revision=revision, provider="sample")
    with pytest.raises(BatchError, match="late execution event"):
        list(
            contract_day_execution_events(
                SimpleNamespace(revisions=[scoped]), {CELL}, confirmation=PUBLICATION
            )
        )


@pytest.mark.parametrize(
    "options",
    [
        {"close_confirmation_cutoffs": {DAY: PUBLICATION}},
        {"dal": {"memory_future_bars": True}},
    ],
)
def test_observation_only_contract_cannot_create_an_extra_decision(options):
    strategy = SimpleNamespace(
        primary_instrument=SYMBOL,
        additional_instruments=(),
        decision_timing="next_close",
        clock=BAR,
    )
    other = CoverageCell(BAR, DAY, "CFFEX.IF2503")
    with pytest.raises(BatchError, match="exactly one fixed contract clock"):
        plan_execution_inputs(
            config(**options), strategy, ("CFFEX.IF",), (DAY,), False, {BAR: {CELL, other}}
        )


@pytest.fixture
def daily_batch(tmp_path, monkeypatch):
    days = ("2025-01-02", "2025-01-03")
    observed = []

    class DailyStrategy(weight_stub.WeightStub):
        clock = BAR
        decision_timing = "next_close"

        def demands(self, start, end):
            return [CoverageCell(BAR, day, SYMBOL) for day in self.sessions]

        def decide(self, as_of, view):
            [bar] = view.rows(self.clock)
            observed.append((as_of, bar["close"], bar["settle"]))
            stamp = as_of.astimezone(weight_stub.ZONE).replace(tzinfo=None)
            day = stamp.date()
            weight = self.weight if day == DAY else 0.0
            self.decisions.append(
                {
                    "decision_id": f"{day}#0",
                    "trading_date": day,
                    "timestamp": stamp,
                    "symbol": "IF",
                    "weight": weight,
                    "inputs": {},
                }
            )
            return [("IF", weight)]

    def sample(cap, day):
        row, at = sample_row(cap, day)
        if cap == BAR:
            row["close"] = 3001.0
            return row, at + timedelta(hours=2)
        # Catalog and terms must already be known when the order is submitted.
        return row, at - timedelta(days=1)

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", DailyStrategy)
    monkeypatch.setattr(futures, "sample_row", sample)
    path, calls = futures.configure(tmp_path, monkeypatch)
    doc = yaml.safe_load(path.read_text())
    doc["accounts"][0]["fractional_diagnostic"] = False
    doc["trading_sessions"] = {
        "timezone": "Asia/Shanghai",
        "windows": [{"start": "09:30", "end": "11:30"}, {"start": "13:00", "end": "15:00"}],
    }
    doc["close_confirmation_cutoffs"] = {d: futures.shanghai(d, "17:00") for d in days}
    dal = doc["dal"]
    dal["sources"] = {cap: dal["sources"][cap] for cap in (CAT, TERMS, BAR, "trading-calendar")}

    def run(
        *,
        cached=False,
        change=None,
        decision_cutoffs=None,
        post_close="17:00",
        prepare=False,
        missing_terms=False,
    ):
        class Source:
            provider_id = "memory-bars"
            availability = "assumed_publication"
            declaration = CapabilityDeclaration(
                capability_id=BAR, source=provider_id, schema_version="2", history_mode="by_date"
            )

            def rows(self, demand):
                for cell in sorted(demand, key=lambda c: c.day):
                    row, at = sample(BAR, cell.day)
                    stamp_bar(row, cell.day, SYMBOL, SYMBOL, at)
                    yield cell, at, row

        class MemoryBars:
            memory_batch = True
            provider_id = Source.provider_id
            cache_default = False
            transports = ("live",)
            replay_policy = "idempotent_refetch"
            capabilities = (Source.declaration,)

            def memory_sources(self, capability, settings):
                return Source()

        def stamp_bar(row, day, symbol, subject, stamp):
            stamped(row, day, symbol, subject, stamp)
            if change and "close" in row and day == DAY + timedelta(days=1):
                change(row, stamp)
            return row

        monkeypatch.setattr(futures, "stamped", stamp_bar)

        if not cached:
            monkeypatch.setitem(weight_stub.DAL_PROVIDERS, Source.provider_id, MemoryBars)
            dal.pop("cache_dir", None)
            dal.update(memory_future_bars=True, providers={Source.provider_id: {"cache": False}})
            dal["sources"][BAR] = [Source.provider_id]
        doc["trading_gateway"]["params"].update(
            bar_class="daily", participation=1, post_close_time=post_close
        )
        doc["decision_cutoffs"] = (
            decision_cutoffs
            if decision_cutoffs is not None
            else doc["close_confirmation_cutoffs"].copy()
        )
        if missing_terms:
            del dal["sources"][TERMS]
        path.write_text(yaml.safe_dump(doc))
        cfg = load_config(path, start=days[0], end=days[1])
        if prepare:
            report = run_batch(cfg, base_dir=tmp_path, date_source="cli", prepare_only=True)
            return report, {cell.symbol for cap, cells in calls if cap == BAR for cell in cells}
        output = tmp_path / "out" if cached else None
        result = run_batch(cfg, base_dir=tmp_path, date_source="cli", output=output)
        if cached:
            result = read_results(output)
        return result.instances["strategy-1"].tables

    return run, observed


@pytest.fixture
def physical_batch(daily_batch, monkeypatch):
    # Key by symbol so DAL can admit a row with an absent or inconsistent subject.
    provider = weight_stub.DAL_PROVIDERS["sample-" + BAR]

    def key(row):
        return CoverageCell(BAR, date.fromisoformat(str(row["day"])), row["symbol"])

    monkeypatch.setitem(
        weight_stub.DAL_PROVIDERS, provider.provider_id, replace(provider, cell_key=key)
    )
    fills = []
    apply_fill = OrderManager.apply_fill

    def record_fill(manager, fill):
        fills.append(fill.fill_price)
        return apply_fill(manager, fill)

    monkeypatch.setattr(OrderManager, "apply_fill", record_fill)
    return *daily_batch, fills


@pytest.mark.parametrize("cached", [False, True], ids=["memory", "cached"])
@pytest.mark.parametrize("subject", [True, False])
def test_fixed_field_known_at_only_accepts_published_identity(physical_batch, cached, subject):
    run, observed, fills = physical_batch

    def change(row, at):
        if subject:
            row["field_known_at"]["subject"] = at
        else:
            del row["subject"]

    run(cached=cached, change=change)
    assert len(observed) == 2
    assert fills == [3001.0]


@pytest.mark.parametrize("cached", [False, True], ids=["memory", "cached"])
@pytest.mark.parametrize(
    "problem",
    [
        "product",
        "no-subject-product",
        "subject",
        "symbol",
        "day",
        "late",
        "naive",
        "null",
        "malformed",
    ],
)
def test_fixed_field_known_at_only_rejects_before_decision_and_fill(
    physical_batch, cached, problem
):
    run, observed, fills = physical_batch

    def change(row, at):
        if problem in ("product", "no-subject-product"):
            row["product"] = "CFFEX.IH"
            if problem == "no-subject-product":
                del row["subject"]
        elif problem == "day":
            row["day"] = DAY.isoformat()
        elif problem in ("subject", "symbol"):
            row[problem] = "CFFEX.IF2503"
        else:
            row["field_known_at"]["subject"] = {
                "late": at + timedelta(seconds=1),
                "naive": at.replace(tzinfo=None),
                "null": None,
                "malformed": "not-a-time",
            }[problem]

    with pytest.raises(BatchError):
        run(cached=cached, change=change)
    assert all(at == PUBLICATION for at, _, _ in observed)
    assert not fills


@pytest.mark.parametrize("cached", [False, True], ids=["memory", "cached"])
@pytest.mark.parametrize("dual", [False, True])
def test_batch_next_close_confirmation(daily_batch, cached, dual):
    run, observed = daily_batch

    def both_clocks(row, at):
        row["availability"] = row["field_known_at"].copy()

    tables = run(cached=cached, change=both_clocks if dual else None)
    assert observed == [(PUBLICATION + timedelta(days=i), 3001.0, 3000.0) for i in range(2)]
    [fill] = tables["fills"].to_pylist()
    assert fill["submitted_at"] == "2025-01-02T17:00:00"
    assert fill["filled_at"] == "2025-01-03T17:00:00"
    assert fill["fill_price"] == 3001.0
    [settlement] = [r for r in tables["ledger"].to_pylist() if r["entry_type"] == "SETTLEMENT"]
    assert settlement["timestamp"] == fill["filled_at"]
    assert settlement["amount"] == -300.0


@pytest.mark.parametrize("cached", [False, True], ids=["memory", "cached"])
@pytest.mark.parametrize(
    "problem",
    [
        "subject",
        "product",
        "symbol",
        "late",
        "conflict",
        "late-subject",
        "subject-conflict",
        "missing-product",
        "late-settle",
    ],
)
def test_batch_rejects_invalid_physical_bar(daily_batch, cached, problem):
    run, observed = daily_batch

    def change(row, at):
        row["availability"] = row["field_known_at"].copy()
        if problem == "subject":
            row["subject"] = "CFFEX.IF2503"
        elif problem == "missing-product":
            del row["product"]
        elif problem == "product":
            row["product"] = "CFFEX.IH"
        elif problem == "symbol":
            row["symbol"] = "CFFEX.IF2503"
        elif problem == "conflict":
            row["availability"]["close"] = at - timedelta(seconds=1)
        elif problem == "subject-conflict":
            row["availability"]["subject"] = at
            row["field_known_at"]["subject"] = at - timedelta(seconds=1)
        else:
            field = {"late-subject": "subject", "late-settle": "settle", "late": "close"}[problem]
            row["availability"][field] = row["field_known_at"][field] = at + timedelta(seconds=1)

    with pytest.raises(BatchError):
        run(cached=cached, change=change)
    assert all(at == PUBLICATION for at, _, _ in observed)


@pytest.mark.parametrize("field", ["close", "settle"])
@pytest.mark.parametrize("delta", [0.0, -1.0])
def test_batch_rejects_late_v2_field_before_decision(daily_batch, field, delta):
    run, observed = daily_batch

    def change(row, at):
        row["field_known_at"][field] = at + timedelta(seconds=1)
        row[field] += delta

    with pytest.raises(BatchError):
        run(change=change)
    assert all(at == PUBLICATION for at, _, _ in observed)


def test_batch_rejects_conflicting_field_clocks(daily_batch):
    run, _ = daily_batch

    def change(row, at):
        row["availability"] = {"close": at - timedelta(seconds=1)}

    with pytest.raises(BatchError):
        run(change=change)


@pytest.mark.parametrize(
    "options",
    [
        {
            "decision_cutoffs": {
                "2025-01-02": PUBLICATION.isoformat(),
                "2025-01-03": futures.shanghai("2025-01-03", "16:00"),
            }
        },
        {"decision_cutoffs": {"2025-01-02": PUBLICATION.isoformat()}},
        {"post_close": "15:00"},
    ],
    ids=["decision-time", "decision-coverage", "gateway-time"],
)
def test_batch_rejects_mismatched_confirmation_clocks(daily_batch, options):
    run, _ = daily_batch
    with pytest.raises(BatchError):
        run(**options)


@pytest.mark.parametrize("source", ["field_known_at", "availability"])
@pytest.mark.parametrize("problem", ["missing", "naive"])
def test_reject_incomplete_or_naive_field_clocks(source, problem):
    row = daily_row()
    clocks = row.pop("field_known_at")
    if problem == "missing":
        clocks.pop("close")
    else:
        clocks["close"] = PUBLICATION.replace(tzinfo=None)
    row[source] = clocks
    with pytest.raises(BatchError, match="daily field clock"):
        list(contract_day_execution_events(admission(row), {CELL}, confirmation=PUBLICATION))


def test_confirmation_requires_settlement():
    row = daily_row()
    row.pop("settle")
    with pytest.raises(BatchError, match="settlement unavailable"):
        list(contract_day_execution_events(admission(row), {CELL}, confirmation=PUBLICATION))


@pytest.mark.parametrize("missing", [False, True])
def test_fixed_daily_preparation_terms_source(daily_batch, missing):
    run, observed = daily_batch
    report, symbols = run(cached=True, prepare=True, missing_terms=missing)
    assert observed == []
    if missing:
        assert report["status"] == "partial"
        assert "execution-terms" in report["error"]
        assert not symbols
        stages = {s["name"]: s["status"] for s in report["stages"]}
        assert stages["calendar-planning"] == "completed"
        assert stages["execution-cost-admission"] == "failed"
        assert stages["demand-admission"] == "unresolved"
        assert "trading-calendar" in report["capabilities"]
    else:
        assert report["status"] == "prepared"
        assert symbols == {SYMBOL}
        assert TERMS in report["capabilities"]


def test_fixed_daily_execution_requires_terms_source(daily_batch):
    run, observed = daily_batch
    with pytest.raises(BatchError, match="execution-terms"):
        run(cached=True, missing_terms=True)
    assert observed == []


def test_research_next_open_preserves_late_daily_confirmation(monkeypatch, tmp_path):
    from test_daily_dynamic_roll import _open_row

    from joseph_mini import batch_admission
    from joseph_mini.daily_futures import OPEN_CAPABILITY, dynamic_execution_points

    result = admission(daily_row())
    opening = _open_row(DAY, SYMBOL, capacity=10)

    class State:
        def admit_cached(self, capability, cells, **kwargs):
            return "fixture", result if capability == BAR else opening

    def merged(capability, admitted, cells):
        assert capability == OPEN_CAPABILITY
        yield datetime.fromisoformat(opening["timestamp"]), opening

    monkeypatch.setattr(batch_admission, "_merged_events", merged)
    monkeypatch.setattr(batch_admission, "_read_provenance", lambda *args: {})
    window = PhysicalSession(DAY, CLOSE.replace(hour=9, minute=30), CLOSE, False)
    cfg = SimpleNamespace(
        dal=SimpleNamespace(research_inputs=object()),
        settlement_cutoffs={DAY: PUBLICATION},
        decision_cutoffs={DAY: PUBLICATION + timedelta(minutes=5)},
    )

    def run():
        return dynamic_execution_points(
            DAY,
            {SYMBOL},
            cfg,
            {},
            State(),
            tmp_path,
            None,
            {},
            tmp_path,
            [],
            daily_close=False,
            contract_day=True,
            settled_open=True,
            windows=(window,),
        )

    points = run()
    confirmed = [row for stamp, row in points if stamp == PUBLICATION]
    assert len(confirmed) == 1
    assert datetime.fromisoformat(confirmed[0]["physical_close"]) == CLOSE
    cfg.settlement_cutoffs = {DAY: PUBLICATION - timedelta(seconds=1)}
    with pytest.raises(BatchError, match="unavailable at confirmation"):
        run()
    cfg.settlement_cutoffs = {DAY: PUBLICATION}
    cfg.decision_cutoffs = {DAY: PUBLICATION - timedelta(seconds=1)}
    with pytest.raises(BatchError, match="unavailable at confirmation"):
        run()
    cfg.dal.research_inputs = None
    with pytest.raises(BatchError, match="unavailable at close"):
        run()
