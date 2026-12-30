"""Synthetic fixed futures observations with distinct close and publication clocks."""

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from joseph_dal import CapabilityDeclaration, CoverageCell, admit_memory
from test_batch_futures_v2 import BAR, CAT, TERMS, sample_row, stamped

from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_providers import BatchError, has_uncached_source
from joseph_mini.daily_futures import contract_day_execution_events, plan_execution_inputs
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
        assert row["availability"] == source["availability"]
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
