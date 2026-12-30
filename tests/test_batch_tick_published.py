"""Published tick admission binds a trusted provider and checks its row identities."""

import json
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

import pytest
from joseph_api import RevisionFile, RevisionRecord, RevisionWindow
from joseph_dal import (
    AdmissionRequest,
    CapabilityDeclaration,
    CoverageCell,
    Window,
    discover_batch_providers,
    publish_revision,
)
from joseph_dal.coverage import Coverage
from joseph_dal.exceptions import DalHostError

from joseph_mini.batch_tick_published import PublishedTickDay, admit_published_tick_window

C = "example-ticks"
START = datetime(2026, 1, 2, 10, tzinfo=UTC)
SYMBOLS = frozenset(("EX.A", "EX.B"))
CELLS = frozenset(CoverageCell(C, START.date(), s) for s in SYMBOLS)


class Writer:
    def export(self, capability, window, out_dir):
        data = b"synthetic ticks"
        (out_dir / "ticks.bin").write_bytes(data)
        files = (RevisionFile(path="ticks.bin", size=len(data), digest=sha256(data).hexdigest()),)
        digest = RevisionRecord.compute_content_digest(C, "v1", "synthetic", files)
        return RevisionRecord(
            capability_id=C,
            schema_version="v1",
            source="synthetic",
            revision_id=digest,
            content_digest=digest,
            files=files,
            window=RevisionWindow(start=START.date(), end=START.date()),
        )


class Provider:
    provider_id = "fixture"
    source = "synthetic"
    transports = ("file",)
    published_only = True
    requires_expected_record = True
    tick_cell_v1 = True
    receipt_name = "receipt.json"
    capabilities = (
        CapabilityDeclaration(
            capability_id=C, schema_version="v1", source="synthetic", history_mode="by_date"
        ),
    )
    mode = "good"
    reads = 0
    coverage_reads = 0
    clock_overrides: ClassVar[dict[str, datetime]] = {}

    @staticmethod
    def compatible(revision):
        return revision.record.capability_id == C

    @staticmethod
    def coverage(revision):
        Provider.coverage_reads += 1
        return Coverage("synthetic", "v1", CELLS, True)

    @staticmethod
    def iter_events(revision, capability):
        Provider.reads += 1
        for seq, symbol in enumerate(sorted(SYMBOLS)):
            cell = CoverageCell(C, START.date(), symbol)
            row = {
                "symbol": symbol,
                "sequence": seq,
                "event_at": START,
                "received_at": START,
                "available_at": START,
                "trading_day": START.date(),
            }
            if seq == 1:
                row.update(Provider.clock_overrides)
            inner = cell
            if Provider.mode == "swap_consistent":
                other = next(s for s in SYMBOLS if s != symbol)
                inner = CoverageCell(C, START.date(), other)
                row["symbol"] = other
            if seq == 0 and Provider.mode == "copy":
                inner = CoverageCell(C, START.date(), symbol)
            if seq == 0 and Provider.mode == "swap":
                inner = CoverageCell(C, START.date(), next(s for s in SYMBOLS if s != symbol))
            if seq == 0 and Provider.mode == "forged":
                row["trading_day"] += timedelta(days=1)
            item = row if Provider.mode == "bare" else (inner, row)
            yield cell, row["received_at"], item


DAL_PROVIDERS = {"fixture": Provider}


def calendar(*, symbol, at):
    return at.date()


@pytest.fixture
def prepared(tmp_path):
    pytest.importorskip("joseph_trading_gw.checked")
    from inspect import signature

    from joseph_mini.oms.run_clock import RunClockQueue

    if "after_ticks" not in signature(RunClockQueue.drain).parameters:
        pytest.skip("requires clock group reconciliation")
    Provider.mode = "good"
    Provider.reads = 0
    Provider.coverage_reads = 0
    Provider.clock_overrides = {}
    root = tmp_path / "revision"
    pin = publish_revision(
        Writer(), C, Window(start=START.date(), end=START.date()), root, receipt_name="receipt.json"
    )
    (tmp_path / "pin.json").write_text(pin.model_dump_json())
    providers = discover_batch_providers([sys.modules[__name__]])
    request = AdmissionRequest(
        demands={C: CELLS},
        sources={C: ["fixture"]},
        providers=providers,
        work_dir=tmp_path / "work",
        base_dir=tmp_path,
        revisions={C: [Path("revision")]},
        expected_records={C: Path("pin.json")},
        declared_capabilities={C: Provider.capabilities[0]},
        read_policy="strict_local",
    )
    days = (PublishedTickDay(START.date(), START, START + timedelta(seconds=1), SYMBOLS),)
    return request, pin, days


def run(prepared, *, provider=Provider):
    request, pin, days = prepared
    return admit_published_tick_window(
        request,
        trusted_provider=provider,
        capability=C,
        expected_record=pin,
        days=days,
        encode=lambda row: json.dumps(row["symbol"]).encode(),
        trading_day_at=calendar,
    )


def test_published_window_admits_once_and_owns_schedule(prepared):
    result, source = run(prepared)
    assert result.window(C).scope == CELLS
    assert Provider.reads == 1
    source.schedule()
    cursor = source()
    assert len(cursor.next_group(until=START).ticks) == 2
    assert cursor.next_group(until=START) is None


@pytest.mark.parametrize("mode", ["swap", "swap_consistent", "copy", "bare"])
def test_published_window_rejects_swapped_or_unbound_provider_cell(prepared, mode):
    Provider.mode = mode
    with pytest.raises(DalHostError, match="revision decoding"):
        run(prepared)
    assert Provider.reads == 1


def test_published_window_rejects_forged_trading_day(prepared):
    Provider.mode = "forged"
    with pytest.raises(ValueError, match="published tick"):
        run(prepared)
    assert Provider.reads == 1


def test_untrusted_provider_and_policy_are_rejected_before_read(prepared):
    class Other(Provider):
        pass

    with pytest.raises(ValueError, match="trusted registered provider"):
        run(prepared, provider=Other)
    request, pin, days = prepared
    with pytest.raises(ValueError, match="strict-local"):
        run((replace(request, read_policy="local_first"), pin, days))
    assert Provider.reads == 0


def test_wrong_external_pin_is_rejected(prepared):
    request, pin, days = prepared
    wrong = pin.model_copy(update={"revision_id": "0" * 64})
    with pytest.raises(ValueError):
        run((request, wrong, days))
    assert Provider.reads == 0


def test_external_pin_mismatch_rejects_before_revision_read(prepared):
    request, pin, days = prepared
    wrong = pin.model_copy(update={"revision_id": "0" * 64, "content_digest": "0" * 64})
    with pytest.raises(ValueError, match="differs from external pin"):
        run((request, wrong, days))
    assert Provider.coverage_reads == 0
    assert Provider.reads == 0


def test_extra_admission_options_are_rejected_before_revision_read(prepared):
    request, pin, days = prepared
    modified = replace(request, provider_settings={"fixture": {"ignored": "value"}})
    with pytest.raises(ValueError, match="unsupported admission options"):
        run((modified, pin, days))
    assert Provider.coverage_reads == 0
    assert Provider.reads == 0


def test_request_snapshots_revision_paths_declarations_and_checked_pin(prepared, monkeypatch):
    import joseph_mini.batch_tick_published as module

    request, pin, days = prepared
    original = module.admit_capabilities

    def mutate_after_snapshot(bound):
        request.revisions[C][:] = [Path("different-revision")]
        request.providers["fixture"].capabilities.clear()
        request.declared_capabilities.clear()
        monkeypatch.setattr(Provider, "source", "changed")
        monkeypatch.setattr(Provider, "transports", ("live",))
        monkeypatch.setattr(Provider, "published_only", False)
        (request.base_dir / "pin.json").write_text("{}")
        return original(bound)

    monkeypatch.setattr(module, "admit_capabilities", mutate_after_snapshot)
    result, source = run((request, pin, days))
    assert result.window(C).expected_record == pin
    assert len(source.identities) == 1


@pytest.mark.parametrize("alias", ["inside", "symlink", "hardlink"])
def test_dal_original_pin_independence_is_preserved(prepared, alias):
    import os

    request, pin, days = prepared
    root = request.base_dir / "revision"
    receipt = root / "receipt.json"
    if alias == "inside":
        path = root / "independent.json"
        path.write_text(pin.model_dump_json())
    else:
        path = request.base_dir / "receipt-alias.json"
        if alias == "symlink":
            path.symlink_to(receipt)
        else:
            os.link(receipt, path)
    modified = replace(request, expected_records={C: path})
    with pytest.raises(ValueError, match="expected record"):
        run((modified, pin, days))
    assert Provider.coverage_reads == 0
    assert Provider.reads == 0


@pytest.mark.parametrize("mode", ["good", "swap_consistent"])
def test_scoped_decoder_preserves_outer_cell_binding(prepared, monkeypatch, mode):
    calls = []

    def scoped(revision, capability, *, cells):
        calls.append(cells)
        return Provider.iter_events(revision, capability)

    monkeypatch.setattr(Provider, "iter_events_scoped", staticmethod(scoped), raising=False)
    Provider.mode = mode
    if mode == "good":
        _, source = run(prepared)
        assert source.identities[0].symbols == SYMBOLS
    else:
        with pytest.raises(DalHostError, match="revision decoding"):
            run(prepared)
    assert calls == [CELLS]


def test_offline_session_provider_is_refused_before_revision_read(prepared, monkeypatch):
    monkeypatch.setattr(
        Provider, "offline_session", staticmethod(lambda **kwargs: None), raising=False
    )
    with pytest.raises(ValueError, match="offline sessions"):
        run(prepared)
    assert Provider.coverage_reads == 0


def segmented_calendar(*, symbol, at):
    assert symbol in SYMBOLS
    if START <= at <= START + timedelta(minutes=1):
        return START.date()
    if START + timedelta(minutes=3) <= at <= START + timedelta(minutes=4):
        return START.date()
    raise ValueError("clock outside trading session")


def run_segmented(prepared, *, resolve=segmented_calendar, encode=None):
    request, pin, days = prepared
    extended = (replace(days[0], end=START + timedelta(minutes=4)),)
    return admit_published_tick_window(
        request,
        trusted_provider=Provider,
        capability=C,
        expected_record=pin,
        days=extended,
        encode=encode or (lambda row: b"ok"),
        trading_day_at=resolve,
    )


@pytest.mark.parametrize("field", ["event_at", "received_at", "available_at"])
def test_published_tick_rejects_each_clock_in_session_gap(prepared, field):
    Provider.clock_overrides = {field: START + timedelta(minutes=2)}
    encoded = []
    with pytest.raises(ValueError, match="outside trading session"):
        run_segmented(prepared, encode=lambda row: encoded.append(row) or b"ok")
    assert not encoded


@pytest.mark.parametrize("field", ["event_at", "received_at", "available_at"])
def test_published_tick_rejects_each_clock_resolved_to_wrong_day(prepared, field):
    target = START + timedelta(seconds=10)
    Provider.clock_overrides = {field: target}

    def wrong_day(*, symbol, at):
        day = segmented_calendar(symbol=symbol, at=at)
        return day + timedelta(days=1) if at == target else day

    with pytest.raises(ValueError, match="row identity"):
        run_segmented(prepared, resolve=wrong_day)


def test_published_tick_validates_visible_clock_independently(prepared):
    event = START + timedelta(seconds=10)
    received = START + timedelta(seconds=20)
    available = START + timedelta(seconds=30)
    Provider.clock_overrides = {
        "event_at": event,
        "received_at": received,
        "available_at": available,
    }
    calls = []

    def recording(*, symbol, at):
        calls.append((symbol, at))
        return segmented_calendar(symbol=symbol, at=at)

    _, source = run_segmented(prepared, resolve=recording)
    source.schedule()
    assert calls[-4:] == [
        ("EX.B", event),
        ("EX.B", received),
        ("EX.B", available),
        ("EX.B", available),
    ]


def test_published_tick_rejects_wrong_day_for_visible_clock(prepared):
    calls = []

    def wrong_visible(*, symbol, at):
        calls.append((symbol, at))
        return START.date() + timedelta(days=1) if len(calls) == 8 else START.date()

    with pytest.raises(ValueError, match="row identity"):
        run_segmented(prepared, resolve=wrong_visible)
    assert len(calls) == 8


@pytest.mark.parametrize(
    "time",
    [
        START,
        START + timedelta(minutes=1),
        START + timedelta(minutes=3),
        START + timedelta(minutes=4),
    ],
)
def test_published_tick_accepts_exact_session_boundaries(prepared, time):
    Provider.clock_overrides = {"event_at": time, "received_at": time, "available_at": time}
    _, source = run_segmented(prepared)
    source.schedule()
    cursor = source()
    assert cursor.next_group(until=START) is not None
    if time != START:
        assert cursor.next_group(until=time).ticks[0].visible_at == time


def test_published_tick_accepts_delayed_visibility_in_later_session(prepared):
    Provider.clock_overrides = {
        "event_at": START + timedelta(minutes=1),
        "received_at": START + timedelta(minutes=3),
        "available_at": START + timedelta(minutes=4),
    }
    _, source = run_segmented(prepared)
    source.schedule()
    cursor = source()
    assert cursor.next_group(until=START) is not None
    assert cursor.next_group(until=START + timedelta(minutes=3)) is None
    tick = cursor.next_group(until=START + timedelta(minutes=4)).ticks[0]
    assert tick.visible_at == START + timedelta(minutes=4)
