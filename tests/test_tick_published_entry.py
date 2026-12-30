"""The batch admission seam accepts only an explicitly trusted published provider."""

import json
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from joseph_api import RevisionFile, RevisionRecord, RevisionWindow
from joseph_dal import (
    CapabilityDeclaration,
    CoverageCell,
    Window,
    discover_batch_providers,
    publish_revision,
)
from joseph_dal.coverage import Coverage

from joseph_mini.batch import (
    BatchError,
    _admit_bound_published_ticks,
    _build_published_tick_request,
    _TickCalendarBinding,
)
from joseph_mini.batch_config import BatchConfig, DalConfig
from joseph_mini.batch_tick_admission import TickReplayConfig

CAP = "sample-ticks"
SYMBOL = "CFFEX.IF2502"
DAY = date(2025, 1, 2)
AT = datetime(2025, 1, 2, 10, tzinfo=UTC)
CELL = CoverageCell(CAP, DAY, SYMBOL)
DATA = json.dumps({"symbol": SYMBOL, "sequence": 0, "clock": AT.isoformat()}).encode()


def record(data):
    files = (RevisionFile(path="input.json", size=len(data), digest=sha256(data).hexdigest()),)
    digest = RevisionRecord.compute_content_digest(CAP, "v1", "test", files)
    return RevisionRecord(
        capability_id=CAP,
        schema_version="v1",
        source="test",
        revision_id=digest,
        content_digest=digest,
        files=files,
        window=RevisionWindow(start=DAY, end=DAY),
    )


class Writer:
    def export(self, capability, window, out_dir):
        (out_dir / "input.json").write_bytes(DATA)
        return record(DATA)


class PublishedProvider:
    provider_id = "sample"
    source = "test"
    transports = ("file",)
    published_only = True
    requires_expected_record = True
    tick_cell_v1 = True
    receipt_name = "receipt.json"
    capabilities = (
        CapabilityDeclaration(
            capability_id=CAP, schema_version="v1", source="test", history_mode="by_date"
        ),
    )

    @staticmethod
    def compatible(revision):
        return revision.record == record(DATA)

    @staticmethod
    def coverage(revision):
        row = json.loads(revision.read_bytes("input.json"))
        if row != json.loads(DATA):
            raise ValueError("invalid row")
        return Coverage("test", "v1", frozenset((CELL,)), True)

    @staticmethod
    def iter_events(revision, requested):
        row = json.loads(revision.read_bytes("input.json"))
        if requested != CAP or row != json.loads(DATA):
            raise ValueError("invalid row")
        row.update(event_at=AT, received_at=AT, available_at=AT, trading_day=DAY)
        yield CELL, AT, (CELL, row)


def inputs(tmp_path):
    expected = record(DATA)
    published = publish_revision(
        Writer(),
        CAP,
        Window(start=DAY, end=DAY),
        tmp_path / "revision",
        receipt_name="receipt.json",
    )
    assert published == expected
    (tmp_path / "expected.json").write_text(expected.to_json())
    profile = TickReplayConfig(
        mode="tick",
        policy="next_fresh_tick",
        resolution="microsecond",
        capability=CAP,
        revision=expected.revision_id,
        contracts=(SYMBOL,),
    )
    dal = DalConfig.model_construct(
        sources={CAP: ["sample"]},
        revisions={CAP: [Path("revision")]},
        expected_records={CAP: Path("expected.json")},
    )
    config = BatchConfig.model_construct(start=DAY, end=DAY, tick_replay=profile, dal=dal)
    module = ModuleType("synthetic_provider")
    module.DAL_PROVIDERS = {"sample": PublishedProvider}
    return config, discover_batch_providers([module]), expected


def test_published_result_preserves_scope_and_cell(tmp_path):
    config, providers, expected = inputs(tmp_path)
    result, found = _build_published_tick_request(
        config,
        providers=providers,
        trusted_provider=PublishedProvider,
        days=(DAY,),
        base_dir=tmp_path,
        work_dir=tmp_path / "work",
    )
    assert found == expected and result.demands[CAP] == frozenset((CELL,))
    assert result.read_policy == "strict_local"
    assert not (tmp_path / "work").exists()


def test_untrusted_provider_and_wrong_pin_fail_before_admission(tmp_path):
    config, providers, _ = inputs(tmp_path)

    class OtherProvider(PublishedProvider):
        pass

    with pytest.raises(BatchError, match="not trusted"):
        _build_published_tick_request(
            config,
            providers=providers,
            trusted_provider=OtherProvider,
            days=(DAY,),
            base_dir=tmp_path,
            work_dir=tmp_path / "never",
        )
    assert not (tmp_path / "never").exists()
    wrong = config.model_copy(
        update={"tick_replay": config.tick_replay.model_copy(update={"revision": "0" * 64})}
    )
    with pytest.raises(BatchError, match="does not match"):
        _build_published_tick_request(
            wrong,
            providers=providers,
            trusted_provider=PublishedProvider,
            days=(DAY,),
            base_dir=tmp_path,
            work_dir=tmp_path / "never",
        )
    assert not (tmp_path / "never").exists()


@pytest.mark.parametrize(
    "updates",
    [
        {"mode": "mixed"},
        {"resolution": "nanosecond"},
        {"contracts": ("not-a-contract",)},
        {"contracts": (SYMBOL, SYMBOL)},
    ],
)
def test_invalid_constructed_profile_refused_before_admission(tmp_path, updates):
    config, providers, _ = inputs(tmp_path)
    profile = config.tick_replay.model_copy(update=updates)
    config = config.model_copy(update={"tick_replay": profile})
    with pytest.raises(BatchError, match="complete scope"):
        _build_published_tick_request(
            config,
            providers=providers,
            trusted_provider=PublishedProvider,
            days=(DAY,),
            base_dir=tmp_path,
            work_dir=tmp_path / "never",
        )
    assert not (tmp_path / "never").exists()


def test_batch_binding_admits_one_published_window_with_calendar_bounds(tmp_path):
    pytest.importorskip("joseph_trading_gw.checked")
    config, providers, _ = inputs(tmp_path)
    session = SimpleNamespace(trading_day=DAY, start=AT, end=AT + timedelta(seconds=3))
    binding = _TickCalendarBinding(
        (DAY,), (session,), frozenset((SYMBOL,)), AT, AT + timedelta(seconds=4)
    )
    result, source = _admit_bound_published_ticks(
        config,
        providers=providers,
        trusted_provider=PublishedProvider,
        binding=binding,
        base_dir=tmp_path,
        work_dir=tmp_path / "work",
        encode=lambda row: b"synthetic",
    )
    assert result.window(CAP).scope == frozenset((CELL,))
    source.schedule()
    assert source().next_group(until=AT).ticks[0].symbol == SYMBOL
    with pytest.raises(ValueError, match="one admitted session"):
        binding.trading_day_at(symbol=SYMBOL, at=AT + timedelta(seconds=3, microseconds=1))


def test_published_tick_rejects_datetime_subclasses_before_encoding(tmp_path, monkeypatch):
    pytest.importorskip("joseph_trading_gw.checked")
    config, providers, _ = inputs(tmp_path)
    session = SimpleNamespace(trading_day=DAY, start=AT, end=AT + timedelta(seconds=3))
    binding = _TickCalendarBinding((DAY,), (session,), frozenset((SYMBOL,)), AT, session.end)

    class SubmicrosecondClock(datetime):
        pass

    def rows(revision, capability):
        event = SubmicrosecondClock.fromtimestamp(AT.timestamp(), tz=UTC)
        row = {
            "symbol": SYMBOL,
            "sequence": 0,
            "event_at": event,
            "received_at": AT,
            "available_at": AT,
            "trading_day": DAY,
        }
        yield CELL, AT, (CELL, row)

    monkeypatch.setattr(PublishedProvider, "iter_events", staticmethod(rows))
    with pytest.raises(BatchError, match="published input admission failed"):
        _admit_bound_published_ticks(
            config,
            providers=providers,
            trusted_provider=PublishedProvider,
            binding=binding,
            base_dir=tmp_path,
            work_dir=tmp_path / "work",
            encode=lambda row: b"never",
        )
