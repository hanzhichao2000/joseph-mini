"""Admit one trusted published Tick revision and freeze its complete window."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from importlib import import_module
from inspect import signature
from itertools import groupby, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Any, cast
from zoneinfo import ZoneInfo

from joseph_api import RevisionRecord
from joseph_dal import AdmissionRequest, CoverageCell, admit_capabilities, resolve_expected_record
from joseph_dal.batch import BatchProviderRegistration

from joseph_mini.batch_tick_memory import _ADMITTED_TOKEN, AdmittedTickMemory, TickMemoryIdentity


@dataclass(frozen=True)
class PublishedTickDay:
    """Externally planned trading day, inclusive clock bounds, and contract scope."""

    day: date
    start: datetime
    end: datetime
    symbols: frozenset[str]


def _guard_provider(provider: type[Any], declaration: Any) -> type[Any]:
    """Check the provider triple before DAL projects away its outer cell."""
    if getattr(provider, "offline_session", None) is not None:
        raise ValueError("published tick provider offline sessions are unsupported")
    decoder = getattr(provider, "iter_events", None)
    coverage = getattr(provider, "coverage", None)
    compatible = getattr(provider, "compatible", None)
    if not callable(decoder) or not callable(coverage) or not callable(compatible):
        raise ValueError("published tick provider methods are unavailable")  # noqa: TRY004

    def check(events: Iterable[Any]) -> Iterable[Any]:
        for event in events:
            if not isinstance(event, tuple) or len(event) != 3:
                raise ValueError("published tick provider event must be a triple")
            outer, _, inner = event
            if (
                not isinstance(outer, CoverageCell)
                or type(inner) is not tuple
                or len(inner) != 2
                or inner[0] is not outer
            ):
                raise ValueError("published tick provider cell binding differs")
            yield event

    def decode(revision: Any, capability: str) -> Iterable[Any]:
        return check(decoder(revision, capability))

    attributes: dict[str, Any] = {
        "provider_id": provider.provider_id,
        "source": provider.source,
        "transports": tuple(provider.transports),
        "receipt_name": getattr(provider, "receipt_name", "receipt.json"),
        "published_only": True,
        "requires_expected_record": True,
        "tick_cell_v1": True,
        "capabilities": (declaration,),
        "iter_events": staticmethod(decode),
        "coverage": staticmethod(coverage),
        "compatible": staticmethod(compatible),
    }
    scoped = getattr(provider, "iter_events_scoped", None)
    if scoped is not None:
        if not callable(scoped):
            raise ValueError("published tick scoped decoder is unavailable")

        def decode_scoped(
            revision: Any, capability: str, *, cells: frozenset[CoverageCell]
        ) -> Iterable[Any]:
            return check(scoped(revision, capability, cells=cells))

        attributes["iter_events_scoped"] = staticmethod(decode_scoped)
    try:
        return type("TickCellCheckedProvider", (provider,), attributes)
    except TypeError:
        raise ValueError("published tick provider cannot be safely wrapped") from None


def admit_published_tick_window(
    request: AdmissionRequest,
    *,
    trusted_provider: type[Any],
    capability: str,
    expected_record: RevisionRecord,
    days: tuple[PublishedTickDay, ...],
    encode: Callable[[Mapping[str, Any]], bytes],
    trading_day_at: Callable[..., date],
    precision: str = "microsecond",
    research_mode: str | None = None,
) -> tuple[Any, AdmittedTickMemory]:
    """Run one strict-local admission against the host's trusted provider class."""
    try:
        checked = import_module("joseph_trading_gw.checked")
        Tick, TickGroup, open_checked_session = (
            checked.Tick,
            checked.TickGroup,
            checked.open_checked_session,
        )

        from joseph_mini.oms.run_clock import RunClockQueue

        if not callable(open_checked_session):
            raise ValueError("checked tick session unavailable")  # noqa: TRY004
        queue: Any = (
            RunClockQueue(watermarked=True)
            if precision == "microsecond"
            else RunClockQueue(watermarked=True, precision=precision)
        )
        callback = lambda *args: None
        signature(queue.drain).bind(
            callback, callback, until=None, before_event=callback, after_ticks=callback
        )
    except (ImportError, AttributeError, TypeError, ValueError):
        raise ValueError("tick window capabilities are unavailable") from None
    if (
        not isinstance(request, AdmissionRequest)
        or not isinstance(expected_record, RevisionRecord)
        or not callable(encode)
        or not callable(trading_day_at)
        or not isinstance(capability, str)
        or precision not in ("microsecond", "nanosecond")
        or research_mode not in (None, "im-b")
        or not capability
        or type(days) is not tuple
        or not days
        or any(not isinstance(p, PublishedTickDay) for p in days)
        or any(type(p.day) is not date for p in days)
        or any(a.day >= b.day or a.end >= b.start for a, b in pairwise(days))
        or any(
            not isinstance(p.start, datetime)
            or not isinstance(p.end, datetime)
            or p.start.utcoffset() != timedelta(0)
            or p.end.utcoffset() != timedelta(0)
            or p.start > p.end
            or type(p.symbols) is not frozenset
            or not p.symbols
            or any(not isinstance(s, str) or not s for s in p.symbols)
            for p in days
        )
    ):
        raise ValueError("invalid published tick day plan")
    if precision == "nanosecond":
        exact = import_module("joseph_api.clock").EpochNanosecond
        if any(type(clock) is not exact for plan in days for clock in (plan.start, plan.end)):
            raise ValueError("published tick day requires exact nanosecond boundaries")
    demand = frozenset(CoverageCell(capability, p.day, s) for p in days for s in p.symbols)
    if (
        request.read_policy != "strict_local"
        or request.allow_partial
        or set(request.demands) != {capability}
        or frozenset(request.demands[capability]) != demand
        or set(request.sources) != {capability}
        or len(request.providers) != 1
        or len(request.sources[capability]) != 1
        or set(request.expected_records) != {capability}
        or set(request.revisions) != {capability}
        or request.replay_manifests
        or request.manifest is not None
    ):
        raise ValueError("published tick request must be one strict-local pinned window")
    # Keep this adapter on the direct revision path; reject extra request features
    # before DAL can acquire anything.  Other capabilities have their own host paths.
    direct = AdmissionRequest(
        demands=request.demands,
        sources=request.sources,
        providers=request.providers,
        work_dir=request.work_dir,
        base_dir=request.base_dir,
        cache_dir=request.cache_dir,
        revisions=request.revisions,
        expected_records=request.expected_records,
        declared_capabilities=request.declared_capabilities,
        read_policy=request.read_policy,
    )
    if request != direct:
        raise ValueError("published tick request uses unsupported admission options")
    provider_id = request.sources[capability][0]
    registration = request.providers.get(provider_id)
    if (
        not isinstance(registration, BatchProviderRegistration)
        or registration.provider_id != provider_id
        or registration.provider is not trusted_provider
        or getattr(trusted_provider, "provider_id", None) != provider_id
        or getattr(trusted_provider, "source", None) != expected_record.source
        or getattr(trusted_provider, "transports", None) != ("file",)
        or registration.transports != ("file",)
        or any(
            getattr(trusted_provider, key, None) is not True
            for key in ("published_only", "requires_expected_record", "tick_cell_v1")
        )
        or set(registration.capabilities) != {capability}
    ):
        raise ValueError("published tick provider is not the trusted registered provider")
    if (
        precision == "nanosecond"
        and getattr(trusted_provider, "checked_tick_ns_v1", None) is not True
    ):
        raise ValueError("published tick provider lacks nanosecond support")
    declaration = registration.capabilities[capability]
    if (
        declaration.capability_id != capability
        or declaration.source != expected_record.source
        or declaration.schema_version != expected_record.schema_version
        or declaration.history_mode != "by_date"
        or expected_record.capability_id != capability
        or expected_record.revision_id != expected_record.content_digest
        or expected_record.window is None
        or expected_record.window.start != days[0].day
        or expected_record.window.end != days[-1].day
    ):
        raise ValueError("published tick declaration or external pin does not match")
    # Snapshot all caller-owned declarations and paths before passing them to DAL.
    raw_paths = request.revisions[capability]
    if isinstance(raw_paths, (str, Path)):
        revision_paths = (raw_paths,)
    elif isinstance(raw_paths, Sequence) and not isinstance(raw_paths, (str, bytes)):
        revision_paths = tuple(raw_paths)
    else:
        raise ValueError("published tick revisions must be a path sequence")  # noqa: TRY004
    if len(revision_paths) != 1 or not isinstance(revision_paths[0], (str, Path)):
        raise ValueError("published tick requires one revision path")
    pin_path = request.expected_records[capability]
    if not isinstance(pin_path, (str, Path)):
        raise ValueError("published tick pin must be a file path")  # noqa: TRY004
    declared = request.declared_capabilities
    if declared is not None:
        if not isinstance(declared, Mapping) or set(declared) != {capability}:
            raise ValueError("published tick requires one declared capability")
        declared = MappingProxyType({capability: deepcopy(declared[capability])})
    declaration = deepcopy(declaration)
    provider = _guard_provider(trusted_provider, declaration)
    registration = replace(
        registration,
        provider=provider,
        capabilities=MappingProxyType({capability: declaration}),
    )
    provider_map = MappingProxyType({provider_id: registration})
    # DAL verifies the original pin is independent of the supplied revision and
    # receipt, including aliases, before the immutable pin copy is made.
    request_pin = resolve_expected_record(
        capability,
        pin_path,
        revision_paths,
        (provider_id,),
        provider_map,
        base_dir=request.base_dir,
        declared=declared,
    )
    if request_pin != expected_record:
        raise ValueError("published tick request pin differs from external pin")
    # DAL accepts pin paths, so supply a private snapshot of the already verified
    # record and let DAL apply its own path checks again during admission.
    with TemporaryDirectory(prefix="mini-tick-pin-") as temporary:
        frozen_pin = Path(temporary) / "expected.json"
        frozen_pin.write_text(request_pin.model_dump_json(), encoding="utf-8")
        bound = replace(
            direct,
            demands=MappingProxyType({capability: demand}),
            sources=MappingProxyType({capability: (provider_id,)}),
            providers=provider_map,
            declared_capabilities=declared,
            expected_records=MappingProxyType({capability: frozen_pin}),
            revisions=MappingProxyType({capability: revision_paths}),
        )
        result = admit_capabilities(bound)
    window = result.window(capability)
    if (
        window.mode != "revision"
        or window.expected_record != expected_record
        or window.demand != demand
        or window.scope != demand
        or window.gaps
        or window.providers != (provider_id,)
        or window.source != expected_record.source
        or window.schema_version != expected_record.schema_version
        or len(window.candidates) != 1
        or window.candidates[0].result.manifest.get("read_policy") != "strict_local"
    ):
        raise ValueError("published tick admission does not match the external pin or scope")
    plans = {p.day: p for p in days}
    by_day: dict[date, dict[int, tuple[datetime, Mapping[str, Any]]]] = {p.day: {} for p in days}
    seen: set[CoverageCell] = set()
    shanghai = ZoneInfo("Asia/Shanghai")
    day_starts = (
        {plan.day: datetime.combine(plan.day, time.min, shanghai) for plan in days}
        if research_mode == "im-b"
        else {}
    )
    for stamp, item in result.iter_events(capability):
        if type(item) is not tuple or len(item) != 2:
            raise ValueError("published tick event lacks a bound coverage cell")
        cell, row = item
        if (
            not isinstance(cell, CoverageCell)
            or type(cell.day) is not date
            or cell not in demand
            or not isinstance(row, Mapping)
        ):
            raise ValueError("published tick event has an invalid coverage cell")
        row = deepcopy(dict(row))
        event, received, available = (
            row.get(k) for k in ("event_at", "received_at", "available_at")
        )
        if precision == "nanosecond":
            exact = import_module("joseph_api.clock").EpochNanosecond
            if any(type(clock) is not exact for clock in (stamp, event, received, available)):
                raise ValueError("published tick admission lost nanosecond clock precision")
        sequence = row.get("sequence")
        # The research path retains a same-day observed receipt earlier than its
        # exchange event, including receipts just before either session opens.
        # The date projection does not change the exact stored UTC clock.
        early_receipt = (
            research_mode == "im-b"
            and isinstance(received, datetime)
            and received.utcoffset() == timedelta(0)
            and day_starts[cell.day] <= received < day_starts[cell.day] + timedelta(days=1)
            and isinstance(event, datetime)
            and received <= event
        )
        if (
            row.get("symbol") != cell.symbol
            or type(row.get("trading_day")) is not date
            or row["trading_day"] != cell.day
            or any(
                not isinstance(t, datetime) or t.utcoffset() != timedelta(0)
                for t in (event, received, available, stamp)
            )
            or received != stamp
            or any(
                trading_day_at(symbol=cell.symbol, at=clock) != cell.day
                for clock in (
                    (event, available, max(event, received, available))
                    if early_receipt
                    else (event, received, available, max(event, received, available))
                )
            )
            or type(sequence) is not int
            or sequence < 0
            or sequence in by_day[cell.day]
            or any(
                not plans[cell.day].start <= cast(Any, t) <= plans[cell.day].end
                for t in ((event, available) if early_receipt else (event, received, available))
            )
        ):
            raise ValueError("published tick row identity, sequence, or clock is invalid")
        by_day[cell.day][sequence] = (stamp, row)
        seen.add(cell)
    if seen != demand:
        raise ValueError("published tick events do not cover the full window")
    groups = []
    identities = []
    for plan in days:
        ordered = sorted(by_day[plan.day])
        if not ordered or any(b != a + 1 for a, b in pairwise(ordered)):
            raise ValueError("published tick sequence has gaps")
        ticks = []
        for seq in ordered:
            # Release each validated raw row as its immutable Tick replaces it.
            _, row = by_day[plan.day].pop(seq)
            event, received, available = (
                row[k] for k in ("event_at", "received_at", "available_at")
            )
            payload = encode(MappingProxyType(deepcopy(dict(row))))
            if not isinstance(payload, bytes):
                raise ValueError("tick encoder must return bytes")  # noqa: TRY004
            ticks.append(
                Tick(
                    row["symbol"],
                    event,
                    received,
                    available,
                    max(event, received, available),
                    seq,
                    payload,
                )
            )
        if any(a.received_at > b.received_at for a, b in pairwise(ticks)):
            raise ValueError("published tick receipt order is invalid")
        for _, group in groupby(ticks, key=lambda t: t.received_at):
            members = tuple(group)
            if (
                len({t.available_at for t in members}) != 1
                or len({t.visible_at for t in members}) != 1
            ):
                raise ValueError("published tick group has incompatible visibility")
            groups.append(TickGroup(members))
        identities.append(
            TickMemoryIdentity(
                capability,
                expected_record.revision_id,
                expected_record.source,
                expected_record.schema_version,
                provider_id,
                plan.day,
                plan.symbols,
                "observed",
            )
        )
    if any(a.ticks[0].visible_at > b.ticks[0].visible_at for a, b in pairwise(groups)):
        raise ValueError("published tick visibility order is invalid")
    return result, AdmittedTickMemory(
        tuple(groups), tuple(identities), _token=_ADMITTED_TOKEN, precision=precision
    )
