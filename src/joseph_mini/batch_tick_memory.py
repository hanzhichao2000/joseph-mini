"""Admit and freeze an in-memory Tick input without exposing a data cursor to owners."""

from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from importlib import import_module
from inspect import signature
from itertools import groupby, pairwise
from threading import RLock
from types import MappingProxyType
from typing import Any, cast

from joseph_dal import CoverageCell, admit_memory

_ADMITTED_TOKEN = object()


@dataclass(frozen=True)
class TickMemoryIdentity:
    capability: str
    revision: str
    source: str
    schema: str
    provider: str
    day: date
    symbols: frozenset[str]
    availability: str


class _ValidatingSource:
    """Validate cell membership while DAL is consuming the original source."""

    def __init__(self, source: Any, trading_day_at: Callable[..., date]):
        self._source = source
        self._trading_day_at = trading_day_at
        self.provider_id = source.provider_id
        self.declaration = source.declaration
        self.availability = source.availability
        self.allow_multiple_rows = True
        self.cells_by_sequence: dict[int, CoverageCell] = {}

    def rows(self, demand: frozenset[CoverageCell]) -> Iterable[Any]:
        for cell, stamp, row in self._source.rows(demand):
            if (
                not isinstance(cell, CoverageCell)
                or cell not in demand
                or not isinstance(row, Mapping)
            ):
                raise ValueError("tick row has an invalid coverage cell")
            snapshot = deepcopy(dict(row))
            event_at = snapshot.get("event_at")
            if snapshot.get("symbol") != cell.symbol:
                raise ValueError("tick row symbol does not match coverage cell")
            if (
                not isinstance(event_at, datetime)
                or type(snapshot.get("trading_day")) is not date
                or snapshot["trading_day"] != cell.day
                or self._trading_day_at(symbol=cell.symbol, at=event_at) != cell.day
            ):
                raise ValueError("tick row trading day does not match coverage cell")
            sequence = snapshot.get("sequence")
            if type(sequence) is not int or sequence < 0 or sequence in self.cells_by_sequence:
                raise ValueError("tick source sequence must be unique and nonnegative")
            self.cells_by_sequence[sequence] = cell
            yield cell, stamp, snapshot


class _Cursor:
    def __init__(self, owner: "AdmittedTickMemory"):
        self._owner = owner
        self._index = 0

    def next_group(self, *, until: datetime) -> Any:
        self._owner._check()
        try:
            if self._index == len(self._owner._groups):
                return None
            group = self._owner._groups[self._index]
            if group.ticks[0].visible_at > until:
                return None
            self._index += 1
            return group
        except BaseException:
            self._owner._failed = True
            raise


class _ReservedSource:
    """One private opening capability held only by the checked host factory."""

    checked_tick_v1 = True

    def __init__(self, owner: "AdmittedTickMemory", token: object):
        self._owner = owner
        self._token = token

    @property
    def checked_tick_ns_v1(self) -> bool:
        return self._owner.precision == "nanosecond"

    def __call__(self) -> _Cursor:
        return self._owner._open_reserved(self._token)


class _OwnedQueue:
    """A published queue cannot outlive the input that produced it."""

    def __init__(self, owner: "AdmittedTickMemory", queue: Any):
        self._owner = owner
        self._queue = queue

    def _invoke(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        self._owner._check()
        try:
            result = function(*args, **kwargs)
            self._owner._check()
            return result
        except BaseException:
            self._owner._failed = True
            raise

    def abort(self) -> None:
        """Invalidate this queue and every cursor from the same input."""
        self._owner._failed = True

    @property
    def watermark(self) -> datetime | None:
        return self._invoke(getattr, self._queue, "watermark")  # type: ignore[no-any-return]

    @property
    def input_closed(self) -> bool:
        return self._invoke(getattr, self._queue, "input_closed")  # type: ignore[no-any-return]

    def advance_watermark(self, clock: datetime) -> None:
        self._invoke(lambda: self._queue.advance_watermark(clock))

    def close_input(self) -> None:
        self._invoke(lambda: self._queue.close_input())

    def peek(self) -> Any:
        return self._invoke(lambda: self._queue.peek())

    def _begin_native_drain(self) -> None:
        self._invoke(self._queue._begin_native_drain)

    def _native_pop(self) -> Any:
        return self._invoke(self._queue._native_pop)

    def _native_close_ticks(self, clock: datetime) -> None:
        self._invoke(self._queue._native_close_ticks, clock)

    def _native_step(self, clock: datetime) -> None:
        self._invoke(self._queue._native_step, clock)

    def _end_native_drain(self, *, failed: bool) -> None:
        # Cleanup must still run after the source has been poisoned.
        self._queue._end_native_drain(failed=failed)

    def _schedule_deadline(self, clock: datetime, sequence: int, token: object) -> None:
        self._invoke(self._queue._push_host_timer, clock, sequence, token)

    def drain(
        self,
        on_event: Callable[..., Any],
        on_step: Callable[..., Any],
        *,
        until: datetime | None = None,
        before_event: Callable[..., Any] | None = None,
        after_ticks: Callable[..., Any] | None = None,
    ) -> None:
        def guarded(callback: Callable[..., Any] | None) -> Any:
            if callback is None:
                return None

            def invoke(*args: Any, **kwargs: Any) -> Any:
                return self._invoke(callback, *args, **kwargs)

            return invoke

        self._invoke(
            self._queue.drain,
            guarded(on_event),
            guarded(on_step),
            until=until,
            before_event=guarded(before_event),
            after_ticks=guarded(after_ticks),
        )


class AdmittedTickMemory:
    """One input owning its source cursor and exclusively built schedule."""

    checked_tick_v1 = True

    def __init__(
        self,
        groups: tuple[Any, ...],
        identities: tuple[TickMemoryIdentity, ...],
        *,
        _token: object | None = None,
        precision: str = "microsecond",
    ):
        if _token is not _ADMITTED_TOKEN:
            raise ValueError("tick input must come from admission")
        if precision not in ("microsecond", "nanosecond"):
            raise ValueError("unsupported admitted tick precision")
        self.precision = precision
        self._groups = groups
        self._identities = identities
        self._opened = False
        self._scheduled = False
        self._failed = False
        self._access_lock = RLock()
        self._reservation: object | None = None

    @property
    def identities(self) -> tuple[TickMemoryIdentity, ...]:
        return self._identities

    @property
    def checked_tick_ns_v1(self) -> bool:
        return self.precision == "nanosecond"

    def _check(self) -> None:
        if self._failed:
            raise ValueError("tick input has failed")

    def __call__(self) -> _Cursor:
        with self._access_lock:
            self._check()
            if self._opened or not self._scheduled or self._reservation is not None:
                self._failed = True
                raise ValueError("tick source requires one unreserved completed schedule")
            self._opened = True
            return _Cursor(self)

    def _reserve_factory(self) -> _ReservedSource:
        with self._access_lock:
            self._check()
            if self._opened or not self._scheduled or self._reservation is not None:
                self._failed = True
                raise ValueError("tick source is not fresh for a checked session")
            token = object()
            self._reservation = token
            return _ReservedSource(self, token)

    def _open_reserved(self, token: object) -> _Cursor:
        with self._access_lock:
            self._check()
            if self._opened or self._reservation is not token:
                self._failed = True
                raise ValueError("invalid or used tick source reservation")
            self._opened = True
            self._reservation = None
            return _Cursor(self)

    def checkpoint_clock(self, count: int) -> datetime:
        """Locate a complete visible clock with a later Tick still in the input."""
        self._check()
        total = 0
        for left, right in pairwise(self._groups):
            total += len(left.ticks)
            at = left.ticks[0].visible_at
            if total == count and at < right.ticks[0].visible_at:
                return cast(datetime, at)
            if total >= count:
                break
        raise ValueError("tick checkpoint must end a non-final visibility group")

    def schedule(self, queue: Any = None) -> _OwnedQueue:
        """Build privately and publish only a complete, exclusively owned queue."""
        with self._access_lock:
            return self._schedule(queue)

    def _schedule(self, queue: Any = None) -> _OwnedQueue:
        self._check()
        if queue is not None or self._scheduled or self._opened:
            self._failed = True
            raise ValueError("tick schedule requires a new exclusively owned queue")
        try:
            from joseph_mini.oms.run_clock import RunClockQueue

            staged: Any = (
                RunClockQueue(watermarked=True)
                if self.precision == "microsecond"
                else RunClockQueue(watermarked=True, precision=self.precision)
            )
            callback = lambda *args: None
            try:
                signature(staged.drain).bind(
                    callback, callback, until=None, before_event=callback, after_ticks=callback
                )
            except (AttributeError, TypeError, ValueError):
                raise ValueError("tick clock group hooks are unavailable") from None
            for group in self._groups:
                for tick in group.ticks:
                    staged.push(tick.visible_at, "tick", tick.sequence, tick)
            result = _OwnedQueue(self, staged)
            self._scheduled = True
            return result
        except BaseException:
            self._failed = True
            raise


@dataclass(frozen=True)
class TickMemoryDay:
    """One externally planned, independently pinned trading day."""

    identity: TickMemoryIdentity
    start: datetime
    end: datetime
    source: Any


def combine_tick_memory(
    *inputs: AdmittedTickMemory, expected_days: tuple[date, ...]
) -> AdmittedTickMemory:
    """Atomically combine unused, separately pinned, strictly ordered days."""
    if not inputs:
        raise ValueError("tick window requires admitted inputs")
    try:
        if any(not isinstance(item, AdmittedTickMemory) for item in inputs):
            raise ValueError("tick window requires admitted inputs")
        if len({id(item) for item in inputs}) != len(inputs):
            raise ValueError("tick window input cannot be reused")
        with ExitStack() as locks:
            for item in sorted(inputs, key=id):
                locks.enter_context(item._access_lock)
            for item in inputs:
                item._check()
                if item._opened or item._scheduled or len(item.identities) != 1:
                    raise ValueError("tick window input has already been used or combined")
            identities = tuple(item.identities[0] for item in inputs)
            if tuple(identity.day for identity in identities) != expected_days or any(
                a >= b for a, b in pairwise(expected_days)
            ):
                raise ValueError("tick trading days do not match the ordered plan")
            for left, right in pairwise(inputs):
                before, after = left._groups[-1].ticks[0], right._groups[0].ticks[0]
                if before.received_at >= after.received_at or before.visible_at >= after.visible_at:
                    raise ValueError("tick window day clocks overlap or move backwards")
            groups = tuple(group for item in inputs for group in item._groups)
            if len({item.precision for item in inputs}) != 1:
                raise ValueError("tick window input precision differs")
            combined = AdmittedTickMemory(
                groups, identities, _token=_ADMITTED_TOKEN, precision=inputs[0].precision
            )
            for item in inputs:
                item._failed = True
            return combined
    except BaseException:
        for item in inputs:
            if isinstance(item, AdmittedTickMemory):
                with item._access_lock:
                    item._failed = True
        raise


def admit_tick_window(
    plans: tuple[TickMemoryDay, ...],
    *,
    expected_days: tuple[date, ...],
    encode: Callable[[Mapping[str, Any]], bytes],
    trading_day_at: Callable[..., date],
    precision: str = "microsecond",
) -> AdmittedTickMemory:
    """Admit every pinned day before publishing any queue or source cursor."""
    if (
        precision not in ("microsecond", "nanosecond")
        or not plans
        or not expected_days
        or len(plans) != len(expected_days)
        or any(type(day) is not date for day in expected_days)
        or tuple(plan.identity.day for plan in plans) != expected_days
        or any(a >= b for a, b in pairwise(expected_days))
    ):
        raise ValueError("tick window does not match the ordered trading-day plan")
    for plan in plans:
        if (
            not isinstance(plan.start, datetime)
            or not isinstance(plan.end, datetime)
            or plan.start.utcoffset() is None
            or plan.end.utcoffset() is None
            or plan.start.tzinfo != plan.end.tzinfo
            or plan.start > plan.end
        ):
            raise ValueError("invalid tick day window")
    if any(a.end >= b.start for a, b in pairwise(plans)):
        raise ValueError("tick day windows overlap or move backwards")
    if precision == "nanosecond":
        exact = import_module("joseph_api.clock").EpochNanosecond
        if any(type(clock) is not exact for plan in plans for clock in (plan.start, plan.end)):
            raise ValueError("tick day requires exact nanosecond boundaries")
    if precision == "nanosecond" and any(
        getattr(plan.source, "checked_tick_ns_v1", None) is not True for plan in plans
    ):
        raise ValueError("tick source lacks nanosecond support")
    try:
        open_checked_session = import_module("joseph_trading_gw.checked").open_checked_session

        from joseph_mini.oms.run_clock import RunClockQueue

        if not callable(open_checked_session):
            raise ValueError("checked tick session is unavailable")  # noqa: TRY004
        probe: Any = (
            RunClockQueue(watermarked=True)
            if precision == "microsecond"
            else RunClockQueue(watermarked=True, precision=precision)
        )
        callback = lambda *args: None
        signature(probe.drain).bind(
            callback, callback, until=None, before_event=callback, after_ticks=callback
        )
    except (ImportError, AttributeError, TypeError, ValueError):
        raise ValueError("tick window capabilities are unavailable") from None
    admitted: list[AdmittedTickMemory] = []
    try:
        for plan in plans:
            day_input = admit_tick_memory(
                plan.identity,
                plan.source,
                encode=encode,
                trading_day_at=trading_day_at,
                precision=precision,
            )
            admitted.append(day_input)
            if any(
                not plan.start <= clock <= plan.end
                for group in day_input._groups
                for tick in group.ticks
                for clock in (tick.event_at, tick.received_at, tick.available_at, tick.visible_at)
            ):
                raise ValueError("tick observation crosses its admitted day window")
        return combine_tick_memory(*admitted, expected_days=expected_days)
    except BaseException:
        for item in admitted:
            item._failed = True
        raise


def admit_tick_memory(
    identity: TickMemoryIdentity,
    source: Any,
    *,
    encode: Callable[[Mapping[str, Any]], bytes],
    trading_day_at: Callable[..., date],
    precision: str = "microsecond",
) -> AdmittedTickMemory:
    """Preflight a separately pinned in-memory input; never derive the pin from admission."""
    try:
        checked = import_module("joseph_trading_gw.checked")
        Tick, TickGroup, open_checked_session = (
            checked.Tick,
            checked.TickGroup,
            checked.open_checked_session,
        )
    except ImportError:
        raise ValueError("checked tick session is unavailable") from None
    if not callable(open_checked_session):
        raise ValueError("checked tick session is unavailable")  # noqa: TRY004
    if not callable(trading_day_at):
        raise ValueError("tick trading day resolver is required")  # noqa: TRY004
    if not callable(encode):
        raise ValueError("tick payload encoder is required")  # noqa: TRY004
    if precision not in ("microsecond", "nanosecond"):
        raise ValueError("unsupported tick precision")
    if precision == "nanosecond" and getattr(source, "checked_tick_ns_v1", None) is not True:
        raise ValueError("tick source lacks nanosecond support")
    if not identity.symbols or any(not isinstance(x, str) or not x for x in identity.symbols):
        raise ValueError("tick coverage symbols are required")
    declaration = source.declaration
    if (
        declaration.capability_id != identity.capability
        or declaration.source != identity.source
        or declaration.schema_version != identity.schema
        or declaration.history_mode != "by_date"
        or source.provider_id != identity.provider
        or source.availability != identity.availability
    ):
        raise ValueError("tick source declaration does not match expected identity")
    if getattr(source, "allow_multiple_rows", False) is not True:
        raise ValueError("tick source must support multiple rows per cell")
    demand = frozenset(CoverageCell(identity.capability, identity.day, s) for s in identity.symbols)
    checked_source = _ValidatingSource(source, trading_day_at)
    preflight = admit_memory(demand, checked_source)
    if len(preflight.revisions) != 1 or preflight.gaps:
        raise ValueError("tick admission has incomplete revisions")
    revision = preflight.revisions[0]
    record = revision.record
    manifest = preflight.manifest
    if (
        record.revision_id != identity.revision
        or record.content_digest != identity.revision
        or revision.scope != demand
        or revision.provider != identity.provider
        or record.capability_id != identity.capability
        or record.source != identity.source
        or record.schema_version != identity.schema
        or record.window is None
        or record.window.start != identity.day
        or record.window.end != identity.day
        or manifest.get("mode") != "memory"
        or manifest.get("source") != identity.source
        or manifest.get("schema_version") != identity.schema
        or manifest.get("capability_id") != identity.capability
        or manifest.get("availability") != identity.availability
        or manifest.get("covered_empty")
    ):
        raise ValueError("tick admitted identity does not match the expected pin")
    events = tuple(preflight.events())
    by_sequence: dict[int, tuple[datetime, Mapping[str, Any]]] = {}
    for stamp, row in events:
        sequence = row.get("sequence")
        if type(sequence) is not int:
            raise ValueError("tick event has no valid source sequence")
        cell = checked_source.cells_by_sequence.get(sequence)
        if (
            sequence in by_sequence
            or cell is None
            or row.get("symbol") != cell.symbol
            or cell not in demand
        ):
            raise ValueError("tick event does not match its admitted coverage cell")
        by_sequence[sequence] = (stamp, row)
    if not by_sequence or set(by_sequence) != set(checked_source.cells_by_sequence):
        raise ValueError("tick admitted events are incomplete")
    ordered = sorted(by_sequence)
    if any(b != a + 1 for a, b in pairwise(ordered)):
        raise ValueError("tick source sequence has gaps")
    if {checked_source.cells_by_sequence[s].symbol for s in ordered} != identity.symbols:
        raise ValueError("tick input does not cover every contract")
    validated = []
    for seq in ordered:
        stamp, row = by_sequence[seq]
        event, received, available = (
            row.get(k) for k in ("event_at", "received_at", "available_at")
        )
        if precision == "nanosecond":
            exact = import_module("joseph_api.clock").EpochNanosecond
            if any(type(clock) is not exact for clock in (stamp, event, received, available)):
                raise ValueError("tick memory admission lost nanosecond clock precision")
        elif any(
            type(clock).__module__ == "joseph_api.clock"
            for clock in (stamp, event, received, available)
        ):
            raise ValueError("microsecond tick input cannot carry nanosecond clocks")
        if any(
            not isinstance(t, datetime) or t.utcoffset() != timedelta(0)
            for t in (event, received, available)
        ):
            raise ValueError("tick clocks must be timezone-aware UTC")
        if received != stamp:
            raise ValueError("tick receipt does not match admitted time")
        visible = max(event, received, available)
        symbol = row["symbol"]
        if any(
            trading_day_at(symbol=symbol, at=clock) != identity.day
            for clock in (event, received, available, visible)
        ):
            raise ValueError("tick clock trading day does not match coverage cell")
        validated.append((symbol, event, received, available, visible, seq, row))
    ticks = []
    for symbol, event, received, available, visible, seq, row in validated:
        payload = encode(MappingProxyType(deepcopy(dict(row))))
        if not isinstance(payload, bytes):
            raise ValueError("tick encoder must return bytes")  # noqa: TRY004
        ticks.append(
            Tick(
                symbol,
                cast(datetime, event),
                received,
                cast(datetime, available),
                visible,
                seq,
                payload,
            )
        )
    if any(a.received_at > b.received_at for a, b in pairwise(ticks)):
        raise ValueError("tick receipt clocks conflict with source sequence")
    groups = []
    for _, group in groupby(ticks, key=lambda t: t.received_at):
        members = tuple(group)
        if len({t.available_at for t in members}) != 1 or len({t.visible_at for t in members}) != 1:
            raise ValueError("tick receipt group has incompatible visibility")
        groups.append(TickGroup(members))
    if any(a.ticks[0].visible_at > b.ticks[0].visible_at for a, b in pairwise(groups)):
        raise ValueError("tick visibility clocks are not monotone")
    return AdmittedTickMemory(
        tuple(groups), (identity,), _token=_ADMITTED_TOKEN, precision=precision
    )
