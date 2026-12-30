"""Weight decision declarations and host-built, read-only observation snapshots."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from types import MappingProxyType
from typing import TypeVar, cast

from joseph_dal import FUTURE_BAR

_Key = TypeVar("_Key")


class _WeightDeclarationError(ValueError):
    """A diagnostic produced by the host's declaration validation."""


class _MissingDecideError(TypeError):
    """The strategy does not expose its decision method."""


@dataclass(frozen=True, slots=True)
class _WeightDecisionDeclaration:
    clock: str
    lookback_sessions: int

    @classmethod
    def from_strategy(cls, strategy: object) -> "_WeightDecisionDeclaration":
        clock = getattr(strategy, "clock", None)
        if not isinstance(clock, str) or not str.strip(clock):
            raise _WeightDeclarationError("clock must be non-empty text")
        lookback = getattr(strategy, "lookback_sessions", None)
        if type(lookback) is not int or lookback < 0:
            raise _WeightDeclarationError("lookback_sessions must be a non-negative integer")
        if not callable(getattr(strategy, "decide", None)):
            raise _MissingDecideError("decide must be callable")
        return cls(str.__str__(clock), lookback)

    def require_clock_demand(self, strategy_capabilities: AbstractSet[str]) -> None:
        if self.clock not in strategy_capabilities:
            raise _WeightDeclarationError(f"clock {self.clock!r} must be a strategy demand")


@dataclass(frozen=True, slots=True)
class _ParsedRow:
    day: date
    timestamp: datetime | None
    known_at: datetime | None
    availability: tuple[tuple[object, datetime | None], ...]
    arrival: datetime
    ordinal: int
    row: Mapping[str, object]


@dataclass(frozen=True, slots=True, init=False)
class AsOfView:
    """Visible rows from the current trading day and its declared lookback."""

    as_of: datetime
    verified_clock: str | None
    session_day: date | None
    _rows: Mapping[str, tuple[Mapping[str, object], ...]] = field(repr=False)
    _timestamps: Mapping[str, tuple[datetime | None, ...]] = field(repr=False)
    _ordered_clock: str | None = field(default=None, repr=False, compare=False)

    def __init__(
        self,
        events: Mapping[str, Iterable[Mapping[str, object]]],
        *,
        capabilities: AbstractSet[str],
        dated_capabilities: AbstractSet[str],
        as_of: datetime,
        day: date,
        calendar: tuple[date, ...],
        lookback_sessions: int,
        verified_clock: str | None = None,
    ) -> None:
        """Snapshot schema rows with explicit trading days; calendar is in session order."""
        cutoff = _instant(as_of)
        if cutoff is None:
            raise ValueError("as_of must be timezone-aware")
        if type(lookback_sessions) is not int or lookback_sessions < 0:
            raise ValueError("lookback_sessions must be a non-negative integer")
        index = bisect_left(calendar, day)
        if index == len(calendar) or calendar[index] != day:
            raise ValueError("as-of trading day is not in the replay calendar")
        sessions = frozenset(calendar[max(0, index - lookback_sessions) : index + 1])
        rows: dict[str, tuple[Mapping[str, object], ...]] = {}
        for capability in sorted(capabilities):
            rows[capability] = tuple(
                visible
                for row in events.get(capability, ())
                if _trading_day(row.get("day"), capability) in sessions
                and (visible := _visible_row(row, cutoff, capability in dated_capabilities))
                is not None
            )
        object.__setattr__(self, "as_of", as_of)
        object.__setattr__(self, "verified_clock", verified_clock)
        object.__setattr__(self, "session_day", day)
        object.__setattr__(self, "_ordered_clock", None)
        object.__setattr__(self, "_rows", MappingProxyType(rows))
        object.__setattr__(
            self,
            "_timestamps",
            MappingProxyType(
                {
                    key: tuple(_instant(row.get("timestamp")) for row in value)
                    for key, value in rows.items()
                }
            ),
        )

    @classmethod
    def _from_parsed(
        cls,
        events: Mapping[str, Iterable[_ParsedRow]],
        *,
        dated_capabilities: AbstractSet[str],
        as_of: datetime,
        verified_clock: str | None = None,
        session_day: date | None = None,
        frozen: dict[int, tuple[tuple[object, ...], Mapping[str, object]]] | None = None,
    ) -> "AsOfView":
        cutoff = _instant(as_of)
        if cutoff is None:
            raise ValueError("as_of must be timezone-aware")
        rows = {}
        timestamps = {}
        for capability, records in sorted(events.items()):
            visible = []
            stamps = []
            for record in records:
                row = _visible_parsed(record, cutoff, capability in dated_capabilities, frozen)
                if row is not None:
                    visible.append(row)
                    stamps.append(record.timestamp)
            rows[capability] = tuple(visible)
            timestamps[capability] = tuple(stamps)
        view = object.__new__(cls)
        object.__setattr__(view, "as_of", as_of)
        object.__setattr__(view, "verified_clock", verified_clock)
        object.__setattr__(view, "session_day", session_day)
        object.__setattr__(view, "_ordered_clock", None)
        object.__setattr__(view, "_rows", MappingProxyType(rows))
        object.__setattr__(view, "_timestamps", MappingProxyType(timestamps))
        return view

    @classmethod
    def _verified_clock_slice(
        cls,
        clock: str,
        as_of: datetime,
        rows: tuple[Mapping[str, object], ...],
        timestamps: tuple[datetime, ...],
        session_day: date,
    ) -> "AsOfView":
        view = object.__new__(cls)
        object.__setattr__(view, "as_of", as_of)
        object.__setattr__(view, "verified_clock", clock)
        object.__setattr__(view, "session_day", session_day)
        object.__setattr__(view, "_ordered_clock", clock)
        object.__setattr__(view, "_rows", MappingProxyType({clock: rows}))
        object.__setattr__(view, "_timestamps", MappingProxyType({clock: timestamps}))
        return view

    def rows(self, capability: str) -> tuple[Mapping[str, object], ...]:
        """Read visible rows for a capability in the strategy's own demands."""
        if capability not in self._rows:
            raise ValueError(f"strategy did not demand capability {capability!r}")
        return self._rows[capability]

    def rows_after(self, capability: str, after: datetime) -> tuple[Mapping[str, object], ...]:
        cutoff = _instant(after)
        if cutoff is None:
            raise ValueError("after must be timezone-aware")
        rows = self.rows(capability)
        if self._ordered_clock == capability:
            timestamps = cast(tuple[datetime, ...], self._timestamps[capability])
            return rows[bisect_right(timestamps, cutoff) :]
        return tuple(
            row
            for row, stamp in zip(rows, self._timestamps[capability], strict=True)
            if stamp is not None and stamp > cutoff
        )


def _trading_day(value: object, capability: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError(f"capability {capability!r} requires an explicit trading day")


def _instant(value: object) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
        if isinstance(stamp, datetime) and stamp.utcoffset() is not None:
            return stamp.astimezone(UTC)
    except (ValueError, OverflowError):
        pass
    return None


def _field_clocks(row: Mapping[str, object]) -> dict[object, object] | None:
    """Combine publication clocks, rejecting inconsistent claims about the same field."""
    sources: list[dict[object, object]] = []
    for name in ("availability", "field_known_at"):
        if name not in row:
            continue
        value = row[name]
        if value is None:
            sources.append({})
        elif not isinstance(value, Mapping):
            raise ValueError(f"invalid {name} field clocks")
        else:
            if name == "availability" and any(
                key in value for key in ("timestamp", "day", "known_at", "availability")
            ):
                raise ValueError("invalid availability field clocks")
            sources.append(dict(value))
    if not sources:
        return None
    if len(sources) == 2:
        for key in sources[0].keys() & sources[1].keys():
            left, right = _instant(sources[0][key]), _instant(sources[1][key])
            if left != right or (left is None and sources[0][key] != sources[1][key]):
                raise ValueError(f"conflicting field clocks for {key}")
    clocks = sources[0] if len(sources) == 1 else sources[1] | sources[0]
    return {
        key: value
        for key, value in clocks.items()
        if key not in ("timestamp", "day", "known_at", "availability", "field_known_at")
    }


def _project_fields(
    row: Mapping[str, object], controlled: set[object], published: tuple[object, ...]
) -> Mapping[str, object]:
    visible = {k: v for k, v in row.items() if k not in controlled or k in published}
    for name in ("availability", "field_known_at"):
        clocks = row.get(name)
        if isinstance(clocks, Mapping):
            visible[name] = {k: v for k, v in clocks.items() if k in published}
    return _freeze_mapping(visible)


def _visible_row(
    row: Mapping[str, object], cutoff: datetime, requires_known_at: bool
) -> Mapping[str, object] | None:
    stamp = _instant(row.get("timestamp"))
    if stamp is None or stamp > cutoff:
        return None
    if requires_known_at or "known_at" in row or "availability" in row or "field_known_at" in row:
        known = _instant(row.get("known_at"))
        if known is None or known > cutoff:
            return None
    try:
        availability = _field_clocks(row)
    except ValueError as exc:
        if str(exc).startswith("invalid "):
            return None
        raise
    if availability is None:
        return _freeze_mapping(row)
    if not isinstance(availability, Mapping) or any(
        key in availability for key in ("timestamp", "day", "known_at", "availability")
    ):
        return None
    keys = tuple(
        key
        for key, value in availability.items()
        if (known := _instant(value)) is not None and known <= cutoff
    )
    return _project_fields(row, set(availability), keys)


def _visible_parsed(
    record: _ParsedRow,
    cutoff: datetime,
    requires_known_at: bool,
    frozen: dict[int, tuple[tuple[object, ...], Mapping[str, object]]] | None,
) -> Mapping[str, object] | None:
    row = record.row
    if record.timestamp is None or record.timestamp > cutoff:
        return None
    if (
        requires_known_at or "known_at" in row or "availability" in row or "field_known_at" in row
    ) and (record.known_at is None or record.known_at > cutoff):
        return None
    keys = tuple(key for key, clock in record.availability if clock is not None and clock <= cutoff)
    cached = frozen.get(id(record)) if frozen is not None else None
    if cached is not None and cached[0] == keys:
        return cached[1]
    result = _project_fields(row, {key for key, _ in record.availability}, keys)
    if frozen is not None:
        frozen[id(record)] = (keys, result)
    return result


def _freeze_mapping(value: Mapping[_Key, object]) -> Mapping[str, object]:
    snapshot: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str) or type(key) is not str:
            raise ValueError("as-of row mappings require string keys")
        snapshot[key] = _freeze(item)
    return MappingProxyType(snapshot)


def _freeze(value: object) -> object:
    if type(value) in (type(None), bool, str, int, float, bytes, date, datetime, Decimal):
        return value
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    raise ValueError(f"unsupported as-of row value: {type(value).__name__}")


class _DecisionView(AsOfView):
    __slots__ = ("__weakref__", "_selection_history")
    _selection_history: tuple[Mapping[str, object], ...]

    def selection_history(self) -> tuple[Mapping[str, object], ...]:
        if not hasattr(self, "_selection_history"):
            raise ValueError("strategy did not request selection history")
        return self._selection_history


def decision_view(view: AsOfView, validate: object) -> AsOfView:
    assert callable(validate)
    rows = {}
    for capability, records in view._rows.items():
        filtered = []
        for row in records:
            if "availability" not in row:
                filtered.append(row)
                continue
            known = _field_clocks(row) or {}
            identity = {"day", "timestamp", "known_at", "availability", "subject"}
            if capability == FUTURE_BAR:
                validate(capability, (row,))
                identity.update(("symbol", "product"))
            filtered.append(
                MappingProxyType(
                    {key: value for key, value in row.items() if key in identity or key in known}
                )
            )
        rows[capability] = tuple(filtered)
    result = object.__new__(_DecisionView)
    object.__setattr__(result, "as_of", view.as_of)
    object.__setattr__(result, "verified_clock", view.verified_clock)
    object.__setattr__(result, "session_day", view.session_day)
    object.__setattr__(result, "_ordered_clock", view._ordered_clock)
    object.__setattr__(result, "_rows", MappingProxyType(rows))
    object.__setattr__(result, "_timestamps", view._timestamps)
    return result


def validate_decision_rows(capability: str, rows: Iterable[Mapping[str, object]]) -> None:
    if capability == FUTURE_BAR:
        from joseph_api.symbol_utils import extract_variety_and_date, validate_symbol_contract

        for row in rows:
            if "availability" not in row:
                continue
            symbol, product = row.get("symbol"), row.get("product")
            if not isinstance(symbol, str) or not isinstance(product, str):
                raise ValueError("invalid future-bar identity")  # noqa: TRY004
            try:
                exchange, exchange_symbol = validate_symbol_contract(symbol)
                variety, month = extract_variety_and_date(exchange_symbol)
                if not 1 <= int(month[-2:]) <= 12:
                    raise ValueError
                if product not in (variety, f"{exchange.value}.{variety}"):
                    raise ValueError
                if "subject" in row and row["subject"] != product:
                    raise ValueError
            except ValueError:
                raise ValueError("invalid future-bar identity") from None
