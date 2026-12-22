"""Decode admitted native futures daily bars for the Batch decision clock."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import ExitStack, closing
from datetime import UTC, date, datetime, time, timedelta
from heapq import merge
from math import isclose
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from joseph_api import Bar
from joseph_dal import CoverageCell
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision, Stream, open_stream
from joseph_dal.verify import AdmittedRevision

from joseph_mini.as_of import _instant, _visible_row
from joseph_mini.weights import CONTRACT_DAY

_MARKET_ZONE = ZoneInfo("Asia/Shanghai")
_FUTURES_VENUES = {"CFFEX", "SHFE", "DCE", "CZCE", "INE", "GFEX"}


def _first_admitted_event(
    result: PreflightResult, capability: str, cells: set[CoverageCell] | None = None
) -> Any:
    for scoped in result.revisions:
        scope = scoped.scope if cells is None else scoped.scope & cells
        if not scope:
            continue
        revision = ScopedRevision(scoped.revision, frozenset(scope), scoped.provider)
        stream: Stream[AdmittedRevision, Any] = open_stream((revision,), capability)
        with closing(stream):
            if stream.peek() is not None:
                return stream.next()
    return None


def _is_daily_clock_stream(result: PreflightResult, capability: str) -> bool:
    from joseph_api import Bar as NativeBar

    row = _first_admitted_event(result, capability)
    return (isinstance(row, NativeBar) and row.freq == "1d") or (
        isinstance(row, Mapping)
        and {
            "day",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "open_interest",
            "settle",
            "maturity_date",
        }
        <= row.keys()
    )


def _prepare_pinned_admissions(
    config: Any,
    instances: Sequence[Any],
    providers: Mapping[str, Any],
    universe_plugins: Mapping[str, Any],
    admission_cache: Any,
    *,
    work_dir: Path,
    base_dir: Path,
) -> None:
    """Admit each remaining exact-pinned capability once, before the first replay session."""
    from joseph_dal.universe_filter import require_filter

    from joseph_mini.batch import (
        _GOVERNED,
        _admit_pinned,
        _execution_cost_cells,
        _fixed_catalog_products,
        _has_selector_evidence,
        _instruments,
        _is_selector,
        _pinned_observation_superset,
        _PinnedWindow,
        _validate_window_authority,
        _window,
    )
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.weights import CONTRACT_BARS, CONTRACT_DAY

    start, end = _window(config)
    declared: dict[str, set[CoverageCell]] = {}
    sessions: dict[str, set[CoverageCell]] = {}
    for instance in instances:
        for capability, cells in instance.demands.items():
            if capability in config.dal.revisions:
                declared.setdefault(capability, set()).update(cells)
        if instance.uses_selector and not _has_selector_evidence(instance.strategy):
            strategy = instance.strategy
            days = tuple(getattr(strategy, "sessions", ()))
            history = (*getattr(strategy, "warmup_dates", ()), *days)
            previous = [history[history.index(day) - 1] for day in days if history.index(day) > 0]
            if "future-contract-catalog" in config.dal.revisions:
                sessions.setdefault("future-contract-catalog", set()).update(
                    CoverageCell("future-contract-catalog", day, product)
                    for day in previous
                    for product in _fixed_catalog_products(strategy)
                )
            for selector in filter(_is_selector, _instruments(strategy)):
                try:
                    plugin = require_filter(dict(universe_plugins), selector)
                except ValueError:
                    continue
                name = next(key for key, value in universe_plugins.items() if value is plugin)
                options = config.filters.filters.get(name, {}) if config.filters else {}
                if "future-contract-catalog" in config.dal.revisions:
                    sessions.setdefault("future-contract-catalog", set()).update(
                        plugin.expand([selector], previous, options).items
                    )
            if CONTRACT_BARS in config.dal.revisions:
                sessions.setdefault(CONTRACT_BARS, set()).update(
                    CoverageCell(CONTRACT_BARS, day, product, 5)
                    for day in days
                    for product in strategy.products
                )
    if "execution-costs" in config.dal.revisions:
        for instance in instances:
            declared.setdefault("execution-costs", set()).update(
                _execution_cost_cells(instance.strategy, start, end)
            )

    def admit(capability: str, cells: set[CoverageCell]) -> _PinnedWindow | None:
        if not cells:
            return None
        window = _admit_pinned(
            config,
            capability,
            cells,
            required=declared.get(capability, ()),
            providers=providers,
            work_dir=work_dir / capability,
            base_dir=base_dir,
        )
        if admission_cache.authority and capability in _GOVERNED and window.admitted.revisions:
            _validate_window_authority(
                admission_cache.authority.revision,
                [window.admitted],
                lineage_path="lineage.json",
                expected_record=getattr(admission_cache.authority, "expected_record", None),
            )
        return window

    # Observation cells are read from the admitted catalog, so they follow that admission.
    for capability in sorted(
        (declared.keys() | sessions.keys()) - {"contract-observation"},
        key=lambda value: (value != "future-contract-catalog", value),
    ):
        cells = declared.get(capability, set()) | sessions.get(capability, set())
        if capability == CONTRACT_DAY and (
            catalog := admission_cache.pinned.get("future-contract-catalog")
        ):
            native_sessions = {
                day
                for instance in instances
                if instance.uses_selector and _has_selector_evidence(instance.strategy)
                for day in getattr(instance.strategy, "sessions", ())
            }
            if native_sessions:
                cells = cells | {
                    CoverageCell(CONTRACT_DAY, cell.day, cell.symbol)
                    for cell in _pinned_observation_superset(catalog.admitted)
                    if cell.day in native_sessions
                }
        if window := admit(capability, cells):
            if capability == "spot-bar-minute":
                from joseph_mini.batch_authority import _check_selected_spot_authority

                _check_selected_spot_authority(
                    config,
                    providers,
                    window.provider,
                    window.admitted,
                    admission_cache.authority,
                    base_dir,
                )
            admission_cache.pinned[capability] = window
    catalog = admission_cache.pinned.get("future-contract-catalog")
    if catalog is None or "contract-observation" not in config.dal.revisions:
        return
    try:
        observations = _pinned_observation_superset(catalog.admitted)
    except BatchError:
        # A row the projection cannot bind is left to the session that reads it.
        return
    if window := admit(
        "contract-observation", observations | declared.get("contract-observation", set())
    ):
        admission_cache.pinned["contract-observation"] = window


def contract_day_bar(row: Mapping[str, Any]) -> Bar:
    from joseph_api import Exchange

    from joseph_mini.batch_providers import BatchError

    symbol, day = row.get("symbol"), row.get("day")
    try:
        session = date.fromisoformat(day) if isinstance(day, str) else day
        if not isinstance(session, date) or not isinstance(symbol, str):
            raise TypeError("invalid identity")
        values = {
            field: row[field]
            for field in ("open", "high", "low", "close", "volume", "open_interest", "known_at")
        }
        if any(value is None for value in values.values()):
            raise ValueError("missing field")
        return Bar(
            symbol=symbol,
            exchange=Exchange(symbol.split(".")[0]),
            start=datetime.combine(session, time(9), _MARKET_ZONE).astimezone(UTC),
            end=datetime.combine(session, time(15), _MARKET_ZONE).astimezone(UTC),
            extra=row.get("extra", {}),
            **{key: value for key, value in values.items() if key != "known_at"},
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise BatchError(f"missing or invalid daily row for {symbol} on {day}") from exc


def _daily_bar_row(bar: Any, stamp: datetime, cell: CoverageCell) -> dict[str, Any]:
    if (
        cell.day is None
        or not cell.symbol
        or not isinstance(bar, Bar)
        or bar.symbol != cell.symbol
        or bar.exchange not in _FUTURES_VENUES
        or not bar.symbol.startswith(f"{bar.exchange.value}.")
        or bar.freq != "1d"
        or bar.start.utcoffset() != timedelta(0)
        or bar.end.utcoffset() != timedelta(0)
        or bar.start >= bar.end
        or stamp != bar.end
        or bar.end.astimezone(_MARKET_ZONE).date() != cell.day
        or (bar.exchange == "CFFEX" and bar.start.astimezone(_MARKET_ZONE).date() != cell.day)
    ):
        raise ValueError("invalid daily futures identity or clock")
    row = {
        "day": cell.day.isoformat(),
        "subject": cell.symbol,
        "symbol": bar.symbol,
        "timestamp": stamp.isoformat(),
        "start": bar.start.isoformat(),
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "close": bar.close,
        "volume": bar.volume,
        "open_interest": bar.open_interest,
        "extra": dict(bar.extra),
    }
    for key in ("known_at", "availability"):
        if key in bar.extra:
            row[key] = bar.extra[key]
    return row


def _stamped_events(
    stream: Stream[AdmittedRevision, Any], scope: frozenset[CoverageCell], capability: str
) -> Generator[tuple[datetime, Any], None, None]:
    seen: set[CoverageCell] = set()
    daily = False
    while (stamp := stream.peek()) is not None:
        row = stream.next()
        if isinstance(row, Bar) and row.freq == "1d":
            daily = True
            cell = CoverageCell(capability, row.end.astimezone(_MARKET_ZONE).date(), row.symbol)
            if cell not in scope or cell in seen:
                raise ValueError("unexpected or duplicate daily futures bar")
            seen.add(cell)
            row = _daily_bar_row(row, stamp, cell)
        yield stamp, row
    if daily and seen != scope:
        raise ValueError("missing admitted daily futures bar")


def contract_day_execution_events(
    result: PreflightResult, cells: set[CoverageCell]
) -> Generator[tuple[datetime, Any], None, None]:
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.weights import CONTRACT_DAY

    for cell in cells:
        try:
            if cell.day is None or not cell.symbol:
                raise ValueError("missing identity")
            validate_fixed_contract(cell.symbol, cell.symbol.split(".")[1].rstrip("0123456789"))
        except (ValueError, IndexError) as exc:
            raise BatchError(f"invalid physical execution cell {cell}") from exc

    def events(scoped: Any, cell: CoverageCell) -> Generator[tuple[datetime, Any], None, None]:
        assert cell.day is not None
        revision = ScopedRevision(scoped.revision, frozenset({cell}), scoped.provider)
        stream: Stream[AdmittedRevision, Any] = open_stream((revision,), CONTRACT_DAY)
        with closing(stream):
            if stream.peek() is None:
                raise BatchError(f"missing {CONTRACT_DAY} for {cell.symbol} on {cell.day}")
            row = stream.next()
            if (
                not isinstance(row, Mapping)
                or row.get("symbol") != cell.symbol
                or str(row.get("day")) != str(cell.day)
            ):
                raise BatchError(f"invalid {CONTRACT_DAY} for {cell.symbol} on {cell.day}")
            bar = contract_day_bar(row)
            if stream.peek() is not None:
                raise BatchError(f"duplicate {CONTRACT_DAY} for {cell.symbol} on {cell.day}")
            yield (
                bar.end,
                {
                    "day": cell.day.isoformat(),
                    "subject": cell.symbol,
                    "symbol": bar.symbol,
                    "timestamp": bar.end.isoformat(),
                    "known_at": row["known_at"],
                    "start": bar.start.isoformat(),
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "volume": bar.volume,
                    "open_interest": bar.open_interest,
                    "extra": dict(bar.extra),
                    **(
                        {"availability": dict(row["availability"])}
                        if isinstance(row.get("availability"), Mapping)
                        else {}
                    ),
                },
            )

    covered = set().union(*(scoped.scope for scoped in result.revisions))
    if missing := cells - covered:
        cell = min(missing, key=str)
        raise BatchError(f"missing {CONTRACT_DAY} for {cell.symbol} on {cell.day}")
    with ExitStack() as stack:
        streams = [
            stack.enter_context(closing(events(scoped, cell)))
            for scoped in sorted(
                result.revisions, key=lambda item: item.revision.record.revision_id
            )
            for cell in sorted(scoped.scope & cells, key=str)
        ]
        yield from merge(*streams, key=lambda item: item[0])


OPEN_CAPABILITY = "futures_open"


def execution_points(
    day: Any, symbol: str, daily: list[Any], opens: list[tuple[datetime, Any]]
) -> list[dict[str, Any]]:
    """Validate an independently admitted opening observation and a daily close."""
    from math import isfinite

    if len(daily) != 1 or len(opens) != 1:
        raise ValueError(f"missing or duplicate daily opening inputs for {symbol} on {day}")
    closed = daily[0]
    emitted, observation = opens[0]
    if not isinstance(observation, dict) or closed.get("symbol") != symbol:
        raise ValueError("invalid opening observation")
    try:
        start = datetime.fromisoformat(closed["start"])
        end = datetime.fromisoformat(closed["timestamp"])
        stamp = datetime.fromisoformat(observation["timestamp"])
        known = datetime.fromisoformat(observation["known_at"])
        session_open = datetime.fromisoformat(observation["session_open"])
        price, capacity = observation["price"], observation["capacity"]
        if (
            observation["symbol"] != symbol
            or observation["subject"] != symbol
            or observation["day"] != day.isoformat()
            or stamp.utcoffset() != timedelta(0)
            or known.utcoffset() != timedelta(0)
            or session_open.utcoffset() != timedelta(0)
            or emitted != stamp
            or stamp != start
            or session_open != start
            or known > stamp
            or start >= end
            or observation["tradable"] is not True
            or isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not isfinite(price)
            or price <= 0
            or isinstance(capacity, bool)
            or not isinstance(capacity, (int, float))
            or not isfinite(capacity)
            or capacity <= 0
        ):
            raise ValueError("invalid independent opening observation")
        close = closed["close"]
        if (
            isinstance(close, bool)
            or not isinstance(close, (int, float))
            or not isfinite(close)
            or close <= 0
        ):
            raise ValueError("invalid daily close")
    except (KeyError, TypeError) as exc:
        raise ValueError("missing independent opening observation fields") from exc

    def point(at: datetime, value: float, volume: float) -> dict[str, Any]:
        return {
            "day": day.isoformat(),
            "subject": symbol,
            "symbol": symbol,
            "timestamp": at.isoformat(),
            "known_at": at.isoformat(),
            "open": value,
            "high": value,
            "low": value,
            "close": value,
            "volume": volume,
            "_point_observation": True,
        }

    return [point(stamp, float(price), float(capacity)), point(end, float(close), 0.0)]


def validate_fixed_contract(symbol: str, product: str) -> None:
    """Reject product aliases and symbols outside the declared product."""
    from joseph_api.symbol_utils import extract_variety_and_date, validate_symbol_contract

    exchange, exchange_symbol = validate_symbol_contract(symbol)
    variety, month = extract_variety_and_date(exchange_symbol)
    if not 1 <= int(month[-2:]) <= 12 or product not in (variety, f"{exchange.value}.{variety}"):
        raise ValueError("daily next_open requires a physical contract of the declared product")


def validate_selector_mappings(
    selectors: Mapping[str, str], evidence: Mapping[str, Any]
) -> dict[str, str]:
    """Validate strategy-supplied physical identities without selecting contracts."""
    import re

    resolved = {}
    for selector, product in selectors.items():
        claim = evidence.get(selector)
        try:
            if re.fullmatch(re.escape(product) + r"[%@$*][1-9][0-9]*", selector) is None:
                validate_fixed_contract(selector, product)
                if claim is not None and (
                    not isinstance(claim, Mapping)
                    or claim.get("selector") != selector
                    or claim.get("product") != product
                    or claim.get("physical_symbol") != selector
                ):
                    raise ValueError("inconsistent mapping")
                resolved[selector] = selector
                continue
            if (
                not isinstance(claim, Mapping)
                or claim.get("selector") != selector
                or claim.get("product") != product
                or not isinstance(claim.get("physical_symbol"), str)
            ):
                raise ValueError("inconsistent mapping")
            contract = claim["physical_symbol"]
            validate_fixed_contract(contract, product)
            resolved[selector] = contract
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"invalid or missing mapping for selector {selector}") from exc
    return resolved


def prepare_selector_mappings(
    replay: Any,
    day: date,
    previous_day: date,
    cutoff: datetime,
    selectors: Mapping[str, str],
    evidence: Mapping[str, Any],
) -> tuple[Any, ...]:
    """Validate all mappings before recording any selector snapshots."""
    from joseph_mini.weights import DailySnapshot

    resolved = validate_selector_mappings(selectors, evidence)
    snapshots = tuple(
        DailySnapshot(
            day, previous_day, selector, cutoff, contract, declared_product=selectors[selector]
        )
        for selector, contract in resolved.items()
    )
    for snapshot in snapshots:
        replay._selector_snapshots[(day, snapshot.selector)] = snapshot
    if snapshots:
        replay._daily_snapshots[day] = snapshots[0]
    return snapshots


def selection_day_decisions(
    day: date,
    calendar: tuple[date, ...],
    cutoff: datetime,
    strategy: Any,
    replay: Any,
    value: Any,
    carried: set[str],
    snapshots: dict[date, Any],
    evidence: Mapping[str, Any] | None = None,
) -> Any:
    """Resolve target and carried selector identities from the published evidence."""
    from joseph_mini.batch import _instruments

    decisions, _ = value
    universe = getattr(strategy, "universe", None) or _instruments(strategy)
    products = dict(zip(universe, strategy.products, strict=True))
    by_product: dict[str, list[str]] = {}
    for selector, product in products.items():
        by_product.setdefault(product, []).append(selector)
    targets = {item["selector"] for decision in decisions for item in (decision.composite or ())}
    for decision in decisions:
        for product, _ in decision.weights:
            if product not in by_product:
                raise ValueError(f"invalid selector for product {product}")
            if len(by_product[product]) != 1:
                raise ValueError(f"ambiguous product {product} requires explicit selectors")
            targets.add(by_product[product][0])
    if not targets and not carried:
        return None
    held = getattr(strategy, "held_selectors", None)
    previous = [
        snapshot
        for (snapshot_day, snapshot_selector), snapshot in replay._selector_snapshots.items()
        if snapshot_day < day
        and snapshot.contract in carried
        and (held is None or snapshot_selector in held)
    ]
    unknown = carried - {item.contract for item in previous}
    if unknown:
        contract = min(unknown)
        candidates = []
        for selector, product in products.items():
            try:
                validate_fixed_contract(contract, product)
            except (TypeError, ValueError):
                continue
            candidates.append(selector)
        names = ", ".join(sorted(candidates or products))
        raise ValueError(f"held contract {contract} has no mapping for selector {names}")
    required = targets | {item.selector for item in previous}
    for selector in required:
        if selector not in products:
            raise ValueError(f"invalid selector {selector}")
    claims = evidence if evidence is not None else strategy.selector_evidence
    if not isinstance(claims, Mapping):
        raise ValueError(f"missing mapping for selector {min(required)}")  # noqa: TRY004
    for selector in claims:
        if selector not in products:
            raise ValueError(f"invalid selector {selector}")
    validate_selector_mappings({selector: products[selector] for selector in claims}, claims)
    index = calendar.index(day)
    if index == 0:
        raise ValueError("selector mapping requires a previous session")
    resolved = prepare_selector_mappings(
        replay,
        day,
        calendar[index - 1],
        cutoff,
        {selector: products[selector] for selector in sorted(required)},
        claims,
    )
    snapshots[day] = resolved
    return resolved[0]


def reconcile_held_selectors(
    strategy: Any,
    decisions: Sequence[Any],
    positions: Sequence[Any],
    unfinished: AbstractSet[str],
    opportunities: Sequence[tuple[Any, ...]],
    *,
    snapshot_history: Mapping[tuple[date, str], Any],
    day: date,
) -> None:
    """Retain contribution evidence for contracts whose execution is not reconciled."""
    if not hasattr(strategy, "held_selectors"):
        return
    final_weights = {
        item["selector"]: item.get("weight")
        for decision in decisions
        for item in (decision.composite or ())
    }
    active = {selector for selector, weight in final_weights.items() if weight != 0}
    targets = {item[0]: item[1] for item in opportunities}
    actual: dict[str, dict[str, float]] = {}
    for position in positions:
        if position.quantity:
            directions = actual.setdefault(position.symbol, {"LONG": 0.0, "SHORT": 0.0})
            directions[position.direction] += position.quantity
    unresolved = set(unfinished)
    for contract in targets.keys() | actual.keys():
        target = targets.get(contract, 0.0)
        held_long = actual.get(contract, {}).get("LONG", 0.0)
        held_short = actual.get(contract, {}).get("SHORT", 0.0)
        matched = (
            isclose(held_long, target, rel_tol=1e-12, abs_tol=1e-12)
            and isclose(held_short, 0.0, abs_tol=1e-12)
            if target >= 0
            else isclose(held_short, -target, rel_tol=1e-12, abs_tol=1e-12)
            and isclose(held_long, 0.0, abs_tol=1e-12)
        )
        if not matched:
            unresolved.add(contract)
    retained = set()
    for selector in strategy.held_selectors:
        contracts = {
            snapshot.contract
            for (snapshot_day, snapshot_selector), snapshot in snapshot_history.items()
            if snapshot_selector == selector
            and snapshot_day <= day
            and snapshot.contract is not None
        }
        if not contracts or contracts & unresolved:
            retained.add(selector)
    strategy.held_selectors = active | retained


def fixed_instrument_points(
    inputs: Any, day: Any, instruments: Any, daily_close: bool, clock: str = CONTRACT_DAY
) -> list[Any]:
    return [
        point
        for symbol in instruments
        for point in fixed_execution_points(inputs, day, symbol, daily_close, clock)
    ]


def _native_daily_points(rows: list[Any]) -> list[Any]:
    """Adapt native contract-day rows to the existing daily-bar shape."""
    adapted = []
    for row in rows:
        if isinstance(row, Mapping) and {"settle", "maturity_date"} <= row.keys():
            bar = contract_day_bar(row)
            value = dict(row)
            value["timestamp"] = bar.end.isoformat()
            value["start"] = row.get("start", bar.start.isoformat())
            value["extra"] = dict(row.get("extra", {}))
            adapted.append(value)
        else:
            adapted.append(row)
    return adapted


def fixed_execution_points(
    inputs: Any, day: Any, symbol: str, daily_close: bool = False, clock: str = CONTRACT_DAY
) -> list[tuple[datetime, Any]]:
    """Read the preplanned physical execution observations for a fixed instrument."""
    from joseph_mini.batch import BatchError, _weight_events, _window_provenance

    capability = CONTRACT_DAY if daily_close else clock
    cells = {CoverageCell(capability, day, symbol)}
    if daily_close and not cells <= inputs.cells.get(CONTRACT_DAY, set()):
        raise BatchError(f"missing {CONTRACT_DAY} for {symbol} on {day}")
    if capability == CONTRACT_DAY:
        window = inputs.windows.get(capability)
        if window is None:
            result = inputs.admitted[capability]
        else:
            provider, result = window.select(cells)
            inputs.provenance.append(_window_provenance(capability, provider, result, window))
        stream = contract_day_execution_events(result, cells)
    else:
        stream = _weight_events(inputs, capability, cells)
    with closing(stream):
        daily = [row for _, row in stream]
    if daily_close:
        return [close_execution_point(daily, symbol)]
    daily = _native_daily_points(daily)
    with closing(
        stream := _weight_events(
            inputs, OPEN_CAPABILITY, {CoverageCell(OPEN_CAPABILITY, day, symbol)}
        )
    ):
        opens = list(stream)
    return [
        (datetime.fromisoformat(row["timestamp"]), row)
        for row in execution_points(day, symbol, daily, opens)
    ]


def close_execution_point(daily: list[Any], symbol: str) -> tuple[datetime, Any]:
    """Turn exactly one admitted physical daily bar into a close observation."""
    from math import isfinite

    if len(daily) != 1 or daily[0].get("symbol") != symbol:
        raise ValueError("expected one daily close per physical contract")
    row = dict(daily[0])
    extra = row["extra"]
    tradable = extra.get("tradable", True)
    suspended = extra.get("suspended", False)
    if not isinstance(tradable, bool) or not isinstance(suspended, bool):
        raise ValueError("invalid daily tradability")  # noqa: TRY004 - preserve validation contract
    if not tradable or suspended:
        row["volume"] = 0
    for field in ("limit_up", "limit_down"):
        value = extra.get(field)
        if value is not None:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError("invalid daily price limit")
            row["_" + field] = value
    row["_point_observation"] = True
    return datetime.fromisoformat(row["timestamp"]), row


def dynamic_execution_points(
    day: Any,
    contracts: set[str],
    config: Any,
    providers: Any,
    admission_cache: Any,
    work_dir: Any,
    cache: Any,
    manifests: Any,
    base_dir: Any,
    provenance: Any,
    *,
    daily_close: bool = False,
    contract_day: bool = False,
    clock: str = CONTRACT_DAY,
) -> list[tuple[datetime, Any]]:
    """Admit each selected, held or pending physical contract independently."""
    from joseph_mini.batch import BatchError, _admit_cached, _merged_events, _read_provenance
    from joseph_mini.weights import CONTRACT_DAY

    stamped: list[tuple[datetime, Any]] = []
    for symbol in sorted(contracts):
        rows: dict[str, list[Any]] = {}
        daily_capability = CONTRACT_DAY if contract_day else clock
        capabilities = (daily_capability,) if daily_close else (clock, OPEN_CAPABILITY)
        for capability in capabilities:
            cells = {CoverageCell(capability, day, symbol)}
            try:
                provider, admitted = _admit_cached(
                    config,
                    capability,
                    cells,
                    providers,
                    admission_cache,
                    work_dir=work_dir / day.isoformat() / capability,
                    cache_dir=cache,
                    manifests=manifests,
                    revisions=tuple(base_dir / p for p in config.dal.revisions.get(capability, ())),
                    allow_manifest_subset=True,
                )
            except BatchError as exc:
                raise BatchError(f"{exc} for {symbol} on {day}") from exc
            provenance.append(_read_provenance(capability, provider, admitted, admission_cache))
            stream = (
                contract_day_execution_events(admitted, cells)
                if capability == CONTRACT_DAY
                else _merged_events(capability, admitted, cells)
            )
            with closing(stream):
                rows[capability] = list(stream)
        daily = [row for _, row in rows[daily_capability]]
        if daily_close:
            at, point = close_execution_point(daily, symbol)
            visible = point["extra"].get("visibility_assumption")
            if visible is not None:
                try:
                    known = datetime.fromisoformat(visible)
                    if known.utcoffset() is None or known < at:
                        raise ValueError("invalid daily visibility time")
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid daily visibility time") from exc
                point["known_at"] = known.isoformat()
            stamped.append((at, point))
        else:
            points = execution_points(
                day, symbol, _native_daily_points(daily), rows[OPEN_CAPABILITY]
            )
            stamped.extend((datetime.fromisoformat(row["timestamp"]), row) for row in points)
    return stamped


def post_close_target_quantity(
    sizing: Any, symbol: str, expected_symbol: str, equity: float
) -> float:
    """Size a post-close target from one settled equity snapshot and visible price."""
    from math import floor, isfinite

    from joseph_mini.batch_providers import BatchError

    if sizing is None or symbol != expected_symbol or not isfinite(equity) or equity < 0:
        raise BatchError("post-close decision lacks valid sizing evidence")
    _, weight, price, multiplier = sizing
    if not all(isfinite(value) for value in (weight, price, multiplier)) or (
        price <= 0 or multiplier <= 0
    ):
        raise BatchError("post-close decision has invalid sizing inputs")
    lots = floor(equity * abs(weight) / (price * multiplier))
    return float(lots if weight >= 0 else -lots)


def post_close_resize_callback(replay: Any, plan: Any, day: date) -> Any:
    """Build an engine callback using the shared post-settlement equity."""

    def resize(
        index: int, symbol: str, quantity: float, active: bool, pending: bool, equity: float
    ) -> float:
        sizing = replay.opportunity_sizing.get((day, index))
        post_close_target_quantity(sizing, symbol, plan.opportunities[index][0], equity)
        assert sizing is not None
        _, weight, _, _ = sizing
        replay.allocation.at_equity(equity)
        share = replay.allocation.share(1)
        quantity = post_close_target_quantity(sizing, symbol, plan.opportunities[index][0], share)
        replay.context[(day, index)].update(share=share, notional=share * abs(weight))
        return quantity

    return resize


def post_close_engine_options(replay: Any, plan: Any, day: date) -> dict[str, Any]:
    """Supply the engine's explicit post-settlement timing and sizing contract."""
    return {
        "funding_timestamp": min(
            (bar.timestamp for group in plan.bars for bar in group.values()),
            default=plan.settlement_timestamp,
        ),
        "post_settlement_decision_times": plan.decision_times,
        "post_settlement_margin_rates": plan.post_settlement_margin_rates,
        "post_settlement_resize_target": post_close_resize_callback(replay, plan, day),
    }


def plan_execution_inputs(
    config: Any,
    strategy: Any,
    products: Any,
    sessions: Any,
    uses_selector: bool,
    demands: Any,
) -> None:
    """Validate the daily execution configuration before data admission."""
    from joseph_api.symbol_utils import extract_variety_and_date, validate_symbol_contract

    from joseph_mini.batch import BatchError, _instruments, _is_selector
    from joseph_mini.batch_config import DEFAULT_BAR_GATEWAY
    from joseph_mini.weights import CONTRACT_DAY

    timing = getattr(strategy, "decision_timing", "next_open")
    if config.gateway != DEFAULT_BAR_GATEWAY:
        raise BatchError(f"daily {timing} requires {DEFAULT_BAR_GATEWAY}")

    participation = config.trading_gateway.params.get("participation")
    if (
        isinstance(participation, bool)
        or not isinstance(participation, (int, float))
        or not 0 < participation <= 1
    ):
        raise BatchError(f"daily {timing} requires gateway participation in (0, 1]")
    instruments = _instruments(strategy)
    if uses_selector:
        capability = CONTRACT_DAY if timing == "next_close" else OPEN_CAPABILITY
        if not config.dal.sources.get(capability):
            raise BatchError(f"configure sources for {capability}")
    for instrument in instruments:
        if _is_selector(instrument):
            continue
        exchange, exchange_symbol = validate_symbol_contract(instrument)
        variety, _ = extract_variety_and_date(exchange_symbol)
        product = f"{exchange.value}.{variety}"
        validate_fixed_contract(instrument, product)
        if product not in products and variety not in products:
            raise BatchError(f"instrument {instrument} has undeclared product {product}")
        if timing == "next_close":
            required = {CoverageCell(CONTRACT_DAY, day, instrument) for day in sessions}
            missing = required - demands.get(CONTRACT_DAY, set())
            if missing:
                day = min(cell.day for cell in missing)
                raise BatchError(
                    f"daily {timing} requires a {CONTRACT_DAY} row for {instrument} on {day}"
                )
        else:
            demands.setdefault(OPEN_CAPABILITY, set()).update(
                CoverageCell(OPEN_CAPABILITY, day, instrument) for day in sessions
            )


def validate_history_clock(cells: Any, calendar: Any) -> None:
    """Require a single declared physical clock for every mapping session."""
    from joseph_mini.batch import BatchError

    for day in calendar[1:]:
        selected = [cell for cell in cells if cell.day == day]
        if len(selected) != 1 or not selected[0].symbol:
            raise BatchError(f"selection history requires one physical daily clock on {day}")


def selection_history(
    day: Any,
    calendar: Any,
    lookback: int,
    inputs: Any,
    before_day: Any,
    snapshots: Any,
    records: Any,
    config: Any,
    providers: Any,
    admission_cache: Any,
    work_dir: Any,
    cache: Any,
    manifests: Any,
    base_dir: Any,
    provenance: Any,
    *,
    clock: str,
) -> list[Any]:
    """Resolve each requested segment at its own admitted daily decision clock."""
    from math import isfinite
    from types import MappingProxyType

    from joseph_dal.preflight import GapError

    from joseph_mini.batch import (
        BatchError,
        _admit_cached,
        _merged_events,
        _read_provenance,
        _weight_events,
    )

    index = calendar.index(day)
    start = max(1, index - lookback + 1)
    for position in range(start, index + 1):
        current, previous = calendar[position], calendar[position - 1]
        if current in records:
            continue
        if current not in snapshots:
            cells = {cell for cell in inputs.strategy_cells[clock] if cell.day == current}
            with closing(stream := _weight_events(inputs, clock, cells)):
                clocks = {stamp for stamp, _ in stream}
            if len(clocks) != 1:
                raise BatchError(f"missing or ambiguous daily history clock on {current}")
            before_day(current, clocks.pop())
        for snapshot in snapshots[current]:
            item = {
                "day": current,
                "previous_day": previous,
                "selector": snapshot.selector,
                "contract": snapshot.contract,
                "cutoff": snapshot.cutoff,
                "reason": snapshot.reason,
                "previous_close": None,
                "close": None,
                "previous_close_known_at": None,
                "close_known_at": None,
            }
            if snapshot.contract is not None:
                for bar_day, field in ((previous, "previous_close"), (current, "close")):
                    cells = {CoverageCell(clock, bar_day, snapshot.contract)}
                    try:
                        provider, admitted = _admit_cached(
                            config,
                            clock,
                            cells,
                            providers,
                            admission_cache,
                            work_dir=work_dir / current.isoformat() / "history",
                            cache_dir=cache,
                            manifests=manifests,
                            revisions=tuple(
                                base_dir / p for p in config.dal.revisions.get(clock, ())
                            ),
                            allow_manifest_subset=True,
                        )
                    except BatchError as exc:
                        if not isinstance(exc.__cause__, GapError):
                            raise
                        item["reason"] = "missing daily close"
                        break
                    provenance.append(_read_provenance(clock, provider, admitted, admission_cache))
                    with closing(stream := _merged_events(clock, admitted, cells)):
                        rows = list(stream)
                    visible = (
                        _visible_row(rows[0][1], snapshot.cutoff, True)
                        if len(rows) == 1 and rows[0][0] <= snapshot.cutoff
                        else None
                    )
                    if visible is None or "close" not in visible:
                        item["reason"] = "daily close unavailable at cutoff"
                        break
                    known_at = _instant(visible.get("known_at"))
                    availability = visible.get("availability")
                    if isinstance(availability, Mapping) and "close" in availability:
                        known_at = _instant(availability["close"])
                    if known_at is None or known_at > snapshot.cutoff:
                        item["reason"] = "daily close unavailable at cutoff"
                        break
                    close = visible["close"]
                    if (
                        isinstance(close, bool)
                        or not isinstance(close, (int, float))
                        or not isfinite(close)
                        or close <= 0
                    ):
                        item["reason"] = "invalid daily close"
                        break
                    item[field] = close
                    item[field + "_known_at"] = known_at
            records.setdefault(current, []).append(MappingProxyType(item))
    return [item for position in range(start, index + 1) for item in records[calendar[position]]]
