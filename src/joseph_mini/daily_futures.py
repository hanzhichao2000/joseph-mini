"""Decode admitted native futures daily bars for the Batch decision clock."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import ExitStack, closing
from datetime import UTC, date, datetime, time, timedelta
from enum import Enum
from heapq import merge
from math import isclose, isfinite
from typing import Any
from zoneinfo import ZoneInfo

from joseph_api import Bar
from joseph_dal import CoverageCell
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision, Stream, open_stream
from joseph_dal.verify import AdmittedRevision

from joseph_mini.as_of import _field_clocks, _instant, _visible_row
from joseph_mini.batch_providers import BatchError
from joseph_mini.capabilities import EXECUTION_TERMS, FUTURE_BAR, FUTURES_OPEN
from joseph_mini.trading.session_clock import PhysicalSession
from joseph_mini.weight_types import DailySnapshot

_MARKET_ZONE = ZoneInfo("Asia/Shanghai")
_FUTURES_VENUES = {"CFFEX", "SHFE", "DCE", "CZCE", "INE", "GFEX"}


def _opening_time(value: Any, *, settled_open: bool) -> datetime:
    """Decode DAL typed clocks and ISO clocks for independent openings."""
    if settled_open and isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)


def _research_daily_cutoff(day: date, cutoff: datetime | None, *, warmup: bool) -> datetime | None:
    """Cap Shanghai research observations without inventing a formal decision."""
    limit = datetime.combine(day, time(18), _MARKET_ZONE)
    if cutoff is None:
        return limit if warmup else None
    return min(cutoff, limit)


def _research_observation_cutoff(
    symbol: str, previous_day: date, cutoff: datetime, research_inputs: object | None
) -> datetime | None:
    """Only domestic futures research binds a separate prior-session ceiling."""
    if research_inputs is None or symbol.partition(".")[0] not in _FUTURES_VENUES:
        return None
    return _research_daily_cutoff(previous_day, cutoff, warmup=False)


class _ExecutionPoint(Enum):
    """Host-only marker added after opening and closing observations are admitted."""

    OPEN = "open"
    VALUATION = "valuation"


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
        }
        <= row.keys()
        and ("maturity_date" in row or capability == FUTURE_BAR)
    )


def contract_day_bar(
    row: Mapping[str, Any],
    windows: tuple[PhysicalSession, ...] | None = None,
    *,
    execution_close: bool = False,
) -> Bar:
    from joseph_api import Exchange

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
        if windows is not None and (not windows or any(w.trading_day != session for w in windows)):
            raise ValueError("no physical session for trading day")
        start = windows[0].start if windows else datetime.combine(session, time(9), _MARKET_ZONE)
        end = windows[-1].end if windows else datetime.combine(session, time(15), _MARKET_ZONE)
        bar = Bar(
            symbol=symbol,
            exchange=Exchange(symbol.split(".")[0]),
            start=start.astimezone(UTC),
            end=end.astimezone(UTC),
            extra=row.get("extra", {}),
            **{key: value for key, value in values.items() if key != "known_at"},
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise BatchError(f"missing or invalid daily row for {symbol} on {day}") from exc
    if execution_close:
        try:
            visible = _visible_row(row, bar.end, True)
        except ValueError as exc:
            raise BatchError(
                f"daily bar unavailable at close for {symbol} on {day}: {exc}"
            ) from exc
        availability = _field_clocks(visible) if visible is not None else None
        if (
            visible is None
            or not {"open", "high", "low", "close", "volume", "open_interest"} <= visible.keys()
            or ("extra" in row and "extra" not in visible)
            or (
                "availability" in visible
                and (not isinstance(availability, Mapping) or "close" not in availability)
            )
        ):
            raise BatchError(f"daily bar unavailable at close for {symbol} on {day}")
    return bar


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
    for key in ("known_at", "availability", "field_known_at"):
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


def memory_daily_row(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Give the decision, execution and settlement paths the same field clocks."""

    if "field_known_at" not in row and "availability" not in row:
        return row
    fields = row.get("field_known_at", {})
    availability = row.get("availability", {})
    if not isinstance(fields, Mapping) or not isinstance(availability, Mapping):
        raise BatchError("invalid daily field clocks")
    merged = dict(availability)
    for key, value in fields.items():
        if key in merged and _instant(merged[key]) != _instant(value):
            raise BatchError(f"conflicting daily field clocks for {key}")
        merged[key] = value
    if any(not isinstance(key, str) or _instant(value) is None for key, value in merged.items()):
        raise BatchError("invalid daily field clock")
    required = {"open", "high", "low", "close", "volume", "open_interest", "settle"}
    if (required & row.keys()) - merged.keys():
        raise BatchError("incomplete daily field clocks")
    normalized = dict(row)
    normalized["availability"] = merged
    return normalized


def physical_bar_cell(row: Mapping[str, Any]) -> CoverageCell:
    try:
        symbol = row["symbol"]
        if not isinstance(symbol, str) or not symbol:
            raise ValueError
        return CoverageCell(FUTURE_BAR, date.fromisoformat(str(row["day"])), symbol)
    except (KeyError, TypeError, ValueError) as exc:
        raise BatchError("invalid physical daily observation identity") from exc


def contract_day_execution_events(
    result: PreflightResult,
    cells: set[CoverageCell],
    windows: tuple[PhysicalSession, ...] | None = None,
    confirmation: datetime | None = None,
) -> Generator[tuple[datetime, Any], None, None]:
    for cell in cells:
        try:
            if cell.day is None or not cell.symbol:
                raise ValueError("missing identity")
            validate_fixed_contract(cell.symbol, cell.symbol.split(".")[1].rstrip("0123456789"))
        except (ValueError, IndexError) as exc:
            raise BatchError(f"invalid physical execution cell {cell}") from exc

    def point(
        row: Any, cell: CoverageCell, arrived: datetime | None = None
    ) -> tuple[datetime, Any]:
        assert cell.day is not None
        if (
            not isinstance(row, Mapping)
            or row.get("symbol") != cell.symbol
            or str(row.get("day")) != str(cell.day)
        ):
            raise BatchError(f"invalid {FUTURE_BAR} for {cell.symbol} on {cell.day}")
        bar = contract_day_bar(row, windows, execution_close=confirmation is None)
        observed = bar.end
        if confirmation is not None:
            visible = _visible_row(row, confirmation, True)
            if (
                confirmation <= bar.end
                or confirmation.astimezone(_MARKET_ZONE).date() != cell.day
                or visible is None
                or not {"open", "high", "low", "close", "volume", "open_interest"} <= visible.keys()
                or ("extra" in row and "extra" not in visible)
            ):
                raise BatchError(
                    f"daily bar unavailable at confirmation for {cell.symbol} on {cell.day}"
                )
            observed = confirmation.astimezone(UTC)
        if arrived is not None and arrived > observed:
            raise BatchError(f"late execution event for {cell.symbol} on {cell.day}")
        return observed, {
            "day": cell.day.isoformat(),
            "subject": cell.symbol,
            "symbol": bar.symbol,
            "timestamp": observed.isoformat(),
            **({"settle": row["settle"]} if "settle" in row and confirmation is None else {}),
            **(
                {"field_known_at": dict(row["field_known_at"])}
                if isinstance(row.get("field_known_at"), Mapping)
                else {}
            ),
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
                {"physical_close": bar.end.isoformat(), "source_timestamp": row["timestamp"]}
                if confirmation is not None
                else {}
            ),
            **(
                {"availability": dict(row["availability"])}
                if isinstance(row.get("availability"), Mapping)
                else {}
            ),
        }

    def events(scoped: Any, cell: CoverageCell) -> Generator[tuple[datetime, Any], None, None]:
        revision = ScopedRevision(scoped.revision, frozenset({cell}), scoped.provider)
        stream: Stream[AdmittedRevision, Any] = open_stream((revision,), FUTURE_BAR)
        with closing(stream):
            arrived = stream.peek()
            if arrived is None:
                raise BatchError(f"missing {FUTURE_BAR} for {cell.symbol} on {cell.day}")
            event = point(stream.next(), cell, arrived)
            if stream.peek() is not None:
                raise BatchError(f"duplicate {FUTURE_BAR} for {cell.symbol} on {cell.day}")
            yield event

    covered = set().union(*(scoped.scope for scoped in result.revisions))
    if missing := cells - covered:
        cell = min(missing, key=str)
        raise BatchError(f"missing {FUTURE_BAR} for {cell.symbol} on {cell.day}")
    if getattr(result, "manifest", {}).get("mode") == "memory":
        from joseph_dal.memory_batch import MemoryPreflight

        if not isinstance(result, MemoryPreflight):
            raise BatchError("invalid memory daily admission")
        found = {}
        for stamp, row in result.events():
            cell = physical_bar_cell(row)
            if cell not in cells:
                continue
            if cell in found:
                raise BatchError(f"duplicate {FUTURE_BAR} for {cell.symbol} on {cell.day}")
            normalized = memory_daily_row(row)
            event = point(normalized, cell, stamp)
            if confirmation is not None or "settle" in normalized:
                visible = _visible_row(normalized, event[0], True)
                if visible is None or visible.get("settle") is None:
                    raise BatchError(
                        f"settlement unavailable at execution for {cell.symbol} on {cell.day}"
                    )
            found[cell] = event
        if set(found) != cells:
            raise BatchError("missing future-bar memory observation")
        yield from sorted(found.values(), key=lambda event: (event[0], event[1]["symbol"]))
        return
    with ExitStack() as stack:
        streams = [
            stack.enter_context(closing(events(scoped, cell)))
            for scoped in sorted(
                result.revisions, key=lambda item: item.revision.record.revision_id
            )
            for cell in sorted(scoped.scope & cells, key=str)
        ]
        yield from merge(*streams, key=lambda item: item[0])


OPEN_CAPABILITY = FUTURES_OPEN


def execution_points(
    day: Any,
    symbol: str,
    daily: list[Any],
    opens: list[tuple[datetime, Any]],
    *,
    settled_open: bool = False,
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

        stamp = _opening_time(observation["timestamp"], settled_open=settled_open)
        known = _opening_time(observation["known_at"], settled_open=settled_open)
        session_open = _opening_time(observation["session_open"], settled_open=settled_open)
        price, capacity = observation["price"], observation["capacity"]
        if (
            observation["symbol"] != symbol
            or observation["subject"] != symbol
            or (
                observation["day"] != day.isoformat()
                and not (settled_open and observation["day"] == day)
            )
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
        visible = _visible_row(observation, stamp, True)
        required_open = {"price", "capacity", "session_open", "tradable"}
        availability = _field_clocks(visible) if visible is not None else None
        if (
            visible is None
            or not required_open <= visible.keys()
            or (
                "availability" in visible
                and (
                    not isinstance(availability, Mapping)
                    or not required_open <= availability.keys()
                )
            )
        ):
            raise ValueError("independent opening fields unavailable at open")
        close = closed["close"]
        clocks = _field_clocks(closed)
        if clocks is not None and "close" in clocks:
            published = _instant(clocks["close"])
            if published is None or published > end:
                raise ValueError("daily close unavailable at close")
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

    opening_point = point(stamp, float(price), 0.0 if settled_open else float(capacity))
    closing_point = point(end, float(close), 0.0)
    if settled_open:
        opening_point["opening_capacity"] = float(capacity)
        opening_point["_trusted_execution_point"] = _ExecutionPoint.OPEN
        closing_point["_trusted_execution_point"] = _ExecutionPoint.VALUATION
    # Settlement is a separately published observation, never opening evidence.
    for field in (
        "known_at",
        "availability",
        "field_known_at",
        "settle",
        "physical_close",
        "source_timestamp",
    ):
        if field in closed:
            closing_point[field] = closed[field]
    return [opening_point, closing_point]


def validate_fixed_contract(symbol: str, product: str) -> None:
    """Reject product aliases and symbols outside the declared product."""
    from joseph_api.symbol_utils import extract_variety_and_date, validate_symbol_contract

    exchange, exchange_symbol = validate_symbol_contract(symbol)
    variety, month = extract_variety_and_date(exchange_symbol)
    if not 1 <= int(month[-2:]) <= 12 or product not in (variety, f"{exchange.value}.{variety}"):
        raise ValueError("daily next_open requires a physical contract of the declared product")


def fixed_decision_row(row: Mapping[str, Any], arrival: datetime) -> dict[str, Any]:
    """Project an admitted physical subject into a view where subjects denote products."""

    if "subject" in row and row["symbol"] != row["subject"]:
        raise BatchError("physical future-bar subject does not match symbol")
    product = row.get("product")
    if not isinstance(product, str) or not _physical_matches_product(row["symbol"], product):
        raise BatchError("invalid physical future-bar product")
    # Subject is a coverage key, outside the price fields checked by DAL.
    known = None
    for name in ("availability", "field_known_at"):
        clocks = row.get(name, {})
        if not isinstance(clocks, Mapping):
            raise BatchError("invalid physical future-bar field clocks")
        if "subject" in clocks:
            at = _instant(clocks["subject"])
            if at is None or at > arrival or (known is not None and known != at):
                raise BatchError("invalid physical future-bar subject clock")
            known = at
    return {key: value for key, value in row.items() if key != "subject"}


def _physical_matches_product(symbol: str, product: str) -> bool:
    try:
        validate_fixed_contract(symbol, product)
    except (TypeError, ValueError):
        return False
    return True


def _evidence_relevance(
    contract: str, products: Mapping[str, str], current: Mapping[str, str]
) -> set[str]:
    """Name the selectors whose contribution evidence stays relevant for one account obligation.

    This never attributes fills or drives positions and allocation. Today's in-run selection
    only marks the legs that currently name the contract. An old contract outside today's
    selection is an account obligation closed by product; its single declared leg keeps its
    evidence, while no leg is declared the owner when the product has several legs and a
    live selection. Several legs without any current selection are indistinguishable.
    """
    relevant = {selector for selector, symbol in current.items() if symbol == contract}
    if relevant:
        return relevant
    legs = [
        selector
        for selector, product in products.items()
        if _physical_matches_product(contract, product)
    ]
    if not legs:
        raise ValueError(f"held contract {contract} has no declared product")
    if len(legs) > 1:
        if not any(selector in current for selector in legs):
            raise ValueError(f"held contract {contract} requires explicit physical ownership")
        return set()
    return set(legs)


def validate_selector_mappings(
    selectors: Mapping[str, str], evidence: Mapping[str, Any]
) -> dict[str, str]:
    """Validate strategy-supplied physical identities without selecting contracts."""
    from joseph_dal import parse_selector

    resolved = {}
    for selector, product in selectors.items():
        claim = evidence.get(selector)
        try:
            try:
                selector_product, _, _ = parse_selector(selector)
            except ValueError:
                selector_product = None
            if selector_product is None:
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
                selector_product != product
                or not isinstance(claim, Mapping)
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
    resolved = validate_selector_mappings(selectors, evidence)
    snapshots = tuple(
        DailySnapshot(
            day, previous_day, selector, cutoff, contract, declared_product=selectors[selector]
        )
        for selector, contract in resolved.items()
    )
    for snapshot in snapshots:
        replay.bind_selector(snapshot)
    if snapshots:
        replay.bind_primary(day, snapshots[0])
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
    from joseph_mini.batch_universe import instruments as _instruments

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
    # Account old positions and unfinished orders are closed by product; they never
    # require a current mapping and are not attributed to any same-product leg.
    for contract in carried:
        if not any(_physical_matches_product(contract, product) for product in products.values()):
            raise ValueError(f"held contract {contract} has no declared product")
    claims = evidence if evidence is not None else strategy.selector_evidence
    if not isinstance(claims, Mapping):
        if not targets:
            return None
        raise ValueError(f"missing mapping for selector {min(targets)}")
    # Only actual strategy targets and retained legs with explicit current contribution
    # evidence get a verified mapping today.
    held = getattr(strategy, "held_selectors", None) or ()
    required = targets | {selector for selector in claims if selector in held}
    if not required:
        return None
    for selector in required:
        if selector not in products:
            raise ValueError(f"invalid selector {selector}")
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
    # Derive outstanding obligations from the account and unfinished orders.
    target_by_contract = {item[0]: item[1] for item in opportunities}
    actual: dict[str, dict[str, float]] = {}
    for position in positions:
        if position.quantity:
            directions = actual.setdefault(position.symbol, {"LONG": 0.0, "SHORT": 0.0})
            directions[position.direction] += position.quantity
    unresolved = set(unfinished)
    for contract in target_by_contract.keys() | actual.keys():
        target = target_by_contract.get(contract, 0.0)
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
    universe = tuple(getattr(strategy, "universe", ()))
    products = tuple(getattr(strategy, "products", ()))
    # Only today's verified snapshots count, and only to decide whose evidence stays
    # relevant; earlier days and current selection never attribute fills or positions.
    current = {
        selector: snapshot.contract
        for (snapshot_day, selector), snapshot in snapshot_history.items()
        if snapshot_day == day and snapshot.contract is not None
    }
    if len(universe) != len(products) or (unresolved and not universe and not current):
        raise ValueError("physical obligations require declared selector products")
    declared = dict(zip(universe, products, strict=True))
    relevant = {
        selector
        for contract in unresolved
        for selector in _evidence_relevance(contract, declared, current)
    }
    strategy.held_selectors = active | (set(strategy.held_selectors) & relevant)


def fixed_instrument_points(
    inputs: Any,
    day: Any,
    instruments: Any,
    daily_close: bool,
    clock: str = FUTURE_BAR,
    windows: tuple[PhysicalSession, ...] | None = None,
    confirmation: datetime | None = None,
    *,
    settled_open: bool = False,
) -> list[Any]:
    return [
        point
        for symbol in instruments
        for point in fixed_execution_points(
            inputs,
            day,
            symbol,
            daily_close,
            clock,
            windows,
            confirmation,
            settled_open=settled_open,
        )
    ]


def _native_daily_points(rows: list[Any]) -> list[Any]:
    """Adapt native future-bar rows to the existing daily-bar shape."""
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
    inputs: Any,
    day: Any,
    symbol: str,
    daily_close: bool = False,
    clock: str = FUTURE_BAR,
    windows: tuple[PhysicalSession, ...] | None = None,
    confirmation: datetime | None = None,
    *,
    settled_open: bool = False,
) -> list[tuple[datetime, Any]]:
    """Read the preplanned physical execution observations for a fixed instrument."""
    from joseph_mini.batch_admission import _weight_events, _window_provenance

    capability = FUTURE_BAR if daily_close else clock
    cells = {CoverageCell(capability, day, symbol)}
    if daily_close and not cells <= inputs.cells.get(FUTURE_BAR, set()):
        raise BatchError(f"missing {FUTURE_BAR} for {symbol} on {day}")
    if capability == FUTURE_BAR:
        window = inputs.windows.get(capability)
        if window is None:
            result = inputs.admitted[capability]
        else:
            provider, result = window.select(cells)
            inputs.provenance.append(_window_provenance(capability, provider, result, window))
        stream = (
            contract_day_execution_events(result, cells, windows, confirmation)
            if windows is not None or confirmation is not None
            else contract_day_execution_events(result, cells)
        )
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
    try:
        points = execution_points(day, symbol, daily, opens, settled_open=settled_open)
    except ValueError as exc:
        raise BatchError(f"invalid opening evidence for {symbol} on {day}: {exc}") from exc
    return [(datetime.fromisoformat(row["timestamp"]), row) for row in points]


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
    settled_open: bool = False,
    windows: tuple[PhysicalSession, ...] | None = None,
    clock: str = FUTURE_BAR,
    opening_symbols: set[str] | None = None,
) -> list[tuple[datetime, Any]]:
    """Admit each selected, held or pending physical contract independently."""
    from joseph_mini.batch_admission import _merged_events, _read_provenance

    stamped: list[tuple[datetime, Any]] = []
    if opening_symbols is not None and (not settled_open or not opening_symbols <= contracts):
        raise BatchError("invalid settled opening obligations")
    roles = getattr(config.dal, "future_bar_roles", None)
    if roles is not None:
        if not (daily_close and contract_day):
            raise BatchError("dual-source future-bar requires daily close execution")
        from joseph_mini.batch_admission import AdmissionState

        execution_config = config.model_copy(deep=True)
        execution_config.dal.sources[FUTURE_BAR] = [roles["execution"]]
        admission_cache = AdmissionState(
            config=execution_config,
            providers=providers,
            base_dir=base_dir,
            cache_dir=cache,
            manifests=manifests,
            authority=admission_cache.authority,
        )
    confirmation = None
    research_inputs = getattr(config.dal, "research_inputs", None)
    if (
        not daily_close
        and research_inputs is not None
        and config.settlement_cutoffs is not None
        and windows
    ):
        proposed = config.settlement_cutoffs.get(day)
        decisions = getattr(config, "decision_cutoffs", None)
        decision = decisions.get(day) if decisions is not None else None
        if proposed is not None and decision is not None:
            proposed = min(proposed, decision)
            if proposed > windows[-1].end:
                confirmation = proposed
    for symbol in sorted(contracts):
        rows: dict[str, list[Any]] = {}
        daily_capability = FUTURE_BAR if contract_day else clock
        needs_open = opening_symbols is None or symbol in opening_symbols
        capabilities = (
            (daily_capability,) if daily_close or not needs_open else (clock, OPEN_CAPABILITY)
        )
        for capability in capabilities:
            cells = {CoverageCell(capability, day, symbol)}
            try:
                provider, admitted = admission_cache.admit_cached(
                    capability,
                    cells,
                    work_dir=work_dir / day.isoformat() / capability,
                    cache_dir=cache,
                    allow_manifest_subset=True,
                )
            except BatchError as exc:
                raise BatchError(f"{exc} for {symbol} on {day}") from exc
            provenance.append(_read_provenance(capability, provider, admitted, admission_cache))
            stream = (
                contract_day_execution_events(admitted, cells, windows, confirmation)
                if capability == FUTURE_BAR and (windows is not None or confirmation is not None)
                else contract_day_execution_events(admitted, cells)
                if capability == FUTURE_BAR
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
        elif not needs_open:
            native = _native_daily_points(daily)
            if len(native) != 1 or native[0].get("symbol") != symbol:
                raise BatchError(f"missing or duplicate daily valuation for {symbol} on {day}")
            closed = native[0]
            value, valuation_at = closed.get("close"), _instant(closed.get("timestamp"))
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not isfinite(value)
                or value <= 0
                or valuation_at is None
            ):
                raise BatchError(f"invalid daily valuation for {symbol} on {day}")
            point = {
                "day": day.isoformat(),
                "subject": symbol,
                "symbol": symbol,
                "timestamp": valuation_at.isoformat(),
                "known_at": closed.get("known_at"),
                "open": value,
                "high": value,
                "low": value,
                "close": value,
                "volume": 0.0,
                "_point_observation": True,
                "_trusted_execution_point": _ExecutionPoint.VALUATION,
            }
            for field in (
                "availability",
                "field_known_at",
                "settle",
                "physical_close",
                "source_timestamp",
            ):
                if field in closed:
                    point[field] = closed[field]
            stamped.append((valuation_at, point))
        else:
            try:
                points = execution_points(
                    day,
                    symbol,
                    _native_daily_points(daily),
                    rows[OPEN_CAPABILITY],
                    settled_open=settled_open,
                )
            except ValueError as exc:
                raise BatchError(f"invalid opening evidence for {symbol} on {day}: {exc}") from exc
            stamped.extend((datetime.fromisoformat(row["timestamp"]), row) for row in points)
    return stamped


def post_close_target_quantity(
    sizing: Any, symbol: str, expected_symbol: str, equity: float
) -> float:
    """Size a post-close target from one settled equity snapshot and visible price."""
    from math import floor, isfinite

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


def post_close_engine_options(
    replay: Any, plan: Any, day: date, settled_sizing: Any = None
) -> dict[str, Any]:
    """Supply the engine's explicit post-settlement timing and sizing contract."""
    from joseph_mini.portfolio import settled_resize_callback

    return {
        "funding_timestamp": min(
            (bar.timestamp for group in plan.bars for bar in group.values()),
            default=plan.settlement_timestamp,
        ),
        "post_settlement_decision_times": plan.decision_times,
        "post_settlement_margin_rates": plan.post_settlement_margin_rates,
        "post_settlement_resize_target": (
            post_close_resize_callback(replay, plan, day)
            if settled_sizing is None
            else settled_resize_callback(replay, plan, day, settled_sizing)
        ),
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
    from joseph_dal import is_selector as _is_selector

    from joseph_mini.batch_config import DEFAULT_BAR_GATEWAY
    from joseph_mini.batch_universe import instruments as _instruments

    timing = getattr(strategy, "decision_timing", "next_open")
    confirmations = getattr(config, "close_confirmation_cutoffs", None)
    if confirmations is not None or getattr(
        getattr(config, "dal", None), "memory_future_bars", False
    ):
        if (
            timing != "next_close"
            or uses_selector
            or getattr(strategy, "clock", None) != FUTURE_BAR
        ):
            raise BatchError("close confirmation requires fixed daily next_close")
        if confirmations is not None and (
            config.settlement_cutoffs is not None or config.session_close is not None
        ):
            raise BatchError("close confirmation uses daily settlement without separate cutoffs")
        if confirmations is not None:
            if set(confirmations) != set(sessions):
                raise BatchError("expected one close confirmation per session")
            if config.decision_cutoffs is not None and config.decision_cutoffs != confirmations:
                raise BatchError("decision_cutoffs must match close_confirmation_cutoffs")
            gateway_time = config.trading_gateway.params.get("post_close_time")
            if gateway_time is not None:
                zone = ZoneInfo(getattr(strategy, "timezone", "Asia/Shanghai"))
                if any(
                    stamp.astimezone(zone).time() != time.fromisoformat(gateway_time)
                    for stamp in confirmations.values()
                ):
                    raise BatchError("post_close_time must match close_confirmation_cutoffs")
    settled_open = timing == "next_open" and EXECUTION_TERMS in getattr(
        getattr(config, "dal", None), "sources", {}
    )
    if not settled_open and config.gateway != DEFAULT_BAR_GATEWAY:
        raise BatchError(f"daily {timing} requires {DEFAULT_BAR_GATEWAY}")

    participation = config.trading_gateway.params.get("participation")
    if (
        isinstance(participation, bool)
        or not isinstance(participation, (int, float))
        or not 0 < participation <= 1
    ):
        raise BatchError(f"daily {timing} requires gateway participation in (0, 1]")
    if settled_open:
        from joseph_mini.batch_replay import gateway_execution_params

        for day in sessions:
            stamps = [
                getattr(config, name, None)
                for name in ("session_close", "settlement_cutoffs", "decision_cutoffs")
            ]
            if any(mapping is None or day not in mapping for mapping in stamps):
                raise BatchError(f"daily next_open requires explicit clocks on {day}")
            close, settlement, decision = (
                mapping[day] for mapping in stamps if mapping is not None
            )
            if any(stamp.utcoffset() is None for stamp in (close, settlement, decision)) or not (
                close < settlement <= decision
            ):
                raise BatchError(f"invalid daily next_open clock order on {day}")
        if not config.dal.sources.get(OPEN_CAPABILITY):
            raise BatchError(f"configure sources for {OPEN_CAPABILITY}")
        if "bar_class" in config.trading_gateway.params:
            raise BatchError("opening execution class must be established by the host")
        resolved = gateway_execution_params(config, "opening_point")
        if resolved.get("fill_timing") != "next_open":
            raise BatchError("daily next_open requires a next_open gateway")
    instruments = _instruments(strategy)
    # An extra observation-only row would invoke an unconfirmed second decision.
    if (confirmations is not None or getattr(config.dal, "memory_future_bars", False)) and (
        len(instruments) != 1
        or set(demands.get(FUTURE_BAR, ()))
        != {CoverageCell(FUTURE_BAR, day, instruments[0]) for day in sessions}
    ):
        raise BatchError("expected exactly one fixed contract clock per session")
    if uses_selector:
        capability = FUTURE_BAR if timing == "next_close" else OPEN_CAPABILITY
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
            required = {CoverageCell(FUTURE_BAR, day, instrument) for day in sessions}
            missing = required - demands.get(FUTURE_BAR, set())
            if missing:
                day = min(cell.day for cell in missing)
                raise BatchError(
                    f"daily {timing} requires a {FUTURE_BAR} row for {instrument} on {day}"
                )
        else:
            demands.setdefault(OPEN_CAPABILITY, set()).update(
                CoverageCell(OPEN_CAPABILITY, day, instrument) for day in sessions
            )


def validate_history_clock(cells: Any, calendar: Any) -> None:
    """Require a single declared physical clock for every mapping session."""

    for day in calendar[1:]:
        selected = [cell for cell in cells if cell.day == day]
        if len(selected) != 1 or not selected[0].symbol:
            raise BatchError(f"selection history requires one physical daily clock on {day}")


def history_positions(calendar: Any, day: Any, lookback: int) -> range:
    """Calendar positions whose daily closes selection history reads for ``day``."""
    index = calendar.index(day)
    return range(max(1, index - lookback + 1), index + 1)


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

    from joseph_mini.batch_admission import (
        _merged_events,
        _read_provenance,
        _weight_events,
    )

    for position in history_positions(calendar, day, lookback):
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
                        provider, admitted = admission_cache.admit_cached(
                            clock,
                            cells,
                            work_dir=work_dir / current.isoformat() / "history",
                            cache_dir=cache,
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
    return [
        item
        for position in history_positions(calendar, day, lookback)
        for item in records[calendar[position]]
    ]
