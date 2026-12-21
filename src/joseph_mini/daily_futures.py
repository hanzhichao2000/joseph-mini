"""Decode admitted native futures daily bars for the Batch decision clock."""

from collections.abc import Generator, Mapping
from contextlib import ExitStack, closing
from datetime import UTC, date, datetime, time, timedelta
from heapq import merge
from typing import Any
from zoneinfo import ZoneInfo

from joseph_api import Bar
from joseph_dal import CoverageCell
from joseph_dal.preflight import PreflightResult
from joseph_dal.streaming import ScopedRevision, Stream, open_stream
from joseph_dal.verify import AdmittedRevision

CAPABILITY = "futures_bars"
_MARKET_ZONE = ZoneInfo("Asia/Shanghai")
_FUTURES_VENUES = {"CFFEX", "SHFE", "DCE", "CZCE", "INE", "GFEX"}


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


def _cell_events(scoped: Any, cell: CoverageCell) -> Generator[tuple[datetime, Any], None, None]:
    """Retain the DAL cell identity, which is not included in Stream.next()."""
    if cell.day is None or not cell.symbol:
        raise ValueError("daily futures require a dated physical contract cell")
    revision = ScopedRevision(scoped.revision, frozenset({cell}), scoped.provider)
    stream: Stream[AdmittedRevision, Any] = open_stream((revision,), CAPABILITY)
    with closing(stream):
        stamp = stream.peek()
        if stamp is None:
            raise ValueError("missing admitted daily futures bar")
        bar = stream.next()
        if (
            not isinstance(bar, Bar)
            or bar.symbol != cell.symbol
            or bar.exchange not in _FUTURES_VENUES
            or not bar.symbol.startswith(f"{bar.exchange.value}.")
            or bar.freq != "1d"
            or bar.start.utcoffset() != timedelta(0)
            or bar.end.utcoffset() != timedelta(0)
            or bar.start >= bar.end
            or stamp != bar.end
            # The close defines the local trading date. A commodity night
            # session can begin on an earlier date, even before a weekend.
            or bar.end.astimezone(_MARKET_ZONE).date() != cell.day
            or (bar.exchange == "CFFEX" and bar.start.astimezone(_MARKET_ZONE).date() != cell.day)
        ):
            raise ValueError("invalid daily futures identity or clock")
        if stream.peek() is not None:
            raise ValueError("duplicate daily futures bar")
    yield (
        stamp,
        {
            "day": cell.day.isoformat(),
            "subject": cell.symbol,
            "symbol": bar.symbol,
            "timestamp": stamp.isoformat(),
            "known_at": stamp.isoformat(),
            "start": bar.start.isoformat(),
            "open": bar.open,
            "high": bar.high,
            "low": bar.low,
            "close": bar.close,
            "volume": bar.volume,
            "open_interest": bar.open_interest,
            "extra": dict(bar.extra),
        },
    )


def daily_events(
    result: PreflightResult, cells: set[CoverageCell] | None
) -> Generator[tuple[datetime, Any], None, None]:
    """Stream native bars only at their supplied end time and within admitted scopes."""
    with ExitStack() as stack:
        streams: list[Generator[tuple[datetime, Any], None, None]] = []
        for scoped in sorted(result.revisions, key=lambda item: item.revision.record.revision_id):
            selected = scoped.scope if cells is None else scoped.scope & cells
            streams.extend(
                stack.enter_context(closing(_cell_events(scoped, cell)))
                for cell in sorted(selected, key=str)
            )
        yield from merge(*streams, key=lambda item: item[0])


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
                    "known_at": bar.end.isoformat(),
                    "start": bar.start.isoformat(),
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "volume": bar.volume,
                    "open_interest": bar.open_interest,
                    "extra": dict(bar.extra),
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


def fixed_instrument_points(
    inputs: Any, day: Any, instruments: Any, daily_close: bool
) -> list[Any]:
    from joseph_mini.weights import CONTRACT_DAY

    selected = (
        instruments
        if daily_close and fixed_execution_capability(inputs, day, instruments[0]) == CONTRACT_DAY
        else instruments[:1]
    )
    return [
        point
        for symbol in selected
        for point in fixed_execution_points(inputs, day, symbol, daily_close)
    ]


def fixed_execution_capability(inputs: Any, day: Any, symbol: str) -> str:
    from joseph_mini.weights import CONTRACT_DAY

    cell = CoverageCell(CONTRACT_DAY, day, symbol)
    return CONTRACT_DAY if cell in inputs.cells.get(CONTRACT_DAY, set()) else CAPABILITY


def fixed_execution_points(
    inputs: Any, day: Any, symbol: str, daily_close: bool = False
) -> list[tuple[datetime, Any]]:
    """Read the preplanned physical execution observations for a fixed instrument."""
    from joseph_mini.batch import _weight_events, _window_provenance
    from joseph_mini.weights import CONTRACT_DAY

    capability = fixed_execution_capability(inputs, day, symbol) if daily_close else CAPABILITY
    cells = {CoverageCell(capability, day, symbol)}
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
) -> list[tuple[datetime, Any]]:
    """Admit each selected, held or pending physical contract independently."""
    from joseph_mini.batch import _admit_cached, _merged_events, _read_provenance
    from joseph_mini.weights import CONTRACT_DAY

    stamped: list[tuple[datetime, Any]] = []
    for symbol in sorted(contracts):
        rows: dict[str, list[Any]] = {}
        daily_capability = CONTRACT_DAY if contract_day else CAPABILITY
        capabilities = (daily_capability,) if daily_close else (CAPABILITY, OPEN_CAPABILITY)
        for capability in capabilities:
            cells = {CoverageCell(capability, day, symbol)}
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
            points = execution_points(day, symbol, daily, rows[OPEN_CAPABILITY])
            stamped.extend((datetime.fromisoformat(row["timestamp"]), row) for row in points)
    return stamped


def research_window(
    *,
    product: str,
    sessions: Any,
    as_of: datetime,
    rows: Any,
    rank: int,
    rule: Any,
    open_interest_min_days: int | None = None,
) -> Any:
    """Recompute a ranked window from visible research rows, not a strategy's claim.

    The caller must supply the admitted rows and a complete calendar window.
    """
    from joseph_dal.ranked_futures import (
        Contract,
        ContractBar,
        ContractMapping,
        MarketDay,
        point_in_time_window,
    )

    if not sessions or as_of.utcoffset() is None or sessions[-1] != as_of.date():
        raise ValueError("invalid research window or decision time")
    markets = {}
    mappings = {}
    for row in rows:
        if row.get("subject") != product:
            continue
        day = date.fromisoformat(row["day"])
        if day not in sessions or day in markets:
            raise ValueError("duplicate or unexpected research day")
        raw = row["market_day"]
        cutoff = datetime.fromisoformat(raw["cutoff"])
        observed = datetime.fromisoformat(row["timestamp"])
        known = datetime.fromisoformat(row["known_at"])
        if (
            raw["product"] != product
            or date.fromisoformat(raw["day"]) != day
            or cutoff.utcoffset() is None
            or observed.utcoffset() is None
            or known.utcoffset() is None
            or cutoff != observed
            or known < observed
            or known > as_of
            or cutoff > as_of
        ):
            raise ValueError("invalid or unavailable research observation")
        roster = tuple(
            Contract(
                item["symbol"],
                date.fromisoformat(item["listed"]),
                date.fromisoformat(item["expiry"]),
            )
            for item in raw["roster"]
        )
        bars = []
        for item in raw["bars"]:
            data = dict(item)
            data["day"] = date.fromisoformat(data["day"])
            data["known_at"] = (
                datetime.fromisoformat(data["known_at"]) if data["known_at"] else None
            )
            bars.append(ContractBar(**data))
        mapping = raw["mapping"]
        markets[day] = MarketDay(
            product,
            day,
            cutoff,
            roster,
            datetime.fromisoformat(raw["roster_known_at"]),
            raw["roster_digest"],
            tuple(bars),
        )
        mappings[day] = ContractMapping(
            dict(mapping["products"]),
            datetime.fromisoformat(mapping["known_at"]) if mapping["known_at"] else None,
            mapping["source_digest"],
        )
    return point_in_time_window(
        sessions,
        markets,
        rank,
        rule=rule,
        contract_products=mappings,
        open_interest_min_days=open_interest_min_days,
    )


def verify_research_evidence(
    *,
    evidence: Any,
    calendar: Any,
    as_of: datetime,
    rows: Any,
    symbol_maps: Any,
) -> str:
    """Bind a claimed research selector to a canonical contract using admitted inputs.

    Rows, calendar and symbol maps must already have passed their source admission.
    """
    fields = {
        "selector",
        "product",
        "rank",
        "rule",
        "open_interest_min_days",
        "sessions",
        "raw_symbol",
        "physical_symbol",
        "available_after",
        "listing_source_sha256",
        "sources",
    }
    if not isinstance(evidence, Mapping) or set(evidence) != fields:
        raise ValueError("invalid research selection evidence fields")
    product, rank = evidence["product"], evidence["rank"]
    if (
        not isinstance(product, str)
        or type(rank) is not int
        or evidence["selector"] != f"{product}%{rank}"
        or not isinstance(evidence["sessions"], (tuple, list))
    ):
        raise ValueError("invalid research selector")
    sessions = tuple(date.fromisoformat(day) for day in evidence["sessions"])
    if (
        not sessions
        or sessions[0] not in calendar
        or sessions[-1] not in calendar
        or tuple(calendar[calendar.index(sessions[0]) : calendar.index(sessions[-1]) + 1])
        != sessions
    ):
        raise ValueError("research sessions do not match admitted calendar")
    rows = tuple(rows)
    result = research_window(
        product=product,
        sessions=sessions,
        as_of=as_of,
        rows=rows,
        rank=rank,
        rule=evidence["rule"],
        open_interest_min_days=evidence["open_interest_min_days"],
    )
    sources = {
        day.isoformat(): {
            "roster": row["market_day"]["roster_digest"],
            "mapping": row["market_day"]["mapping"]["source_digest"],
            "bars": {bar["symbol"]: bar["source_digest"] for bar in row["market_day"]["bars"]},
        }
        for day in sessions
        for row in rows
        if row.get("subject") == product and row.get("day") == day.isoformat()
    }
    raw = result.physical_bar.symbol
    canonical = symbol_maps["raw_to_canonical"].get(raw)
    if not isinstance(canonical, str):
        raise ValueError("research contract has no canonical mapping")  # noqa: TRY004
    available = datetime.fromisoformat(evidence["available_after"])
    if (
        evidence["sources"] != sources
        or evidence["raw_symbol"] != raw
        or evidence["physical_symbol"] != canonical
        or symbol_maps["canonical_to_raw"].get(canonical) != raw
        or symbol_maps["evidence"][raw]["listing_source_sha256"]
        != evidence["listing_source_sha256"]
        or available.utcoffset() is None
        or available != result.available_after
        or available > as_of
    ):
        raise ValueError("research selection evidence does not match admitted inputs")
    validate_fixed_contract(canonical, product)
    return canonical


def bind_research_inputs(
    config: Any, strategy: Any, providers: Any, modules: Any, base_dir: Any
) -> None:
    """Inject only registered decoders and receipt-verified, pinned research inputs."""
    from joseph_dal.verify import admit_receipt_file

    from joseph_mini.batch_providers import BatchError

    def pinned(capability: str) -> tuple[Any, Any, Any]:
        sources = config.dal.sources.get(capability, ())
        revisions = config.dal.revisions.get(capability, ())
        if len(sources) != 1 or len(revisions) != 1:
            raise BatchError(f"research inputs require one pinned {capability} provider")
        name = sources[0]
        registration = providers[name]
        provider = registration.provider
        matching = [
            module
            for module in modules
            if getattr(module, "DAL_PROVIDERS", {}).get(name) is provider
        ]
        if len(matching) != 1:
            raise BatchError(f"research inputs require a registered {capability} provider")
        revision = admit_receipt_file(
            base_dir / revisions[0], getattr(provider, "receipt_name", "receipt.json")
        )
        if not provider.compatible(revision):
            raise BatchError(f"incompatible pinned {capability} revision")
        return matching[0], provider, revision

    day_module, day_provider, day_revision = pinned("research-futures-day")
    map_module, _, map_revision = pinned("contract-day")
    decoder = getattr(day_module, "decode_market_day", None)
    read_maps = getattr(map_module, "read_symbol_maps", None)
    if not callable(decoder) or not callable(read_maps):
        raise BatchError("research provider lacks its registered decoder or symbol mapping")
    coverage = frozenset(
        (cell.day, cell.symbol) for cell in day_provider.coverage(day_revision).cells
    )
    maps = read_maps(map_revision)
    children = getattr(strategy, "children", {"strategy": strategy})
    for child in children.values():
        bind = getattr(child, "bind_research_inputs", None)
        if not callable(bind):
            raise BatchError("research strategy lacks its input binding method")
        bind(
            coverage=frozenset(
                (day, product) for day, product in coverage if product in child.products
            ),
            decoder=decoder,
            symbol_maps=maps,
        )


def validate_research_clock(day: date, calendar: Any, stamp: datetime, row: Any) -> bool | None:
    """Check a research clock event against its dated, admitted session calendar."""
    if not isinstance(row, Mapping):
        raise TypeError("invalid research clock row")
    observed = datetime.fromisoformat(row["timestamp"])
    known = datetime.fromisoformat(row["known_at"])
    if (
        stamp.utcoffset() is None
        or observed.utcoffset() is None
        or known.utcoffset() is None
        or stamp != observed
        or known > stamp
        or observed.astimezone(_MARKET_ZONE).date() != day
        or row.get("day") != day.isoformat()
        or row.get("subject") is not None
        or day not in calendar
    ):
        raise ValueError("invalid research clock identity or time")
    flag, following = row.get("is_decision_day"), row.get("next_trading_day")
    if following is None:
        if flag is not None:
            raise ValueError("research decision day has no next session")
        return None
    next_day = date.fromisoformat(following)
    index = calendar.index(day)
    if (
        type(flag) is not bool
        or next_day <= day
        or (index + 1 < len(calendar) and calendar[index + 1] != next_day)
    ):
        raise ValueError("research clock conflicts with the session calendar")
    return flag


def plan_research_inputs(config: Any, strategy: Any) -> None:
    """Require an explicitly configured daily gateway and physical bar source."""
    from math import isfinite

    from joseph_mini.batch_config import DEFAULT_BAR_GATEWAY
    from joseph_mini.batch_providers import BatchError

    participation = config.trading_gateway.params.get("participation")
    close_time = config.trading_gateway.params.get("post_close_time")
    if (
        config.gateway != DEFAULT_BAR_GATEWAY
        or getattr(strategy, "timezone", None) != "Asia/Shanghai"
        or isinstance(participation, bool)
        or not isinstance(participation, (int, float))
        or not isfinite(participation)
        or not 0 < participation <= 1
        or not isinstance(close_time, str)
        or not config.dal.sources.get(CAPABILITY)
    ):
        raise BatchError("research next_close requires a configured local daily gateway and bars")


def research_target_quantity(
    sizing: Any, symbol: str, expected_symbol: str, equity: float
) -> float:
    """Size a research target from one settled equity snapshot and visible price."""
    from math import floor, isfinite

    from joseph_mini.batch_providers import BatchError

    if sizing is None or symbol != expected_symbol or not isfinite(equity) or equity < 0:
        raise BatchError("research decision lacks valid sizing evidence")
    _, weight, price, multiplier = sizing
    if not all(isfinite(value) for value in (weight, price, multiplier)) or (
        price <= 0 or multiplier <= 0
    ):
        raise BatchError("research decision has invalid sizing inputs")
    lots = floor(equity * abs(weight) / (price * multiplier))
    return float(lots if weight >= 0 else -lots)


def research_day_decisions(
    day: date,
    calendar: Any,
    cutoff: datetime | None,
    strategy: Any,
    replay: Any,
    ordered: Any,
    carried: set[str],
    snapshots: Any,
) -> tuple[Any, Any]:
    """Bind this decision's selected contracts after the strategy publishes evidence."""
    from joseph_mini.batch_providers import BatchError
    from joseph_mini.futures_host import FuturesHost

    if cutoff is None or not isinstance(strategy, FuturesHost):
        raise BatchError("research replay requires a verified shared clock")
    previous = [
        item
        for (snapshot_day, _), item in replay._selector_snapshots.items()
        if snapshot_day < day and item.contract in carried
    ]
    strategy.research_held_selectors = {item.selector for item in previous}
    if carried - {item.contract for item in previous}:
        raise BatchError("research holdings have no verified selector binding")
    value = next(ordered)
    assert isinstance(value, tuple)
    decisions, day_views = value
    selectors = {item["selector"] for decision in decisions for item in (decision.composite or ())}
    evidence = strategy.research_evidence
    if not selectors <= evidence.keys():
        raise BatchError("research decision lacks selection evidence")
    if not selectors:
        return None, value
    child = next(iter(strategy.children.values()))
    view = day_views.get(cutoff)
    if view is None:
        raise BatchError("research decision lacks an admitted view")
    index = calendar.index(day)
    if index == 0:
        raise BatchError("research decision requires a previous trading session")
    try:
        resolved = replay.prepare_research_snapshots(
            day=day,
            previous_day=calendar[index - 1],
            cutoff=cutoff,
            calendar=calendar,
            rows=view.rows("research-futures-day"),
            evidence={selector: evidence[selector] for selector in selectors},
            symbol_maps=child.symbol_maps,
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise BatchError("research selection evidence rejected") from exc
    snapshots[day] = resolved
    return resolved[0], value


def research_clock_decisions(
    stream: Any,
    strategy: Any,
    declaration: Any,
    inputs: Any,
    day: date,
    calendar: Any,
    cache: Any,
    keep_views: bool,
    selection_history: Any,
) -> Generator[Any, None, None]:
    """Validate the single admitted clock event before exposing it to a strategy."""
    from joseph_mini.batch import _weight_decisions
    from joseph_mini.batch_providers import BatchError

    events = list(stream)
    if len(events) != 1:
        raise BatchError(f"expected one research decision clock on {day}")
    stamp, row = events[0]
    try:
        validate_research_clock(day, calendar, stamp, row)
    except (KeyError, TypeError, ValueError) as exc:
        raise BatchError(f"invalid research decision clock on {day}") from exc
    yield stamp
    views: dict[datetime, Any] = {}
    decision = _weight_decisions(
        strategy,
        declaration,
        inputs,
        day,
        calendar,
        stamp,
        cache,
        "research-decision-clock",
        views if keep_views else None,
        selection_history,
    )
    yield [decision], views


def research_resize_callback(replay: Any, plan: Any, day: date) -> Any:
    """Build an engine callback using the shared post-settlement equity."""

    def resize(
        index: int, symbol: str, quantity: float, active: bool, pending: bool, equity: float
    ) -> float:
        sizing = replay.opportunity_sizing.get((day, index))
        from math import floor

        research_target_quantity(sizing, symbol, plan.opportunities[index][0], equity)
        assert sizing is not None
        _, weight, price, multiplier = sizing
        replay.allocation.at_equity(equity)
        share = replay.allocation.share(1)
        quantity = replay.allocation.sized_at_equity(symbol, weight, price, multiplier)
        replay.context[(day, index)].update(share=share, notional=share * abs(weight))
        return float(floor(abs(quantity)) * (1 if quantity >= 0 else -1))

    return resize


def research_engine_options(replay: Any, plan: Any, day: date) -> dict[str, Any]:
    """Supply the engine's explicit post-settlement timing and sizing contract."""
    return {
        "funding_timestamp": min(
            (bar.timestamp for group in plan.bars for bar in group.values()),
            default=plan.settlement_timestamp,
        ),
        "post_settlement_decision_times": plan.decision_times,
        "post_settlement_margin_rates": plan.post_settlement_margin_rates,
        "post_settlement_resize_target": research_resize_callback(replay, plan, day),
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
            cells = {cell for cell in inputs.strategy_cells[CAPABILITY] if cell.day == current}
            with closing(stream := _weight_events(inputs, CAPABILITY, cells)):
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
                    cells = {CoverageCell(CAPABILITY, bar_day, snapshot.contract)}
                    try:
                        provider, admitted = _admit_cached(
                            config,
                            CAPABILITY,
                            cells,
                            providers,
                            admission_cache,
                            work_dir=work_dir / current.isoformat() / "history",
                            cache_dir=cache,
                            manifests=manifests,
                            revisions=tuple(
                                base_dir / p for p in config.dal.revisions.get(CAPABILITY, ())
                            ),
                            allow_manifest_subset=True,
                        )
                    except BatchError as exc:
                        if not isinstance(exc.__cause__, GapError):
                            raise
                        item["reason"] = "missing daily close"
                        break
                    provenance.append(
                        _read_provenance(CAPABILITY, provider, admitted, admission_cache)
                    )
                    with closing(stream := _merged_events(CAPABILITY, admitted, cells)):
                        rows = list(stream)
                    if len(rows) != 1 or rows[0][0] > snapshot.cutoff:
                        item["reason"] = "daily close unavailable at cutoff"
                        break
                    close = rows[0][1].get("close")
                    if (
                        isinstance(close, bool)
                        or not isinstance(close, (int, float))
                        or not isfinite(close)
                        or close <= 0
                    ):
                        item["reason"] = "invalid daily close"
                        break
                    item[field] = close
                    item[field + "_known_at"] = rows[0][0]
            records.setdefault(current, []).append(MappingProxyType(item))
    return [item for position in range(start, index + 1) for item in records[calendar[position]]]
