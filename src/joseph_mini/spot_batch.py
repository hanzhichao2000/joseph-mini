"""Daily cash-spot replay through admitted data and the bar gateway."""

import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from joseph_api import RevisionRecord
from joseph_dal import CoverageCell, discover_batch_providers, select_preflight
from joseph_dal.verify import admit_receipt_file
from joseph_trading_gw import open_session
from pydantic import BaseModel, ConfigDict, Field

from joseph_mini.as_of import AsOfView
from joseph_mini.batch import _load_plugins, _merged_events, _provenance
from joseph_mini.batch_results import BatchInstanceResult, reserve_output, write_results
from joseph_mini.trading.gateway_feed import GatewayFeed
from joseph_mini.trading.models import Bar
from joseph_mini.trading.spot_coordinator import SpotBuyCoordinator
from joseph_mini.trading.spot_ledger import Distribution


class _Account(BaseModel):
    model_config = ConfigDict(extra="forbid")
    initial_capital: float = Field(gt=0, allow_inf_nan=False)


class _Portfolio(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accounts: list[_Account] = Field(min_length=1, max_length=1)
    allocation: str


class _Strategy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    klass: str
    params: dict[str, Any] = Field(default_factory=dict)


class _Dal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: dict[str, list[str]]
    revisions: dict[str, list[str]]
    aliases: dict[str, str] = Field(default_factory=dict)
    expected_records: dict[str, dict[str, Any]] = Field(default_factory=dict)


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: str
    plugins: list[str]
    start: date
    end: date
    decision_start: date | None = None
    replay_start: date | None = None
    execution_symbols: dict[str, str] = Field(default_factory=dict)
    portfolio: _Portfolio
    strategies: list[_Strategy] = Field(min_length=1)
    dal: _Dal


def _date(value: Any) -> date:
    return value if type(value) is date else date.fromisoformat(str(value))


def _stamp(value: Any) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


def run_spot_batch(
    raw: Any, *, base_dir: Path, output: Path, start: str | None, end: str | None
) -> None:
    config = _Config.model_validate(raw)
    first = date.fromisoformat(start) if start else config.start
    last = date.fromisoformat(end) if end else config.end
    if (
        config.mode != "spot_daily"
        or first > last
        or config.portfolio.allocation != "equal_notional"
    ):
        raise ValueError("invalid spot configuration")
    modules, registrations = _load_plugins(config.plugins)
    costs = [module.COST_INPUTS for module in modules if hasattr(module, "COST_INPUTS")]
    if len(costs) != 1 or not callable(getattr(costs[0], "cost", None)):
        raise ValueError("spot replay requires exactly one cost inputs provider")
    providers = discover_batch_providers(modules)
    capabilities = {"trading_calendar", "spot-bars", "spot-distributions"}
    aliases = {name: config.dal.aliases.get(name, name) for name in capabilities}
    physical = set(aliases.values())
    if set(config.dal.sources) != physical or set(config.dal.revisions) != physical:
        raise ValueError("spot replay requires calendar, bars and distributions revisions")
    rows: dict[str, list[Any]] = {}
    provenance = []
    with TemporaryDirectory(prefix="spot-batch-") as temp:
        for capability in sorted(physical):
            paths = config.dal.revisions[capability]
            source = config.dal.sources[capability]
            if len(paths) != 1 or len(source) != 1 or source[0] not in providers:
                raise ValueError("spot replay requires one revision and provider per capability")
            root = base_dir / paths[0]
            provider = providers[source[0]].provider
            expected = config.dal.expected_records.get(capability)
            pin = RevisionRecord.model_validate(expected) if expected is not None else None
            revision = admit_receipt_file(
                root, getattr(provider, "receipt_name", "receipt.json"), pin
            )
            coverage = provider.coverage(revision)
            cells = {
                cell
                for cell in coverage.cells
                if cell.day is not None and first <= cell.day <= last
            }
            if capability == "trading_calendar":
                cells = {
                    CoverageCell(capability, first + timedelta(days=n), None)
                    for n in range((last - first).days + 1)
                }
            if not cells:
                raise ValueError(f"empty coverage for {capability}")
            preflight_options = {"expected_record": pin} if pin is not None else {}
            selected, admitted = cast(Any, select_preflight)(
                cells,
                source,
                providers,
                work_dir=Path(temp) / capability,
                revisions=(root,),
                persist_manifest=False,
                **preflight_options,
            )
            rows[capability] = [row for _, row in _merged_events(capability, admitted)]
            if aliases["trading_calendar"] == capability and capability != "trading_calendar":
                calendar = provider.calendar(revision)
                rows["trading_calendar"] = [
                    {
                        "day": str(row.get("day", row.get("trade_date"))),
                        "is_trading": row["is_trading"],
                    }
                    for row in calendar
                    if first <= _date(row.get("day", row.get("trade_date"))) <= last
                ]
            entry = _provenance(capability, selected, admitted)
            entry["revisions"][0]["receipt"] = revision.record.model_dump(mode="json")
            provenance.append(entry)
    if aliases["spot-bars"] != "spot-bars":
        rows["spot-bars"] = [
            row
            for row in rows[aliases["spot-bars"]]
            if row.get("type") not in ("distribution", "calendar")
        ]
    if aliases["spot-distributions"] != "spot-distributions":
        rows["spot-distributions"] = [
            row for row in rows[aliases["spot-distributions"]] if row.get("type") == "distribution"
        ]
    for row in rows["spot-distributions"]:
        required = {
            "day",
            "event_id",
            "symbol",
            "amount_per_unit",
            "publication_date",
            "record_date",
            "ex_date",
            "payment_date",
        }
        if any(row.get(key) is None for key in required):
            raise ValueError("missing generic distribution field")
    sessions = sorted(_date(row["day"]) for row in rows["trading_calendar"] if row["is_trading"])
    if not sessions:
        raise ValueError("calendar has no trading sessions")
    instances = []
    allocation = Decimal(str(config.portfolio.accounts[0].initial_capital)) / len(config.strategies)
    for index, spec in enumerate(config.strategies, 1):
        strategy = registrations[spec.klass](**spec.params)
        if (
            strategy.target_kind != "weights"
            or strategy.decision_timing != "next_close"
            or strategy.planning != "calendar"
            or type(strategy.warmup_sessions) is not int
            or strategy.warmup_sessions < 0
        ):
            raise ValueError("unsupported spot strategy")
        decision_start = config.decision_start or first
        execution_start = config.replay_start or decision_start
        if not first <= execution_start <= last:
            raise ValueError("invalid replay start")
        nav_sessions = tuple(day for day in sessions if day >= execution_start)
        if not nav_sessions:
            raise ValueError("replay has no trading sessions")
        warmup = [day for day in sessions if day < decision_start]
        if len(warmup) < max(strategy.warmup_sessions - 1, 0):
            raise ValueError("insufficient warmup sessions")
        strategy.plan([day for day in sessions if day >= decision_start], warmup)
        demanded = set(strategy.demands(first, last))
        available = {
            CoverageCell(capability, _date(row["day"]), row["symbol"])
            for capability in {"spot-bars", aliases["spot-bars"]}
            for row in rows["spot-bars"]
        }
        if not demanded <= available:
            raise ValueError("insufficient spot bar coverage")
        feed = GatewayFeed()
        session = open_session("gw-bar", feed=feed, cost_inputs=costs[0], bar_class="daily")
        coordinator = SpotBuyCoordinator(session=session, initial_cash=allocation)
        decisions: list[dict[str, Any]] = []
        strategy_checks: list[dict[str, Any]] = []
        fills: list[dict[str, Any]] = []
        ledger: list[dict[str, Any]] = []
        prices: dict[str, Decimal] = {}
        buy_hold_weights: dict[str, Decimal] = {}
        for n in range((last - first).days + 1):
            day = first + timedelta(days=n)
            for row in rows["spot-distributions"]:
                if _date(row["day"]) == day:
                    event = Distribution(
                        row["event_id"],
                        config.execution_symbols.get(row["symbol"], row["symbol"]),
                        date.fromisoformat(row["publication_date"]),
                        date.fromisoformat(row["record_date"]),
                        date.fromisoformat(row["ex_date"]),
                        date.fromisoformat(row["payment_date"]),
                        Decimal(row["amount_per_unit"]),
                    )
                    coordinator.ledger.add_distribution(event, day)
            bars = [row for row in rows["spot-bars"] if _date(row["day"]) == day]
            for row in bars:
                stamp = _stamp(row["timestamp"])
                prices[config.execution_symbols.get(row["symbol"], row["symbol"])] = Decimal(
                    str(row["close"])
                )
                feed.push(
                    Bar(
                        symbol=config.execution_symbols.get(row["symbol"], row["symbol"]),
                        timestamp=stamp,
                        open_time=stamp,
                        trading_date=day,
                        open=row["open"],
                        high=row["high"],
                        low=row["low"],
                        close=row["close"],
                        volume=row["volume"],
                    )
                )
            for report in coordinator.drain():
                command = next(c for c in coordinator.commands if c.order_id == report.order_id)
                fills.append(
                    {
                        "order_id": command.order_id,
                        "side": command.side,
                        "timestamp": str(report.venue_clock),
                        "symbol": command.symbol,
                        "price": report.price,
                        "exact_quantity": report.exact_quantity,
                        "fee": report.fee,
                    }
                )
            if day in sessions and day >= decision_start and bars:
                stamp = _stamp(bars[0]["timestamp"])
                view = AsOfView(
                    {strategy.clock: rows["spot-bars"]},
                    capabilities={strategy.clock},
                    dated_capabilities=set(),
                    as_of=stamp,
                    day=day,
                    calendar=tuple(sessions),
                    lookback_sessions=strategy.lookback_sessions,
                    verified_clock=strategy.clock,
                )
                targets = strategy.decide(stamp, view)
                drain = getattr(strategy, "drain_decision_records", None)
                if drain is not None:
                    for record in drain():
                        strategy_checks.append(
                            {"as_of": str(stamp), "payload": json.dumps(record, allow_nan=False)}
                        )
                for symbol, weight in targets:
                    if symbol not in strategy.products or not 0 <= weight <= 1:
                        raise ValueError("invalid spot target")
                    decisions.append({"as_of": str(stamp), "symbol": symbol, "weight": weight})
                positive = [(symbol, weight) for symbol, weight in targets if weight > 0]
                held = sorted(
                    symbol
                    for symbol in {
                        config.execution_symbols.get(product, product)
                        for product in strategy.products
                    }
                    if coordinator.ledger.holding(symbol) > 0
                )
                if len({symbol for symbol, _ in targets}) != len(targets):
                    raise ValueError("duplicate spot target")
                positive_ids = {
                    config.execution_symbols.get(symbol, symbol) for symbol, _ in positive
                }
                multi_hold = len(positive) > 1 or bool(buy_hold_weights)
                if multi_hold and targets:
                    if not buy_hold_weights and held:
                        initial = coordinator.target
                        if initial is None or held != [initial.identity]:
                            raise ValueError("unsupported buy-and-hold transition")
                        buy_hold_weights[initial.identity] = Decimal(str(initial.weight))
                    weights = {
                        config.execution_symbols.get(symbol, symbol): Decimal(str(weight))
                        for symbol, weight in positive
                    }
                    if any(
                        weights.get(symbol, Decimal(0)) != weight
                        for symbol, weight in buy_hold_weights.items()
                    ):
                        raise ValueError("unsupported buy-and-hold reduction or rebalance")
                    if any(symbol not in positive_ids for symbol in held):
                        raise ValueError("unsupported buy-and-hold reduction")
                    new = [
                        (symbol, weight)
                        for symbol, weight in positive
                        if config.execution_symbols.get(symbol, symbol) not in buy_hold_weights
                    ]
                    if (
                        sum((allocation * Decimal(str(weight)) for _, weight in new), Decimal(0))
                        > coordinator.ledger.cash
                    ):
                        raise ValueError("insufficient available cash")
                    position = sessions.index(day)
                    if new and position + 1 >= len(sessions):
                        raise ValueError("target lacks next trading session")
                    from joseph_alpha import build_spot_targets  # type: ignore[import-untyped]

                    for symbol, weight in new:
                        next_rows = [
                            row
                            for row in rows["spot-bars"]
                            if row["symbol"] == symbol
                            and _date(row["day"]) == sessions[position + 1]
                        ]
                        if len(next_rows) != 1:
                            raise ValueError("missing execution close")
                        target = build_spot_targets(
                            stamp,
                            [(symbol, weight)],
                            lambda _, w: w,
                            {symbol: config.execution_symbols.get(symbol, symbol)},
                        )[0]
                        coordinator.submit(
                            target=target,
                            allocation=allocation,
                            order_id=f"spot-{index}-{n}-{len(buy_hold_weights)}",
                            execution_close=_stamp(next_rows[0]["timestamp"]),
                        )
                        buy_hold_weights[target.identity] = Decimal(str(weight))
                    coordinator.drain()
                    positive = []
                    targets = []
                if len(held) > 1 and not multi_hold:
                    raise ValueError("spot rotation requires at most one holding")
                if targets and not positive and held:
                    held_symbol = held[0]
                    if coordinator.ledger.holding(held_symbol) > 0:
                        from joseph_alpha import build_spot_targets

                        symbol = targets[0][0]
                        target = build_spot_targets(
                            stamp,
                            [(symbol, 0.0)],
                            lambda _, w: w,
                            {symbol: config.execution_symbols.get(symbol, symbol)},
                        )[0]
                        position = sessions.index(day)
                        if position + 1 >= len(sessions):
                            raise ValueError("target lacks next trading session")
                        next_rows = [
                            row
                            for row in rows["spot-bars"]
                            if config.execution_symbols.get(row["symbol"], row["symbol"])
                            == held_symbol
                            and _date(row["day"]) == sessions[position + 1]
                        ]
                        if len(next_rows) != 1:
                            raise ValueError("missing execution close")
                        coordinator.rotate(
                            target=target,
                            sell_symbol=held_symbol,
                            sell_order_id=f"sell-{index}-{n}",
                            buy_order_id=f"buy-{index}-{n}",
                            execution_close=_stamp(next_rows[0]["timestamp"]),
                        )
                        coordinator.drain()
                for symbol, weight in positive:
                    if weight == 1 and held == [config.execution_symbols.get(symbol, symbol)]:
                        continue
                    position = sessions.index(day)
                    if position + 1 >= len(sessions):
                        raise ValueError("target lacks next trading session")
                    next_rows = [
                        row
                        for row in rows["spot-bars"]
                        if row["symbol"] == symbol and _date(row["day"]) == sessions[position + 1]
                    ]
                    if len(next_rows) != 1:
                        raise ValueError("missing execution close")
                    from joseph_alpha import build_spot_targets

                    target = build_spot_targets(
                        stamp,
                        [(symbol, weight)],
                        lambda _, w: w,
                        {symbol: config.execution_symbols.get(symbol, symbol)},
                    )[0]
                    close = _stamp(next_rows[0]["timestamp"])
                    if coordinator.command is None:
                        coordinator.submit(
                            target=target,
                            allocation=allocation,
                            order_id=f"spot-{index}-{n}",
                            execution_close=close,
                        )
                    else:
                        if len(held) != 1:
                            raise ValueError("spot rotation requires one holding")
                        coordinator.rotate(
                            target=target,
                            sell_symbol=held[0],
                            sell_order_id=f"sell-{index}-{n}",
                            buy_order_id=f"buy-{index}-{n}",
                            execution_close=close,
                        )
                    coordinator.drain()
            snapshot = coordinator.ledger.publish(day, prices)
            ledger.append(
                {
                    "day": day,
                    "positions": snapshot["positions"],
                    "cash": cast(dict[str, Any], snapshot["cash"])["amount"],
                    "receivables": snapshot["receivables"],
                    "nav": cast(dict[str, Any], snapshot["nav"])["amount"],
                }
            )
        instances.append(
            BatchInstanceResult(
                instance_id=f"strategy-{index}",
                klass=spec.klass,
                days=(),
                provenance=provenance,
                decision_timing="next_close",
                sessions=tuple(sessions),
                nav_sessions=nav_sessions,
                nav_start=execution_start,
                decisions_recorded=True,
                spot_tables={
                    "decisions": decisions,
                    "strategy_checks": strategy_checks,
                    "orders": [
                        {
                            "order_id": c.order_id,
                            "side": c.side,
                            "symbol": c.symbol,
                            "timing": c.timing,
                            "as_of": str(c.as_of),
                            "quantity": c.quantity,
                            "exact_quantity": c.exact_quantity,
                            "cash_budget": c.cash_budget,
                            "funding_order_ids": list(c.funding_order_ids or ()),
                        }
                        for c in coordinator.commands
                    ],
                    "fills": fills,
                    "spot_ledger": ledger,
                    "nav": [
                        {"day": row["day"], "nav": row["nav"]}
                        for row in ledger
                        if row["day"] in nav_sessions
                    ],
                },
            )
        )
    reserve_output(output)
    write_results(
        output,
        first,
        last,
        instances,
        date_source="cli" if start else "config",
        configuration=config,
        base_dir=base_dir,
    )
