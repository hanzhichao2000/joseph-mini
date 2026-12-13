"""Publish and read complete Mini batch results."""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError, version
from math import fsum, isfinite
from pathlib import Path
from typing import Any, Literal, TextIO

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from joseph_mini.oms import LogicalOrderSummary, RemainderRecord
from joseph_mini.trading.day_engine import DayResult
from joseph_mini.trading.ledger import EntryType

_JSON_DICT = TypeAdapter(dict[str, Any])
_INCOMPLETE = ".batch-incomplete"
_MANIFEST = "manifest.json"
_RUN = "run.json"
_TABLES = ("daily", "fills", "positions", "ledger")
_TRACE_TABLES = ("orders", "decisions", "allocations", "actions")
_PACKAGES = (
    "joseph-mini",
    "joseph-dal",
    "joseph-api",
    "joseph-alpha",
    "joseph-trading-gw",
    "joseph-trading-gw-bar",
    "pyarrow",
)
_SECRET_KEY = re.compile(r"TOKEN|KEY|SECRET|PASSWORD", re.IGNORECASE)
_PUBLIC_EXECUTION_PARAMS = frozenset(
    {"slices", "interval_seconds", "deadline_offset_seconds", "chase_remainder"}
)
_ABSOLUTE_PATH = re.compile(r"""(?<![\w/])/[^\s"'<>|,;\][{}()]+""")
_SCHEMAS = {
    "daily": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("equity", pa.float64(), nullable=False),
            pa.field("settlement_pnl", pa.float64(), nullable=False),
            pa.field("account_margin", pa.float64(), nullable=False),
            pa.field("fees", pa.float64(), nullable=False),
            pa.field("fill_count", pa.int64(), nullable=False),
        ]
    ),
    "fills": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("timestamp", pa.string(), nullable=False),
            pa.field("fill_id", pa.string(), nullable=False),
            pa.field("order_id", pa.string(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("side", pa.string(), nullable=False),
            pa.field("offset", pa.string(), nullable=False),
            pa.field("fill_price", pa.float64(), nullable=False),
            pa.field("fill_quantity", pa.float64(), nullable=False),
            pa.field("fee", pa.float64(), nullable=False),
            pa.field("submitted_at", pa.string()),
            pa.field("filled_at", pa.string(), nullable=False),
        ]
    ),
    "positions": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("direction", pa.string(), nullable=False),
            pa.field("quantity", pa.float64(), nullable=False),
            pa.field("avg_price", pa.float64(), nullable=False),
            pa.field("margin", pa.float64(), nullable=False),
        ]
    ),
    "ledger": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("timestamp", pa.string(), nullable=False),
            pa.field("entry_id", pa.string(), nullable=False),
            pa.field("entry_type", pa.string(), nullable=False),
            pa.field("amount", pa.float64(), nullable=False),
            pa.field("balance_after", pa.float64(), nullable=False),
            pa.field("source_id", pa.string()),
            pa.field("symbol", pa.string()),
        ]
    ),
    "orders": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("order_id", pa.string(), nullable=False),
            pa.field("decision_id", pa.string()),
            pa.field("kind", pa.string(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("side", pa.string(), nullable=False),
            pa.field("offset", pa.string(), nullable=False),
            pa.field("quantity", pa.float64(), nullable=False),
            pa.field("status", pa.string(), nullable=False),
            pa.field("filled_quantity", pa.float64(), nullable=False),
            pa.field("average_fill_price", pa.float64()),
            pa.field("reason", pa.string()),
            pa.field("submitted_at", pa.string()),
            pa.field("placed_at", pa.string()),
            pa.field("filled_at", pa.string()),
        ]
    ),
    "actions": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("timestamp", pa.string(), nullable=False),
            pa.field("order_id", pa.string(), nullable=False),
            pa.field("decision_id", pa.string(), nullable=False),
            pa.field("action", pa.string(), nullable=False),
            pa.field("reason", pa.string(), nullable=False),
            pa.field("required_margin", pa.float64(), nullable=False),
            pa.field("available_margin", pa.float64(), nullable=False),
        ]
    ),
    "decisions": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("decision_id", pa.string(), nullable=False),
            pa.field("timestamp", pa.string(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("target_quantity", pa.float64()),
            pa.field("weight", pa.float64()),
            pa.field("payload", pa.string()),
        ]
    ),
    "allocations": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("decision_id", pa.string(), nullable=False),
            pa.field("requested_quantity", pa.float64()),
            pa.field("admitted_quantity", pa.float64()),
            pa.field("share", pa.float64()),
            pa.field("notional", pa.float64()),
            pa.field("reason", pa.string()),
        ]
    ),
}


_SPLIT_ORDERS_SCHEMA = _SCHEMAS["orders"].append(pa.field("logical_order_id", pa.string()))
_SPLIT_SCHEMAS = {
    "logical_orders": pa.schema(
        [
            pa.field("logical_order_id", pa.string(), nullable=False),
            pa.field("decision_id", pa.string(), nullable=False),
            pa.field("requested_quantity", pa.float64(), nullable=False),
            pa.field("filled_quantity", pa.float64(), nullable=False),
            pa.field("remaining_quantity", pa.float64(), nullable=False),
            pa.field("in_flight_quantity", pa.float64(), nullable=False),
            pa.field("average_fill_price", pa.float64()),
            pa.field("status", pa.string(), nullable=False),
            pa.field("terminal_reason", pa.string()),
            pa.field("physical_order_count", pa.int64(), nullable=False),
        ]
    ),
    "remainders": pa.schema(
        [
            pa.field("logical_order_id", pa.string(), nullable=False),
            pa.field("physical_order_id", pa.string(), nullable=False),
            pa.field("ended_quantity", pa.float64(), nullable=False),
            pa.field("chased_quantity", pa.float64(), nullable=False),
            pa.field("abandoned_quantity", pa.float64(), nullable=False),
            pa.field("reason", pa.string(), nullable=False),
        ]
    ),
}


@dataclass(frozen=True)
class BatchInstanceResult:
    instance_id: str
    klass: str
    days: tuple[tuple[date, DayResult], ...]
    provenance: list[dict[str, Any]]
    decision_timing: str
    planning: list[dict[str, Any]] = field(default_factory=list)
    sessions: tuple[date, ...] = ()
    nav_sessions: tuple[date, ...] = ()
    nav_start: date | None = None
    warmup_dates: tuple[date, ...] = ()
    identity: dict[str, Any] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    decisions_recorded: bool = False
    universe: list[dict[str, Any]] = field(default_factory=list)
    allocation_context: Mapping[tuple[date, int], dict[str, Any]] = field(default_factory=dict)
    universe_gaps: list[dict[str, Any]] = field(default_factory=list)
    input_bounds: Mapping[str, Any] = field(default_factory=lambda: {"bounded": False})
    split_trace: bool = False
    logical_orders: tuple[LogicalOrderSummary, ...] = ()
    remainders: tuple[RemainderRecord, ...] = ()
    physical_logical_ids: Mapping[str, str | None] = field(default_factory=dict)
    spot_tables: Mapping[str, list[dict[str, Any]]] | None = None


@dataclass(frozen=True)
class PublishedInstance:
    summary: dict[str, Any]
    tables: dict[str, pa.Table]


@dataclass(frozen=True)
class PublishedBatch:
    manifest: dict[str, Any]
    instances: dict[str, PublishedInstance]
    run: dict[str, Any] | None = None


class _Summary(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    terminal_equity: float
    total_fees: float
    fill_count: int = Field(ge=0)


class _ManifestInstance(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    instance_id: str
    klass: str = Field(min_length=1)
    provenance: list[dict[str, Any]]
    decision_timing: Literal["next_open", "same_close", "next_close"]
    look_ahead_sensitive: bool
    files: dict[str, str]
    decisions_recorded: bool | None = None


class _Manifest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    format_version: Literal["v1", "v2", "v3"]
    receipts: dict[str, dict[str, Any]] | None = None
    status: Literal["complete"]
    start: date
    end: date
    instances: list[_ManifestInstance] = Field(min_length=1)
    date_source: str | None = None
    run: str | None = None
    runtime: dict[str, str] | None = None


class _WindowReceipt(dict[str, Any]):
    """A window receipt converted to JSON values and shared by its scoped reads."""


def _receipt_key(receipt: Mapping[str, Any], receipts: Mapping[str, dict[str, Any]]) -> str:
    parts = [receipt.get(name) for name in ("source", "revision_id", "content_digest")]
    if all(isinstance(part, str) and part for part in parts):
        candidate = ":".join(str(part) for part in parts)
        if candidate not in receipts or receipts[candidate] == receipt:
            return candidate
    encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"sha256:{hashlib.sha256(encoded.encode('utf-8')).hexdigest()}"


def _manifest_document(manifest: _Manifest) -> dict[str, Any]:
    if manifest.format_version == "v3":
        receipts_v3: dict[str, dict[str, Any]] = {}
        memo: dict[int, str] = {}
        exclusions_v3: dict[int, Any] = {}
        entries: list[tuple[int, int, int | None, str]] = []
        for instance_index, instance in enumerate(manifest.instances):
            for source_index, source in enumerate(instance.provenance):
                for revision_index, entry in [
                    (None, source),
                    *enumerate(source.get("revisions", [])),
                ]:
                    if not isinstance(entry, dict) or not isinstance(entry.get("receipt"), dict):
                        continue
                    receipt = entry["receipt"]
                    identity = id(receipt)
                    key = memo.get(identity) if isinstance(receipt, _WindowReceipt) else None
                    if key is None:
                        if not isinstance(receipt, _WindowReceipt):
                            receipt = _JSON_DICT.dump_python(receipt, mode="json")
                        key = _receipt_key(receipt, receipts_v3)
                        receipts_v3[key] = receipt
                        if isinstance(receipt, _WindowReceipt):
                            memo[identity] = key
                    entries.append((instance_index, source_index, revision_index, key))
                    sources = exclusions_v3.setdefault(instance_index, {"provenance": {}})
                    source_exclusion = sources["provenance"].setdefault(source_index, {})
                    if revision_index is None:
                        source_exclusion["receipt"] = True
                    else:
                        source_exclusion.setdefault("revisions", {})[revision_index] = {"receipt"}
        document = manifest.model_dump(
            mode="json", exclude={"instances": exclusions_v3, "receipts": True}
        )
        for instance_index, source_index, revision_index, key in entries:
            source = document["instances"][instance_index]["provenance"][source_index]
            entry = source if revision_index is None else source["revisions"][revision_index]
            entry["receipt_ref"] = key
        document["receipts"] = receipts_v3
        return document
    # Serializing shared receipts again would expand them into one full copy per read.
    # They already contain JSON values, and the writer streams the same inline receipts.
    receipts: dict[tuple[int, int, int], _WindowReceipt] = {}
    exclusions: dict[int, Any] = {}
    for instance_index, instance in enumerate(manifest.instances):
        for source_index, source in enumerate(instance.provenance):
            revisions = source.get("revisions")
            if not isinstance(revisions, list):
                continue
            for revision_index, revision in enumerate(revisions):
                if not isinstance(revision, dict):
                    continue
                receipt = revision.get("receipt")
                if isinstance(receipt, _WindowReceipt):
                    receipts[instance_index, source_index, revision_index] = receipt
                    sources = exclusions.setdefault(instance_index, {"provenance": {}})
                    entry = sources["provenance"].setdefault(source_index, {"revisions": {}})
                    entry["revisions"][revision_index] = {"receipt"}

    document = manifest.model_dump(mode="json", exclude={"instances": exclusions, "receipts": True})
    for (instance_index, source_index, revision_index), receipt in receipts.items():
        source = document["instances"][instance_index]["provenance"][source_index]
        source["revisions"][revision_index]["receipt"] = receipt
    return document


def _decision_id(order_id: str) -> str | None:
    match = re.fullmatch(r"target-(\d{4}-\d{2}-\d{2})-(\d+)-\d+", order_id)
    return f"{match[1]}#{int(match[2])}" if match else None


def _submission(order_id: str) -> tuple[date, int] | None:
    """The submission day and opportunity a decision order was placed for."""
    match = re.fullmatch(r"target-(\d{4}-\d{2}-\d{2})-(\d+)-\d+", order_id)
    return (date.fromisoformat(match[1]), int(match[2])) if match else None


_SPOT_SCHEMAS = {
    "nav": pa.schema(
        [pa.field("day", pa.date32(), nullable=False), pa.field("nav", pa.string(), nullable=False)]
    ),
    "strategy_checks": pa.schema(
        [
            pa.field("as_of", pa.string(), nullable=False),
            pa.field("payload", pa.string(), nullable=False),
        ]
    ),
    "decisions": pa.schema(
        [
            pa.field("as_of", pa.string(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("weight", pa.float64(), nullable=False),
        ]
    ),
    "orders": pa.schema(
        [
            pa.field("order_id", pa.string(), nullable=False),
            pa.field("side", pa.string(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("timing", pa.string(), nullable=False),
            pa.field("as_of", pa.string(), nullable=False),
            pa.field("quantity", pa.float64()),
            pa.field("exact_quantity", pa.string()),
            pa.field("cash_budget", pa.float64()),
            pa.field("funding_order_ids", pa.list_(pa.string()), nullable=False),
        ]
    ),
    "fills": pa.schema(
        [
            pa.field("order_id", pa.string(), nullable=False),
            pa.field("side", pa.string(), nullable=False),
            pa.field("timestamp", pa.string(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("price", pa.float64(), nullable=False),
            pa.field("exact_quantity", pa.string(), nullable=False),
            pa.field("fee", pa.float64(), nullable=False),
        ]
    ),
    "spot_ledger": pa.schema(
        [
            pa.field("day", pa.date32(), nullable=False),
            pa.field(
                "positions",
                pa.list_(
                    pa.struct(
                        [pa.field("symbol", pa.string()), pa.field("exact_quantity", pa.string())]
                    )
                ),
                nullable=False,
            ),
            pa.field("cash", pa.string(), nullable=False),
            pa.field(
                "receivables",
                pa.list_(
                    pa.struct([pa.field("event_id", pa.string()), pa.field("amount", pa.string())])
                ),
                nullable=False,
            ),
            pa.field("nav", pa.string(), nullable=False),
        ]
    ),
}


def _files(
    instance_id: str, trace: bool, split_trace: bool = False, spot: bool = False
) -> dict[str, str]:
    if spot:
        return {
            "summary": f"{instance_id}/summary.json",
            **{name: f"{instance_id}/{name}.parquet" for name in _SPOT_SCHEMAS},
        }
    return {
        "summary": f"{instance_id}/summary.json",
        **{
            name: f"{instance_id}/{name}.parquet"
            for name in _TABLES
            + (_TRACE_TABLES if trace else ())
            + (tuple(_SPLIT_SCHEMAS) if split_trace else ())
        },
    }


def _project(value: Any, base_dir: Path | None) -> Any:
    """Reduce paths outside the base directory to file names and secret-looking values to a marker."""
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if _SECRET_KEY.search(str(key)) else _project(item, base_dir)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_project(item, base_dir) for item in value]
    if not isinstance(value, str):
        return value

    def file_name(match: re.Match[str]) -> str:
        path = Path(match.group())
        if base_dir is not None:
            try:
                return str(path.resolve().relative_to(base_dir.resolve()))
            except ValueError:
                pass
        return path.name or "[ROOT]"

    return _ABSOLUTE_PATH.sub(file_name, value)


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def reserve_output(path: Path) -> None:
    """Reserve a new or empty directory for one writer."""
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or any(path.iterdir()):
        raise ValueError(f"output directory must be new or empty: {path}")
    (path / _INCOMPLETE).touch(exist_ok=False)


def _contains_window_receipt(value: Any) -> bool:
    seen: set[int] = set()
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, _WindowReceipt):
            return True
        if isinstance(current, (dict, list, tuple)) and id(current) not in seen:
            seen.add(id(current))
            pending.extend(current.values() if isinstance(current, dict) else current)
    return False


def _write_json_with_receipt_cache(
    file: TextIO,
    value: Any,
    *,
    indent: int,
    cache: dict[tuple[int, int], str],
    active: set[int],
) -> None:
    if isinstance(value, _WindowReceipt):
        key = (id(value), indent)
        if key not in cache:
            raw = json.dumps(value, indent=2, allow_nan=False)
            cache[key] = raw.replace("\n", "\n" + " " * indent)
        file.write(cache[key])
    elif isinstance(value, (dict, list, tuple)):
        marker = id(value)
        if marker in active:
            raise ValueError("Circular reference detected")
        active.add(marker)
        try:
            is_dict = isinstance(value, dict)
            opening, closing = ("{", "}") if is_dict else ("[", "]")
            file.write(opening)
            if value:
                entries = value.items() if isinstance(value, dict) else enumerate(value)
                for index, (key, item) in enumerate(entries):
                    file.write(("\n" if index == 0 else ",\n") + " " * (indent + 2))
                    if is_dict:
                        if isinstance(key, str):
                            encoded_key = json.dumps(key, allow_nan=False)
                        elif key is None or isinstance(key, (bool, int, float)):
                            encoded_key = json.dumps(json.dumps(key, allow_nan=False))
                        else:
                            raise TypeError(
                                f"keys must be str, int, float, bool or None, not {type(key).__name__}"
                            )
                        file.write(encoded_key + ": ")
                    _write_json_with_receipt_cache(
                        file, item, indent=indent + 2, cache=cache, active=active
                    )
                file.write("\n" + " " * indent)
            file.write(closing)
        finally:
            active.remove(marker)
    else:
        file.write(json.dumps(value, allow_nan=False))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", buffering=1 << 20) as file:
        if _contains_window_receipt(data):
            _write_json_with_receipt_cache(file, data, indent=0, cache={}, active=set())
        else:
            json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def _instance_rows(instance: BatchInstanceResult, trace: bool) -> dict[str, list[dict[str, Any]]]:
    names = _TABLES + (_TRACE_TABLES if trace else ())
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    if instance.split_trace:
        rows["logical_orders"] = [asdict(item) for item in instance.logical_orders]
        rows["remainders"] = [asdict(item) for item in instance.remainders]
    logical_decisions = {
        item.logical_order_id: item.decision_id for item in instance.logical_orders
    }
    seen_entries: set[str] = set()
    for day, result in instance.days:
        fees: dict[str, float] = {}
        for entry in result.entries:
            if entry.entry_id in seen_entries:
                continue
            seen_entries.add(entry.entry_id)
            if entry.entry_type == EntryType.COMMISSION and entry.source_id is not None:
                fees[entry.source_id] = -entry.amount
            rows["ledger"].append(
                {
                    "trading_date": day,
                    "timestamp": entry.timestamp.isoformat(),
                    "entry_id": entry.entry_id,
                    "entry_type": entry.entry_type.value,
                    "amount": entry.amount,
                    "balance_after": entry.balance_after,
                    "source_id": entry.source_id,
                    "symbol": entry.symbol,
                }
            )
        rows["daily"].append(
            {
                "trading_date": day,
                "equity": result.capital,
                "settlement_pnl": result.settlement_pnl,
                "account_margin": result.account_margin,
                "fees": fsum(fees.values()),
                "fill_count": len(result.fills),
            }
        )
        submitted = {snapshot.order_id: snapshot.submitted_at for snapshot in result.orders}
        for fill in result.fills:
            submitted_at = submitted.get(fill.order_id)
            rows["fills"].append(
                {
                    "trading_date": day,
                    "timestamp": fill.timestamp.isoformat(),
                    "submitted_at": submitted_at.isoformat() if submitted_at else None,
                    "filled_at": fill.timestamp.isoformat(),
                    "fill_id": fill.fill_id,
                    "order_id": fill.order_id,
                    "symbol": fill.symbol,
                    "side": fill.side,
                    "offset": fill.offset,
                    "fill_price": fill.fill_price,
                    "fill_quantity": fill.fill_quantity,
                    "fee": fees[fill.fill_id],
                }
            )
        for position in result.positions:
            rows["positions"].append(
                {
                    "trading_date": day,
                    "symbol": position.symbol,
                    "direction": position.direction,
                    "quantity": position.quantity,
                    "avg_price": position.avg_price,
                    "margin": position.margin,
                }
            )
        if trace:
            for snapshot in result.orders:
                logical_id = (
                    instance.physical_logical_ids.get(snapshot.order_id)
                    if instance.split_trace
                    else None
                )
                if logical_id is not None:
                    decision_id = logical_decisions.get(logical_id)
                else:
                    submission = _submission(snapshot.order_id)
                    linked = (
                        instance.allocation_context.get(submission, {})
                        if submission is not None
                        else {}
                    )
                    decision_id = linked.get("decision_id") or _decision_id(snapshot.order_id)
                kind = (
                    "finalization"
                    if snapshot.order_id.startswith("backtest-finalize-")
                    else "decision"
                    if decision_id
                    else "other"
                )
                rows["orders"].append(
                    {
                        "trading_date": day,
                        "order_id": snapshot.order_id,
                        **({"logical_order_id": logical_id} if instance.split_trace else {}),
                        "decision_id": decision_id,
                        "kind": kind,
                        "symbol": snapshot.symbol,
                        "side": snapshot.side,
                        "offset": snapshot.offset,
                        "quantity": snapshot.quantity,
                        "status": snapshot.status,
                        "filled_quantity": snapshot.filled_quantity,
                        "average_fill_price": snapshot.average_fill_price,
                        "submitted_at": (
                            snapshot.submitted_at.isoformat() if snapshot.submitted_at else None
                        ),
                        "placed_at": snapshot.placed_at.isoformat() if snapshot.placed_at else None,
                        "filled_at": snapshot.filled_at.isoformat() if snapshot.filled_at else None,
                        "reason": snapshot.reason,
                    }
                )
            for action in result.actions:
                logical_id = (
                    instance.physical_logical_ids.get(action.order_id)
                    if instance.split_trace
                    else None
                )
                if logical_id is not None and logical_id in logical_decisions:
                    action_decision_id = logical_decisions[logical_id]
                else:
                    submission = _submission(action.order_id)
                    linked = instance.allocation_context.get(submission, {}) if submission else {}
                    action_decision_id = linked.get("decision_id") or action.decision_id
                rows["actions"].append(
                    {
                        "trading_date": action.trading_date,
                        "timestamp": action.timestamp.isoformat(),
                        "order_id": action.order_id,
                        "decision_id": action_decision_id,
                        "action": action.action,
                        "reason": action.reason,
                        "required_margin": action.required_margin,
                        "available_margin": action.available_margin,
                    }
                )
            for request in result.allocations:
                context = instance.allocation_context.get((day, request.opportunity_index), {})
                rows["allocations"].append(
                    {
                        "trading_date": day,
                        "decision_id": context.get(
                            "decision_id", f"{day.isoformat()}#{request.opportunity_index}"
                        ),
                        "requested_quantity": request.requested_quantity,
                        "admitted_quantity": request.admitted_quantity,
                        "share": context.get("share"),
                        "notional": context.get("notional"),
                        "reason": request.reason,
                    }
                )
        for gap in instance.universe_gaps:
            if gap["trading_date"] == day:
                rows["allocations"].append(
                    {
                        "trading_date": day,
                        "decision_id": gap["decision_id"],
                        "requested_quantity": None,
                        "admitted_quantity": None,
                        "share": None,
                        "notional": None,
                        "reason": gap["reason"],
                    }
                )
    if trace:
        for record in instance.decisions:
            stamp = record["timestamp"]
            rows["decisions"].append(
                {
                    "trading_date": record["trading_date"],
                    "decision_id": record["decision_id"],
                    "timestamp": stamp.isoformat() if hasattr(stamp, "isoformat") else str(stamp),
                    "symbol": record["symbol"],
                    "target_quantity": record.get("target_quantity"),
                    "weight": record.get("weight"),
                    "payload": json.dumps(record.get("inputs"), sort_keys=True, default=str),
                }
            )
    return rows


def _redact_execution_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _redact_execution_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_execution_value(item) for item in value]
    return "[REDACTED]"


def _project_execution_params(params: dict[str, Any]) -> dict[str, Any]:
    projected = {}
    for key, value in params.items():
        safe_scalar = type(value) is bool or (type(value) in (int, float) and isfinite(value))
        projected[key] = (
            value
            if key in _PUBLIC_EXECUTION_PARAMS and safe_scalar
            else _redact_execution_value(value)
        )
    return projected


def _run_document(
    start: date,
    end: date,
    date_source: str,
    configuration: Any,
    instances: Sequence[BatchInstanceResult],
    base_dir: Path | None,
    runtime_config: dict[str, str] | None = None,
) -> dict[str, Any]:
    dumped = (
        configuration.model_dump(
            mode="json",
            exclude={
                name
                for name in ("settlement_cutoffs", "session_close")
                if getattr(configuration, name, None) is None
            },
        )
        if hasattr(configuration, "model_dump")
        else configuration
    )
    if isinstance(dumped, dict) and dumped.get("execution_params") == {}:
        dumped = {key: value for key, value in dumped.items() if key != "execution_params"}
    elif isinstance(dumped, dict) and "execution_params" in dumped:
        dumped["execution_params"] = _project_execution_params(dumped["execution_params"])
    return {
        "format_version": 1,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "date_source": date_source,
        "configuration": _project(dumped, base_dir),
        "runtime": runtime_config,
        "strategies": [
            {
                "instance_id": instance.instance_id,
                "klass": instance.klass,
                "identity": instance.identity,
                "sessions": [day.isoformat() for day in instance.sessions],
                **(
                    {
                        "nav_sessions": [day.isoformat() for day in instance.nav_sessions],
                        "nav_start": instance.nav_start.isoformat() if instance.nav_start else None,
                    }
                    if instance.spot_tables is not None
                    else {}
                ),
                "warmup_dates": [day.isoformat() for day in instance.warmup_dates],
                "planning": instance.planning,
                "universe": instance.universe,
                "input_bounds": instance.input_bounds,
            }
            for instance in instances
        ],
        "versions": {"python": platform.python_version(), **{p: _version(p) for p in _PACKAGES}},
    }


def _validate_spot_tables(
    tables: Mapping[str, Any],
    start: date,
    end: date,
    sessions: Sequence[date],
    nav_start: date | None,
    nav_sessions: Sequence[date],
) -> None:
    for check in tables["strategy_checks"]:
        try:
            stamp = datetime.fromisoformat(check["as_of"])
            json.loads(
                check["payload"],
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
            )
            if stamp.tzinfo is None or not start <= stamp.date() <= end:
                raise ValueError("invalid strategy check timestamp")
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("invalid strategy check") from exc
    orders = tables["orders"]
    by_id = {order["order_id"]: order for order in orders}
    if len(by_id) != len(orders):
        raise ValueError("duplicate spot order")
    for order in orders:
        if (
            not order["order_id"]
            or not order["symbol"]
            or order["side"] not in ("BUY", "SELL")
            or order["timing"] != "next_close"
            or not order["as_of"]
            or any(
                ref not in by_id or ref == order["order_id"] for ref in order["funding_order_ids"]
            )
        ):
            raise ValueError("invalid spot order")
    for fill in tables["fills"]:
        order = by_id.get(fill.get("order_id"))
        if (
            order is None
            or fill.get("side") != order["side"]
            or fill.get("symbol") != order["symbol"]
        ):
            raise ValueError("spot fill does not match order")
    ledger = tables["spot_ledger"]
    dates = [row["day"] for row in ledger]
    if not dates or dates != sorted(set(dates)) or dates[0] < start or dates[-1] > end:
        raise ValueError("invalid spot replay days")
    nav = tables["nav"]
    nav_dates = [row["day"] for row in nav]
    if (
        nav_start is None
        or not start <= nav_start <= end
        or not sessions
        or list(sessions) != sorted(set(sessions))
        or sessions[0] < start
        or sessions[-1] > end
        or not nav_sessions
        or list(nav_sessions) != [day for day in sessions if day >= nav_start]
        or nav_dates != list(nav_sessions)
    ):
        raise ValueError("invalid nav days")
    ledger_nav = {row["day"]: row["nav"] for row in ledger}
    for row in nav:
        try:
            value = Decimal(row["nav"])
            if (
                not value.is_finite()
                or row["day"] not in ledger_nav
                or value != Decimal(ledger_nav[row["day"]])
            ):
                raise ValueError("invalid nav value")
        except (InvalidOperation, TypeError) as exc:
            raise ValueError("invalid nav value") from exc
    quantities = [row["exact_quantity"] for row in tables["fills"]]
    quantities.extend(position["exact_quantity"] for row in ledger for position in row["positions"])
    for quantity in quantities:
        try:
            value = Decimal(quantity)
            if not value.is_finite() or value <= 0:
                raise ValueError("invalid spot exact quantity")
        except (InvalidOperation, TypeError) as exc:
            raise ValueError("invalid spot exact quantity") from exc


def write_results(
    path: Path,
    start: date,
    end: date,
    instances: Sequence[BatchInstanceResult],
    *,
    date_source: str | None = None,
    configuration: Any = None,
    base_dir: Path | None = None,
    runtime_config: dict[str, str] | None = None,
) -> None:
    """Write instance files and traced run metadata, then atomically publish the manifest."""
    reservation = path / _INCOMPLETE
    if set(path.iterdir()) != {reservation}:
        raise ValueError("batch output requires a fresh reservation")
    if start > end:
        raise ValueError("invalid batch result interval")
    trace = date_source is not None
    format_version: Literal["v1", "v3"] = "v3" if trace else "v1"
    manifest = _Manifest(
        format_version=format_version,
        status="complete",
        start=start,
        end=end,
        date_source=date_source if trace else None,
        run=_RUN if trace else None,
        runtime=runtime_config,
        instances=[
            _ManifestInstance.model_validate(
                {
                    "instance_id": instance.instance_id,
                    "klass": instance.klass,
                    "provenance": instance.provenance,
                    "decision_timing": instance.decision_timing,
                    "look_ahead_sensitive": instance.decision_timing == "same_close",
                    "files": _files(
                        instance.instance_id,
                        trace,
                        instance.split_trace,
                        instance.spot_tables is not None,
                    ),
                    "decisions_recorded": instance.decisions_recorded if trace else None,
                }
            )
            for instance in instances
        ],
    )
    for index, (instance, registration) in enumerate(zip(instances, manifest.instances), start=1):
        if instance.instance_id != f"strategy-{index}":
            raise ValueError("invalid batch instance ID")
        if instance.spot_tables is not None:
            if (
                not trace
                or instance.split_trace
                or instance.decision_timing != "next_close"
                or set(instance.spot_tables) != set(_SPOT_SCHEMAS)
            ):
                raise ValueError("invalid spot result tables or timing")
            _validate_spot_tables(
                instance.spot_tables,
                start,
                end,
                instance.sessions,
                instance.nav_start,
                instance.nav_sessions,
            )
            ledger = instance.spot_tables["spot_ledger"]
            (path / instance.instance_id).mkdir()
            fills = instance.spot_tables["fills"]
            summary = _Summary(
                terminal_equity=float(ledger[-1]["nav"]),
                total_fees=fsum(row["fee"] for row in fills),
                fill_count=len(fills),
            )
            _write_json(path / registration.files["summary"], summary.model_dump())
            for name, schema in _SPOT_SCHEMAS.items():
                table = pa.Table.from_pylist(instance.spot_tables[name], schema=schema)
                with (path / registration.files[name]).open("xb") as file:
                    pq.write_table(table, file)
            continue
        dates = [day for day, _ in instance.days]
        if not dates or dates != sorted(set(dates)) or dates[0] < start or dates[-1] > end:
            raise ValueError(f"invalid replay days for {instance.instance_id}")
        (path / instance.instance_id).mkdir()
        rows = _instance_rows(instance, trace)
        summary = _Summary(
            terminal_equity=instance.days[-1][1].capital,
            total_fees=fsum(row["fee"] for row in rows["fills"]),
            fill_count=len(rows["fills"]),
        )
        _write_json(path / registration.files["summary"], summary.model_dump())
        schemas = {**_SCHEMAS, **_SPLIT_SCHEMAS} if instance.split_trace else _SCHEMAS
        for name, schema in schemas.items():
            if name == "orders" and instance.split_trace:
                schema = _SPLIT_ORDERS_SCHEMA
            if name not in registration.files:
                continue
            table = pa.Table.from_pylist(rows[name], schema=schema)
            with (path / registration.files[name]).open("xb") as file:
                pq.write_table(table, file)
    if date_source is not None:
        _write_json(
            path / _RUN,
            _run_document(
                start, end, date_source, configuration, instances, base_dir, runtime_config
            ),
        )
    temporary_manifest = path / ".manifest.json.tmp"
    _write_json(temporary_manifest, _manifest_document(manifest))
    (path / _MANIFEST).hardlink_to(temporary_manifest)
    temporary_manifest.unlink()
    reservation.unlink()


def _required_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or invalid batch result file: {path.name}")
    return path


def _receipt_entries(manifest: Mapping[str, Any]) -> Any:
    for instance in manifest.get("instances", []):
        for source in instance.get("provenance", []):
            yield source
            yield from source.get("revisions", [])


def resolve_manifest_receipts(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a manifest, expanding v3 references and omitting its receipts table.

    The format version remains v3; earlier versions are copied unchanged.
    """
    resolved = copy.deepcopy(dict(manifest))
    if resolved.get("format_version") != "v3":
        return resolved
    receipts = resolved.get("receipts")
    if not isinstance(receipts, dict) or not all(
        isinstance(value, dict) for value in receipts.values()
    ):
        raise ValueError("v3 manifest requires receipts table")
    for entry in _receipt_entries(resolved):
        if "receipt_ref" not in entry:
            continue
        ref = entry.pop("receipt_ref")
        if not isinstance(ref, str) or ref not in receipts:
            raise ValueError(f"unresolved receipt reference: {ref!r}")
        if "receipt" in entry and entry["receipt"] != receipts[ref]:
            raise ValueError("conflicting inline receipt and receipt_ref")
        entry["receipt"] = copy.deepcopy(receipts[ref])
    del resolved["receipts"]
    return resolved


def read_results(path: Path) -> PublishedBatch:
    """Load a complete v1, v2 or v3 manifest and all required files."""
    if (path / _INCOMPLETE).exists():
        raise ValueError("manifest.json publication is incomplete")
    manifest = _Manifest.model_validate_json(_required_file(path / _MANIFEST).read_bytes())
    if manifest.start > manifest.end:
        raise ValueError("invalid batch result interval")
    document = manifest.model_dump(
        mode="json", exclude={"receipts"} if manifest.format_version != "v3" else set()
    )
    if manifest.format_version == "v3":
        if manifest.receipts is None:
            raise ValueError("v3 manifest requires receipts table")
        resolve_manifest_receipts(document)
    else:
        if "receipts" in manifest.model_fields_set:
            raise ValueError("receipts table requires format_version v3")
        if any("receipt_ref" in entry for entry in _receipt_entries(document)):
            raise ValueError("receipt_ref requires format_version v3")
    trace = manifest.format_version in ("v2", "v3")
    if trace != (manifest.run == _RUN) or (manifest.date_source is None) != (not trace):
        raise ValueError("inconsistent result format version")
    run = json.loads(_required_file(path / manifest.run).read_bytes()) if manifest.run else None
    instances = {}
    for index, instance in enumerate(manifest.instances, start=1):
        instance_id = f"strategy-{index}"
        split_trace = "logical_orders" in instance.files or "remainders" in instance.files
        spot = "spot_ledger" in instance.files
        if instance.instance_id != instance_id or instance.files != _files(
            instance_id, trace, split_trace, spot
        ):
            raise ValueError("invalid batch instance ID or result paths")
        if (path / instance_id).is_symlink():
            raise ValueError(f"invalid batch instance directory: {instance_id}")
        if spot and (not trace or split_trace or instance.decision_timing != "next_close"):
            raise ValueError(f"invalid spot result timing or format for {instance_id}")
        if instance.look_ahead_sensitive != (instance.decision_timing == "same_close"):
            raise ValueError(f"inconsistent decision timing for {instance_id}")
        if trace != (instance.decisions_recorded is not None):
            raise ValueError(f"inconsistent trace marker for {instance_id}")
        summary_file = _required_file(path / instance.files["summary"])
        summary = _Summary.model_validate_json(summary_file.read_bytes())
        tables = {}
        schemas = (
            _SPOT_SCHEMAS if spot else ({**_SCHEMAS, **_SPLIT_SCHEMAS} if split_trace else _SCHEMAS)
        )
        for name, schema in schemas.items():
            if name == "orders" and split_trace:
                schema = _SPLIT_ORDERS_SCHEMA
            if name not in instance.files:
                continue
            with pq.ParquetFile(_required_file(path / instance.files[name])) as file:
                table = file.read()
            if not table.schema.equals(schema):
                raise ValueError(f"incompatible schema for {instance_id}/{name}.parquet")
            tables[name] = table
        if spot:
            try:
                if run is None:
                    raise ValueError("missing run metadata")
                strategy_run = run["strategies"][index - 1]
                if strategy_run["instance_id"] != instance_id:
                    raise ValueError("inconsistent strategy metadata")
                sessions = [date.fromisoformat(day) for day in strategy_run["sessions"]]
                nav_start = date.fromisoformat(strategy_run["nav_start"])
                nav_sessions = [date.fromisoformat(day) for day in strategy_run["nav_sessions"]]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError("invalid spot session metadata") from exc
            _validate_spot_tables(
                {name: table.to_pylist() for name, table in tables.items()},
                manifest.start,
                manifest.end,
                sessions,
                nav_start,
                nav_sessions,
            )
        instances[instance_id] = PublishedInstance(summary.model_dump(), tables)
    return PublishedBatch(document, instances, run)
