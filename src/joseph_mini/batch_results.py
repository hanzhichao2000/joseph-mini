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
from decimal import Decimal
from importlib.metadata import PackageNotFoundError, version
from math import fsum, isfinite, sqrt
from pathlib import Path
from statistics import stdev
from typing import Any, Literal, TextIO

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from joseph_mini.batch_config import FUTURES_PORTFOLIOS, valid_instance_id
from joseph_mini.oms import LogicalOrderSummary, RemainderRecord
from joseph_mini.result_ownership import (
    ProjectedRows,
    ReplaySource,
    bind_source_tables,
    validate_source_tables,
)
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
    "tick_decisions": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("sequence", pa.int64(), nullable=False),
            pa.field("event_ns", pa.int64(), nullable=False),
            pa.field("received_ns", pa.int64(), nullable=False),
            pa.field("available_ns", pa.int64(), nullable=False),
            pa.field("visible_ns", pa.int64(), nullable=False),
            pa.field("model_identity", pa.string()),
            pa.field("prediction", pa.float64()),
            pa.field("reason", pa.string(), nullable=False),
            pa.field("order_ids", pa.list_(pa.string()), nullable=False),
            pa.field("risk_funds_exact", pa.string(), nullable=False),
            pa.field("margin_max_exact", pa.string(), nullable=False),
            pa.field("risk_level", pa.string()),
        ]
    ),
    "daily": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("equity", pa.float64(), nullable=False),
            pa.field("settlement_pnl", pa.float64(), nullable=False),
            pa.field("account_margin", pa.float64(), nullable=False),
            pa.field("fees", pa.float64(), nullable=False),
            pa.field("fill_count", pa.int64(), nullable=False),
            pa.field("cash", pa.float64()),
            pa.field("receivable", pa.float64()),
            pa.field("positions_value", pa.float64()),
            pa.field("corporate_actions", pa.string()),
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
            pa.field("execution_date", pa.date32()),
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
    "sizing": pa.schema(
        [
            pa.field("trading_date", pa.date32(), nullable=False),
            pa.field("decision_date", pa.date32()),
            pa.field("decision_id", pa.string()),
            pa.field("sizing_index", pa.int64(), nullable=False),
            pa.field("target_index", pa.int64(), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("weight", pa.float64(), nullable=False),
            pa.field("held_quantity", pa.float64(), nullable=False),
            pa.field("budget", pa.float64(), nullable=False),
            pa.field("price", pa.float64()),
            pa.field("lot_size", pa.int64()),
            pa.field("multiplier", pa.float64()),
            pa.field("sized_quantity", pa.float64()),
            pa.field("fee_estimates", pa.string(), nullable=False),
        ]
    ),
}


_AUTO_CHILD = pa.struct(
    [
        pa.field("order_id", pa.string(), nullable=False),
        pa.field("offset", pa.string(), nullable=False),
        pa.field("quantity", pa.int64(), nullable=False),
        pa.field("reason", pa.string()),
    ]
)
_AUTO_ORDER = pa.struct(
    [
        pa.field("parent_order_id", pa.string(), nullable=False),
        pa.field("quantity", pa.int64(), nullable=False),
        pa.field("refused_quantity", pa.int64(), nullable=False),
        pa.field("reason", pa.string()),
        pa.field("children", pa.list_(_AUTO_CHILD), nullable=False),
    ]
)
_AUTO_TICK_SCHEMA = _SCHEMAS["tick_decisions"].append(
    pa.field("auto_orders", pa.list_(_AUTO_ORDER), nullable=False)
)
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

_CLOCK_COLUMNS = frozenset({"timestamp", "submitted_at", "placed_at", "filled_at"})


def _nanosecond_schema(schema: pa.Schema) -> pa.Schema:
    return pa.schema(
        [
            pa.field(field.name, pa.int64(), nullable=field.nullable, metadata=field.metadata)
            if field.name in _CLOCK_COLUMNS
            else field
            for field in schema
        ],
        metadata=schema.metadata,
    )


def _nanosecond_rows(rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    from importlib import import_module

    exact = None
    for row in rows:
        for column in schema:
            if column.name in _CLOCK_COLUMNS and row[column.name] is not None:
                value = row[column.name]
                if (
                    not isinstance(value, str)
                    or re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}\+00:00", value) is None
                ):
                    raise ValueError("nanosecond result is missing exact clock precision")
                if exact is None:
                    try:
                        exact = import_module("joseph_api.clock").EpochNanosecond
                    except ImportError:
                        raise ValueError("nanosecond API clock support is unavailable") from None
                row[column.name] = exact.parse(value).epoch_ns


@dataclass(frozen=True)
class BatchInstanceResult:
    instance_id: str
    klass: str
    days: tuple[tuple[date, DayResult], ...]
    provenance: list[dict[str, Any]]
    decision_timing: str | None
    look_ahead_sensitive: bool | None
    planning: list[dict[str, Any]] = field(default_factory=list)
    sessions: tuple[date, ...] = ()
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
    initial_days: tuple[tuple[date, DayResult], ...] = ()
    warnings: list[dict[str, Any]] = field(default_factory=list)
    timers: list[dict[str, Any]] = field(default_factory=list)
    source: ReplaySource | None = field(default=None, repr=False, compare=False)
    tick_decisions: list[dict[str, Any]] | None = field(default=None, repr=False)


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
    warnings: list[dict[str, Any]] = Field(default_factory=list)


class _TickAutoTrace:
    """Join staged parent IDs to dispatch results after all same-clock decisions."""

    def __init__(self) -> None:
        self.pending: dict[str, dict[str, Any]] = {}

    def stage(self, row: dict[str, Any], intents: tuple[Any, ...]) -> None:
        row["auto_orders"] = []
        for intent in intents:
            if getattr(intent, "offset", None) == "AUTO":
                self.pending[intent.order_id] = row

    def record(self, outcome: dict[str, Any]) -> None:
        parent = outcome["parent_order_id"]
        row = self.pending.pop(parent)
        ids = row["order_ids"]
        index = ids.index(parent)
        ids[index : index + 1] = [item["order_id"] for item in outcome["children"]]
        row["auto_orders"].append(outcome)


class _ManifestInstance(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    instance_id: str
    klass: str = Field(min_length=1)
    provenance: list[dict[str, Any]]
    decision_timing: Literal["next_open", "same_close", "next_close"] | None
    look_ahead_sensitive: bool | None
    files: dict[str, str]
    decisions_recorded: bool | None = None
    tick_auto_format: Literal["auto_orders_v1"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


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
    clock_admission: Literal["verified", "skipped"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    clock_format: Literal["epoch_ns_v1"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )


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


def _order_decision_id(
    order_id: str, instance: BatchInstanceResult, logical_decisions: Mapping[str, str]
) -> str | None:
    """The decision an order belongs to: its logical order, its linked context or its ID."""
    logical_id = instance.physical_logical_ids.get(order_id) if instance.split_trace else None
    if logical_id is not None:
        return logical_decisions.get(logical_id)
    submission = _submission(order_id)
    linked = instance.allocation_context.get(submission, {}) if submission is not None else {}
    return linked.get("decision_id") or _decision_id(order_id)


def _decision_records(
    decisions: Sequence[Mapping[str, Any]],
) -> dict[str, list[tuple[Any, Any]]]:
    """The (symbol, decision day) a recorded decision carries, by decision ID."""
    index: dict[str, list[tuple[Any, Any]]] = {}
    for record in decisions:
        decision_id = record.get("decision_id")
        if decision_id is not None:
            index.setdefault(decision_id, []).append(
                (record.get("symbol"), record.get("trading_date"))
            )
    return index


def _sizing_decision(
    index: Mapping[str, Sequence[tuple[Any, Any]]], day: date, target: int, symbol: str
) -> tuple[str, date | None]:
    """Link one sized request to its record by execution day, request index and symbol.

    The ID keeps the execution day and the request index. The decision day itself
    is read from the record and never inferred from that ID.
    """
    decision_id = f"{day.isoformat()}#{target}"
    records = index.get(decision_id, ())
    days = {recorded_day for recorded_symbol, recorded_day in records if recorded_symbol == symbol}
    if records and not days:
        raise ValueError(
            f"sizing request {target} on {day} is {symbol}, but decision {decision_id} "
            f"records {sorted(str(recorded) for recorded, _ in records)}"
        )
    return decision_id, days.pop() if len(days) == 1 else None


def _json_default(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return str(value)


_CORPORATE_ACTION_FIELDS = {
    "dividend_accrued": ("units", "cash_per_unit", "amount", "payment_date"),
    "dividend_paid": ("amount", "payment_date"),
    "conversion": ("units", "ratio", "new_units"),
}
_ACTION_AMOUNTS = frozenset({"units", "cash_per_unit", "amount", "ratio", "new_units"})


def _action_amount(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{where} must be a number, not {type(value).__name__}")
    if not isfinite(float(value)):
        raise ValueError(f"{where} must be finite, not {value!r}")
    return float(value)


def _action_date(value: Any, where: str) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, str):
        try:
            date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{where} must be an ISO date, not {value!r}") from exc
        return value
    raise TypeError(f"{where} must be an ISO date, not {type(value).__name__}")


def _corporate_actions_json(day: date, actions: Any) -> str | None:
    """One JSON array per session; None means the account recorded no corporate actions."""
    if actions is None:
        return None
    if isinstance(actions, (str, bytes, Mapping)) or not isinstance(actions, Sequence):
        raise TypeError(f"corporate actions on {day} must be a sequence of records")
    records = []
    for index, action in enumerate(actions):
        where = f"corporate action {index} on {day}"
        if not isinstance(action, Mapping):
            raise TypeError(f"{where} must be a mapping, not {type(action).__name__}")
        kind = action.get("action")
        if kind not in _CORPORATE_ACTION_FIELDS:
            raise ValueError(f"{where} has unknown action {kind!r}")
        if not isinstance(action.get("symbol"), str) or not action["symbol"]:
            raise ValueError(f"{where} has no symbol")
        missing = [name for name in _CORPORATE_ACTION_FIELDS[kind] if name not in action]
        if missing:
            raise ValueError(f"{where} lacks {', '.join(missing)}")
        records.append(
            {
                name: (
                    _action_date(value, f"{where} {name}")
                    if name == "payment_date"
                    else _action_amount(value, f"{where} {name}")
                    if name in _ACTION_AMOUNTS
                    else _json_default(value)
                )
                for name, value in action.items()
            }
        )
    return json.dumps(records, sort_keys=True, allow_nan=False)


def _files(
    instance_id: str,
    trace: bool,
    split_trace: bool = False,
    sizing: bool = False,
    tick_decisions: bool = False,
) -> dict[str, str]:
    return {
        "summary": f"{instance_id}/summary.json",
        **{
            name: f"{instance_id}/{name}.parquet"
            for name in _TABLES
            + (_TRACE_TABLES if trace else ())
            + (tuple(_SPLIT_SCHEMAS) if split_trace else ())
            + (("sizing",) if sizing else ())
            + (("tick_decisions",) if tick_decisions else ())
        },
    }


def _has_sizing(instance: BatchInstanceResult) -> bool:
    return any(result.sizing for _, result in (*instance.initial_days, *instance.days))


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
    if trace:
        rows["sizing"] = []
    if trace and instance.tick_decisions is not None:
        rows["tick_decisions"] = instance.tick_decisions
    if instance.split_trace:
        rows["logical_orders"] = [asdict(item) for item in instance.logical_orders]
        rows["remainders"] = [asdict(item) for item in instance.remainders]
    logical_decisions = {
        item.logical_order_id: item.decision_id for item in instance.logical_orders
    }
    decision_records = _decision_records(instance.decisions) if trace else {}
    seen_entries: set[str] = set()
    for day, result, within_window in (
        *((day, result, False) for day, result in instance.initial_days),
        *((day, result, True) for day, result in instance.days),
    ):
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
        if within_window:
            rows["daily"].append(
                {
                    "trading_date": day,
                    "equity": result.capital,
                    "settlement_pnl": result.settlement_pnl,
                    "account_margin": result.account_margin,
                    "fees": fsum(fees.values()),
                    "fill_count": len(result.fills),
                    "cash": result.cash,
                    "receivable": result.receivables,
                    "positions_value": result.market_value,
                    "corporate_actions": _corporate_actions_json(
                        day, getattr(result, "corporate_actions", None)
                    ),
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
        if within_window:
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
            for sizing_index, sizing in enumerate(result.sizing):
                for target_index, (symbol, weight, held) in enumerate(sizing.targets):
                    sized_decision, decision_date = _sizing_decision(
                        decision_records, day, target_index, symbol
                    )
                    rows["sizing"].append(
                        {
                            "trading_date": day,
                            "decision_date": decision_date,
                            "decision_id": sized_decision,
                            "sizing_index": sizing_index,
                            "target_index": target_index,
                            "symbol": symbol,
                            "weight": weight,
                            "held_quantity": held,
                            "budget": sizing.budget,
                            "price": sizing.prices.get(symbol),
                            "lot_size": sizing.lot_sizes.get(symbol),
                            "multiplier": sizing.multipliers.get(symbol),
                            "sized_quantity": (
                                sizing.sized[target_index]
                                if target_index < len(sizing.sized)
                                else None
                            ),
                            "fee_estimates": json.dumps(
                                [
                                    {"symbol": name, "signed_quantity": quantity, "fee": fee}
                                    for name, quantity, fee in sizing.fees
                                ],
                                allow_nan=False,
                            ),
                        }
                    )
            for snapshot in result.orders:
                logical_id = (
                    instance.physical_logical_ids.get(snapshot.order_id)
                    if instance.split_trace
                    else None
                )
                decision_id = _order_decision_id(snapshot.order_id, instance, logical_decisions)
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
                    "execution_date": record.get("execution_date"),
                    "decision_id": record["decision_id"],
                    "timestamp": stamp.isoformat() if hasattr(stamp, "isoformat") else str(stamp),
                    "symbol": record["symbol"],
                    "target_quantity": record.get("target_quantity"),
                    "weight": record.get("weight"),
                    "payload": json.dumps(
                        record.get("inputs"), sort_keys=True, default=_json_default
                    ),
                }
            )
    return ProjectedRows(instance.source, rows) if instance.source is not None else rows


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


def _account_results(config: Any, daily: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Include idle capital once. Only aggregate simultaneous end-of-session marks."""

    by_account: dict[str, list[str]] = {a.id: [] for a in config.accounts}
    for strategy in config.strategies:
        by_account[strategy.account].append(strategy.id)
    dates = sorted({row["trading_date"] for rows in daily.values() for row in rows})
    by_day = {
        instance: {item["trading_date"]: item for item in rows} for instance, rows in daily.items()
    }
    rows = []
    total = []
    for day in dates:
        account_equity = []
        timestamps = set()
        for account in config.accounts:
            ids = by_account[account.id]
            if not all(day in by_day[i] for i in ids):
                continue
            entries = [by_day[i][day] for i in ids]
            marks = {r["settlement_timestamp"] for r in entries}
            if len(marks) > 1 or None in marks:
                continue
            timestamps.update(marks)
            idle = account.initial_capital - fsum(r["funded"] for r in entries)
            equity = idle + fsum(r["equity"] for r in entries)
            margin = fsum(r["account_margin"] for r in entries)
            account_equity.append(equity)
            rows.append(
                {
                    "account": account.id,
                    "settlement_timestamp": next(iter(marks)).isoformat() if marks else None,
                    "idle_capital": idle,
                    "trading_date": day.isoformat(),
                    "equity": equity,
                    "margin": margin,
                    "available": (
                        idle + fsum(r["available_cash"] for r in entries)
                        if all(r.get("available_cash") is not None for r in entries)
                        else equity - margin
                    ),
                    "fees": fsum(r["fees"] for r in entries),
                    "fill_count": sum(r["fill_count"] for r in entries),
                    "margin_basis": sorted({r["margin_basis"] for r in entries}),
                }
            )
        if len(account_equity) == len(config.accounts) and len(timestamps) == 1:
            total.append({"trading_date": day.isoformat(), "equity": fsum(account_equity)})
    initial = fsum(a.initial_capital for a in config.accounts)
    metrics = None
    if initial > 0 and len(total) == len(dates) and total and all(r["equity"] > 0 for r in total):
        previous = peak = initial
        returns = []
        drawdown = 0.0
        for item in total:
            equity = item["equity"]
            returns.append(equity / previous - 1.0)
            previous = equity
            peak = max(peak, equity)
            drawdown = min(drawdown, equity / peak - 1.0)
        volatility = stdev(returns) if len(returns) > 1 else 0
        metrics = {
            "total_return": previous / initial - 1.0,
            "max_drawdown": drawdown,
            "sharpe": fsum(returns) * sqrt(252) / len(returns) / volatility if volatility else None,
        }
    return {"account_daily": rows, "total_daily": total, "total_metrics": metrics}


def _run_document(
    start: date,
    end: date,
    date_source: str,
    configuration: Any,
    instances: Sequence[BatchInstanceResult],
    base_dir: Path | None,
    runtime_config: dict[str, str] | None = None,
    contract_authority: dict[str, Any] | None = None,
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
    if (
        isinstance(dumped, dict)
        and isinstance(dumped.get("dal"), dict)
        and dumped["dal"].get("expected_records") == {}
    ):
        dumped = {**dumped, "dal": {**dumped["dal"]}}
        dumped["dal"].pop("expected_records")
    if isinstance(dumped, dict) and dumped.get("execution_params") == {}:
        dumped = {key: value for key, value in dumped.items() if key != "execution_params"}
    elif isinstance(dumped, dict) and "execution_params" in dumped:
        dumped["execution_params"] = _project_execution_params(dumped["execution_params"])
    strategy_record: dict[str, dict[str, Any]] = {}
    if hasattr(configuration, "accounts"):
        accounts = {a.id: a for a in configuration.accounts}
        shared = (
            bool(configuration.strategies)
            and configuration.strategies[0].klass == "joseph_mini.futures_host.FuturesHost"
        )
        if shared:
            # Keep the original strategy declarations in the published configuration.
            dumped["strategies"] = [
                source for st in configuration.strategies for source in st.params["sources"]
            ]
        for entry in configuration.strategies:
            n = sum(st.account == entry.account for st in configuration.strategies)
            strategy_record[entry.id] = {
                "account": entry.account,
                "portfolio": entry.portfolio,
                "budget": accounts[entry.account].initial_capital / n,
                "integer_lots": not accounts[entry.account].fractional_diagnostic,
                "leverage_limit": accounts[entry.account].leverage_limit,
                "execution_scope": "shared_portfolio" if shared else "independent_subledger",
            }
    return {
        "format_version": 1,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "date_source": date_source,
        "configuration": _project(dumped, base_dir),
        "runtime": runtime_config,
        **(
            {
                "effective_gateway_params": _project(
                    configuration.trading_gateway.effective, base_dir
                )
            }
            if hasattr(configuration, "trading_gateway")
            else {}
        ),
        **({"contract_authority": contract_authority} if contract_authority else {}),
        "strategies": [
            {
                "instance_id": instance.instance_id,
                "klass": instance.klass,
                "identity": instance.identity,
                **strategy_record.get(instance.instance_id, {}),
                "sessions": [day.isoformat() for day in instance.sessions],
                "warmup_dates": [day.isoformat() for day in instance.warmup_dates],
                "planning": instance.planning,
                "universe": instance.universe,
                "input_bounds": instance.input_bounds,
                **({"timers": instance.timers} if instance.timers else {}),
            }
            for instance in instances
        ],
        "versions": {"python": platform.python_version(), **{p: _version(p) for p in _PACKAGES}},
    }


def _ledger_owners(
    config: Mapping[str, Any], owners: dict[str, str], records: list[Any]
) -> dict[str, str]:
    """Check that each shared ledger includes every declared strategy exactly once."""
    portfolios = config.get("portfolios") or []
    if config.get("decision_path") or not any(
        isinstance(p, dict) and p.get("klass") in FUTURES_PORTFOLIOS for p in portfolios
    ):
        return owners
    grouped: dict[str, set[str]] = {p["id"]: set() for p in portfolios}
    for source in config["strategies"]:
        if source.get("portfolio") not in grouped:
            raise ValueError("undeclared portfolio")
        grouped[source["portfolio"]].add(source["id"])
    ledgers = {}
    for record in records:
        portfolio = record["instance_id"]
        ids = grouped.get(portfolio)
        if (
            not ids
            or record.get("portfolio") != portfolio
            or record.get("execution_scope") != "shared_portfolio"
            or set(record.get("identity", {}).get("parameters", {})) != ids
            or {owners[key] for key in ids} != {record["account"]}
        ):
            raise ValueError("shared portfolio sources do not match declared ownership")
        ledgers[portfolio] = record["account"]
    if ledgers.keys() != grouped.keys() or len(set(ledgers.values())) != len(ledgers):
        raise ValueError("expected one shared portfolio per account")
    return ledgers


def _validate_account_details(run: Any, daily: Mapping[str, Sequence[str]]) -> None:
    """Check complete account rows only where the result declares account ownership."""
    if not isinstance(run, dict):
        return
    config = run.get("configuration")
    strategies = run.get("strategies")
    if not isinstance(config, dict) or not isinstance(strategies, list):
        return
    declared = config.get("accounts")
    has_owners = any(isinstance(item, dict) and "account" in item for item in strategies)
    if not has_owners and "account_daily" not in run:
        return  # Older or unconfigured results do not declare an account-detail contract.
    if not isinstance(declared, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]
        for item in declared
    ):
        raise ValueError("account detail requires declared accounts")
    accounts = [item["id"] for item in declared]
    if not accounts or len(accounts) != len(set(accounts)):
        raise ValueError("account detail requires unique declared accounts")
    config_strategies = config.get("strategies")
    if not isinstance(config_strategies, list):
        raise ValueError("account detail requires strategy ownership")  # noqa: TRY004
    owners: dict[str, str] = {}
    for entry in config_strategies:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise ValueError("account detail requires strategy ownership")  # noqa: TRY004
        refs = entry.get("accounts")
        if not isinstance(refs, list) or len(refs) != 1 or refs[0] not in accounts:
            raise ValueError("account detail requires a declared strategy account")
        if entry["id"] in owners:
            raise ValueError("duplicate strategy ownership")
        owners[entry["id"]] = refs[0]
    owners = _ledger_owners(config, owners, strategies)
    if set(owners) != set(daily):
        raise ValueError("account detail cannot associate declared strategies with instances")
    if any(not days or len(days) != len(set(days)) for days in daily.values()):
        raise ValueError("account detail requires unique nonempty instance dates")
    identities = [
        item.get("instance_id") if isinstance(item, dict) else None for item in strategies
    ]
    if len(identities) != len(set(identities)) or set(identities) != set(owners):
        raise ValueError("account detail cannot associate strategy ownership")
    for item in strategies:
        if not isinstance(item, dict) or item.get("instance_id") not in owners:
            raise ValueError("account detail cannot associate strategy ownership")
        if "account" in item and item["account"] != owners[item["instance_id"]]:
            raise ValueError("account detail owner conflicts with configuration")
    rows = run.get("account_daily")
    if not isinstance(rows, list):
        raise ValueError("account_daily must contain the declared account days")  # noqa: TRY004
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("account") not in accounts:
            raise ValueError("account_daily has an undeclared account")
        day = row.get("trading_date")
        if not isinstance(day, str):
            raise ValueError("account_daily has an invalid trading date")  # noqa: TRY004
        try:
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError
        except ValueError:
            raise ValueError("account_daily has an invalid trading date") from None
        key = (row["account"], day)
        if key in seen:
            raise ValueError("account_daily has duplicate account dates")
        seen.add(key)
    all_days = {day for days in daily.values() for day in days}
    allowed: set[tuple[str, str]] = set()
    required: set[tuple[str, str]] = set()
    for account in accounts:
        members = [instance for instance, owner in owners.items() if owner == account]
        # The writer can aggregate only when every subledger has that date.
        days = (
            set.intersection(*(set(daily[instance]) for instance in members))
            if members
            else all_days
        )
        allowed.update((account, day) for day in days)
        # A synchronous portfolio or single daily-security ledger settles once.
        if len(members) == 1 and (
            isinstance(config.get("universe"), list)
            or any(s.get("execution_scope") == "shared_portfolio" for s in strategies)
        ):
            required.update((account, day) for day in days)
    totals = run.get("total_daily", [])
    if not isinstance(totals, list):
        raise ValueError("total_daily must be a list")  # noqa: TRY004
    total_days = []
    for row in totals:
        if not isinstance(row, dict) or row.get("trading_date") not in all_days:
            raise ValueError("total_daily has an invalid trading date")
        total_days.append(row["trading_date"])
    if len(total_days) != len(set(total_days)):
        raise ValueError("total_daily has duplicate dates")
    required.update((account, day) for day in total_days for account in accounts)
    if not seen <= allowed or not required <= seen:
        raise ValueError("account_daily does not match declared account dates")


def _compose_results(
    start: date,
    end: date,
    instances: Sequence[BatchInstanceResult],
    *,
    date_source: str | None,
    configuration: Any,
    base_dir: Path | None,
    runtime_config: dict[str, str] | None,
    contract_authority: dict[str, Any] | None,
    require_source: bool,
) -> tuple[_Manifest, dict[str, PublishedInstance], dict[str, Any] | None]:
    """Validate and build one complete batch: its manifest, instance tables and run document."""
    if start > end:
        raise ValueError("invalid batch result interval")
    trace = date_source is not None
    format_version: Literal["v1", "v3"] = "v3" if trace else "v1"
    profile = (
        configuration.get("tick_replay")
        if isinstance(configuration, Mapping)
        else getattr(configuration, "tick_replay", None)
    )
    resolution = (
        profile.get("resolution")
        if isinstance(profile, Mapping)
        else getattr(profile, "resolution", None)
    )
    manifest = _Manifest(
        format_version=format_version,
        status="complete",
        start=start,
        end=end,
        date_source=date_source if trace else None,
        run=_RUN if trace else None,
        runtime=runtime_config,
        clock_format="epoch_ns_v1" if resolution == "nanosecond" else None,
        clock_admission=(
            None
            if (
                configuration.get("verify_clock_grid", True)
                if isinstance(configuration, Mapping)
                else getattr(configuration, "verify_clock_grid", True)
            )
            else "skipped"
        ),
        instances=[
            _ManifestInstance.model_validate(
                {
                    "instance_id": instance.instance_id,
                    "klass": instance.klass,
                    "provenance": instance.provenance,
                    "decision_timing": instance.decision_timing,
                    "look_ahead_sensitive": instance.look_ahead_sensitive,
                    "files": _files(
                        instance.instance_id,
                        trace,
                        instance.split_trace,
                        trace and _has_sizing(instance),
                        trace and instance.tick_decisions is not None,
                    ),
                    "decisions_recorded": instance.decisions_recorded if trace else None,
                    "tick_auto_format": (
                        "auto_orders_v1"
                        if trace
                        and instance.tick_decisions
                        and "auto_orders" in instance.tick_decisions[0]
                        else None
                    ),
                }
            )
            for instance in instances
        ],
    )
    sources = [instance.source for instance in instances]
    if require_source and (not sources or any(source is None for source in sources)):
        raise ValueError("replay source evidence required")
    if any(source is not None for source in sources) and any(source is None for source in sources):
        raise ValueError("incomplete replay source evidence")
    source_run = sources[0].run_id if sources and sources[0] is not None else None
    if source_run is not None:
        if not hasattr(configuration, "strategies"):
            raise ValueError("replay source requires configured ownership")
        declared = {entry.id: entry.account for entry in configuration.strategies}
        if len(declared) != len(instances) or set(declared) != {
            item.instance_id for item in instances
        }:
            raise ValueError("replay source does not match configured instances")
        for instance in instances:
            assert instance.source is not None
            instance.source.check(
                run_id=source_run,
                account=declared[instance.instance_id],
                instance_id=instance.instance_id,
                days=instance.days,
                initial_days=instance.initial_days,
            )
    daily: dict[str, list[dict[str, Any]]] = {}
    published: dict[str, PublishedInstance] = {}
    for instance, registration in zip(instances, manifest.instances, strict=True):
        if not trace and instance.instance_id != f"strategy-{len(daily) + 1}":
            raise ValueError("invalid legacy batch instance ID")
        if not valid_instance_id(instance.instance_id) or instance.instance_id in daily:
            raise ValueError("invalid batch instance ID")
        dates = [day for day, _ in instance.days]
        if not dates or dates != sorted(set(dates)) or dates[0] < start or dates[-1] > end:
            raise ValueError(f"invalid replay days for {instance.instance_id}")
        rows = _instance_rows(instance, trace)
        if instance.source is not None:
            if type(rows) is not ProjectedRows:
                raise ValueError("missing replay source projection")
            rows.verify(instance.source)
        ledger = rows["ledger"]
        if (
            not ledger
            or ledger[0]["entry_type"] != EntryType.INIT
            or any(entry["entry_type"] == EntryType.INIT for entry in ledger[1:])
            or ledger[0]["trading_date"] > dates[0]
        ):
            raise ValueError("invalid opening ledger date or sequence")
        if ledger and (
            not isfinite(ledger[0]["amount"])
            or ledger[0]["amount"] < 0
            or not isfinite(ledger[0]["balance_after"])
            or ledger[0]["balance_after"] < 0
            or abs(ledger[0]["amount"] - ledger[0]["balance_after"]) > 1e-6
        ):
            raise ValueError("invalid opening ledger amount or balance")
        transfers: dict[date, float] = {}
        for entry in rows["ledger"]:
            if entry["entry_type"] in (EntryType.INIT, EntryType.PORTFOLIO_TRANSFER):
                day = entry["trading_date"]
                transfers[day] = transfers.get(day, 0.0) + entry["amount"]
        funded = fsum(amount for day, amount in transfers.items() if day < instance.days[0][0])
        daily[instance.instance_id] = []
        for row, (day, result) in zip(rows["daily"], instance.days, strict=True):
            funded += transfers.get(day, 0.0)
            daily[instance.instance_id].append(
                dict(
                    row,
                    funded=funded,
                    settlement_timestamp=result.settlement_timestamp,
                    margin_basis=result.margin_basis,
                    available_cash=result.available_cash,
                )
            )
        retained_positions = sorted(
            instance.days[-1][1].positions,
            key=lambda position: (position.symbol, position.direction),
        )
        warnings = (
            [
                {
                    "code": "window_end_open_positions",
                    "positions": [
                        {
                            "symbol": position.symbol,
                            "direction": position.direction,
                            "quantity": float(position.quantity),
                        }
                        for position in retained_positions
                    ],
                }
            ]
            if retained_positions
            else []
        ) + list(instance.warnings)
        summary = _Summary(
            terminal_equity=instance.days[-1][1].capital,
            total_fees=fsum(row["fee"] for row in rows["fills"]),
            fill_count=len(rows["fills"]),
            warnings=warnings,
        )
        schemas = {**_SCHEMAS, **_SPLIT_SCHEMAS} if instance.split_trace else _SCHEMAS
        tables: dict[str, pa.Table] = {}
        for name, schema in schemas.items():
            if name == "orders" and instance.split_trace:
                schema = _SPLIT_ORDERS_SCHEMA
            if name == "tick_decisions" and registration.tick_auto_format is not None:
                schema = _AUTO_TICK_SCHEMA
            if name not in registration.files:
                continue
            if name == "tick_decisions" and any(
                ("auto_orders" in row) != (registration.tick_auto_format is not None)
                for row in rows[name]
            ):
                raise ValueError("inconsistent automatic tick order trace")
            if manifest.clock_format == "epoch_ns_v1":
                _nanosecond_rows(rows[name], schema)
                schema = _nanosecond_schema(schema)
            tables[name] = pa.Table.from_pylist(rows[name], schema=schema)
        if instance.source is not None:
            expected_tables = tables.copy()
            tables = bind_source_tables(
                tables,
                run_id=instance.source.run_id,
                account=instance.source.account,
                instance_id=instance.instance_id,
            )
            if tables.keys() != expected_tables.keys() or any(
                not tables[name].equals(expected, check_metadata=False)
                for name, expected in expected_tables.items()
            ):
                raise ValueError("replay source Arrow projection mismatch")
            validate_source_tables(
                tables,
                run_id=instance.source.run_id,
                account=instance.source.account,
                instance_id=instance.instance_id,
            )
        published[instance.instance_id] = PublishedInstance(summary.model_dump(), tables)
    run_document: dict[str, Any] | None = None
    if date_source is not None:
        run_document = {
            **_run_document(
                start,
                end,
                date_source,
                configuration,
                instances,
                base_dir,
                runtime_config,
                contract_authority,
            ),
            **(
                _account_results(configuration, daily) if hasattr(configuration, "accounts") else {}
            ),
        }
        if source_run is not None:
            run_document["result_ownership"] = {"version": 1, "run_id": source_run}
        _validate_account_details(
            run_document,
            {
                instance: [row["trading_date"].isoformat() for row in rows]
                for instance, rows in daily.items()
            },
        )
    return manifest, published, run_document


def build_results(
    start: date,
    end: date,
    instances: Sequence[BatchInstanceResult],
    *,
    date_source: str | None = None,
    configuration: Any = None,
    base_dir: Path | None = None,
    runtime_config: dict[str, str] | None = None,
    contract_authority: dict[str, Any] | None = None,
    require_source: bool = False,
) -> PublishedBatch:
    """Build the complete result of one batch in memory through the publication contract.

    The instance tables and run document are the ones ``write_results`` would publish, and
    the manifest is the reader's validated view of the document it would write; nothing is
    written or read.
    """
    manifest, published, run_document = _compose_results(
        start,
        end,
        instances,
        date_source=date_source,
        configuration=configuration,
        base_dir=base_dir,
        runtime_config=runtime_config,
        contract_authority=contract_authority,
        require_source=require_source,
    )
    document = _Manifest.model_validate_json(
        json.dumps(_manifest_document(manifest), allow_nan=False)
    )
    return PublishedBatch(_manifest_view(document), published, run_document)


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
    contract_authority: dict[str, Any] | None = None,
    require_source: bool = False,
) -> None:
    """Write instance files and traced run metadata, then atomically publish the manifest."""
    reservation = path / _INCOMPLETE
    if set(path.iterdir()) != {reservation}:
        raise ValueError("batch output requires a fresh reservation")
    manifest, published, run_document = _compose_results(
        start,
        end,
        instances,
        date_source=date_source,
        configuration=configuration,
        base_dir=base_dir,
        runtime_config=runtime_config,
        contract_authority=contract_authority,
        require_source=require_source,
    )
    for instance, registration in zip(instances, manifest.instances, strict=True):
        composed = published[instance.instance_id]
        (path / instance.instance_id).mkdir()
        _write_json(path / registration.files["summary"], composed.summary)
        for name, table in composed.tables.items():
            with (path / registration.files[name]).open("xb") as file:
                pq.write_table(table, file)
    if run_document is not None:
        _write_json(path / _RUN, run_document)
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


def _manifest_view(manifest: _Manifest) -> dict[str, Any]:
    """The manifest as results expose it: only v3 keeps its receipts table."""
    return manifest.model_dump(
        mode="json", exclude={"receipts"} if manifest.format_version != "v3" else set()
    )


def read_results(path: Path) -> PublishedBatch:
    """Load a complete v1, v2 or v3 manifest and all required files."""
    manifest = _Manifest.model_validate_json(_required_file(path / _MANIFEST).read_bytes())
    if manifest.start > manifest.end:
        raise ValueError("invalid batch result interval")
    document = _manifest_view(manifest)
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
    if manifest.format_version == "v3" and isinstance(run, dict) and "strategies" in run:
        identities = run["strategies"]
        if (
            not isinstance(identities, list)
            or any(not isinstance(item, dict) for item in identities)
            or [item.get("instance_id") for item in identities]
            != [inst.instance_id for inst in manifest.instances]
        ):
            raise ValueError("inconsistent batch instance IDs")
    instances = {}
    for index, instance in enumerate(manifest.instances, start=1):
        instance_id = instance.instance_id
        if not valid_instance_id(instance_id) or instance_id in instances:
            raise ValueError("invalid batch instance ID or result paths")
        if manifest.format_version != "v3" and instance_id != f"strategy-{index}":
            raise ValueError("invalid legacy batch instance ID")
        split_trace = "logical_orders" in instance.files or "remainders" in instance.files
        sizing = "sizing" in instance.files
        tick_decisions = "tick_decisions" in instance.files
        if instance.tick_auto_format is not None and not tick_decisions:
            raise ValueError("automatic order trace requires tick decisions")
        if sizing and not trace:
            raise ValueError("sizing trace requires format_version v2 or v3")
        if tick_decisions and (
            manifest.format_version != "v3" or manifest.clock_format != "epoch_ns_v1"
        ):
            raise ValueError("tick decisions require the nanosecond result format")
        if instance.files != _files(instance_id, trace, split_trace, sizing, tick_decisions):
            raise ValueError("invalid batch instance ID or result paths")
        if (path / instance_id).is_symlink():
            raise ValueError(f"invalid batch instance directory: {instance_id}")
        if instance.decision_timing is None and (
            manifest.format_version != "v3"
            or not isinstance(run, dict)
            or not isinstance(run.get("configuration"), dict)
            or (
                run["configuration"].get("decision_path") != "composed"
                and not (
                    isinstance(run["configuration"].get("tick_replay"), dict)
                    and run["configuration"]["tick_replay"].get("mode") == "tick"
                )
            )
        ):
            raise ValueError(f"missing decision timing for {instance_id}")
        if instance.look_ahead_sensitive != (
            None if instance.decision_timing is None else instance.decision_timing == "same_close"
        ):
            raise ValueError(f"inconsistent decision timing for {instance_id}")
        if trace != (instance.decisions_recorded is not None):
            raise ValueError(f"inconsistent trace marker for {instance_id}")
        summary_file = _required_file(path / instance.files["summary"])
        summary = _Summary.model_validate_json(summary_file.read_bytes())
        tables = {}
        schemas = {**_SCHEMAS, **_SPLIT_SCHEMAS} if split_trace else _SCHEMAS
        for name, schema in schemas.items():
            if name == "orders" and split_trace:
                schema = _SPLIT_ORDERS_SCHEMA
            if name == "tick_decisions" and instance.tick_auto_format is not None:
                schema = _AUTO_TICK_SCHEMA
            if name not in instance.files:
                continue
            if manifest.clock_format == "epoch_ns_v1":
                schema = _nanosecond_schema(schema)
            with pq.ParquetFile(_required_file(path / instance.files[name])) as file:
                table = file.read()
            if not table.schema.equals(schema):
                raise ValueError(f"incompatible schema for {instance_id}/{name}.parquet")
            tables[name] = table
        instances[instance_id] = PublishedInstance(summary.model_dump(), tables)
    _validate_account_details(
        run,
        {
            instance: [day.isoformat() for day in data.tables["daily"]["trading_date"].to_pylist()]
            for instance, data in instances.items()
        },
    )
    if isinstance(run, dict) and "result_ownership" in run:
        _validate_result_ownership(run, instances)
    return PublishedBatch(document, instances, run)


def _validate_result_ownership(
    run: dict[str, Any], instances: Mapping[str, PublishedInstance]
) -> None:
    evidence = run.get("result_ownership")
    if (
        not isinstance(evidence, dict)
        or set(evidence) != {"version", "run_id"}
        or evidence["version"] != 1
        or not isinstance(evidence["run_id"], str)
        or not evidence["run_id"]
    ):
        raise ValueError("invalid result ownership evidence")
    strategies = run.get("strategies")
    if not isinstance(strategies, list) or len(strategies) != len(instances):
        raise ValueError("missing source ownership")
    owners = {}
    for item in strategies:
        if (
            not isinstance(item, dict)
            or item.get("instance_id") in owners
            or not isinstance(item.get("account"), str)
        ):
            raise ValueError("invalid source ownership")
        owners[item.get("instance_id")] = item["account"]
    if set(owners) != set(instances):
        raise ValueError("invalid source ownership")
    for instance_id, data in instances.items():
        validate_source_tables(
            data.tables,
            run_id=evidence["run_id"],
            account=owners[instance_id],
            instance_id=instance_id,
        )


def audit_results(path: Path, *, run_id: str, owners: Mapping[str, str]) -> PublishedBatch:
    """Read formal audit evidence against an independently supplied run and owner map.

    Historical results remain readable with read_results but cannot pass this audit.
    The evidence detects accidental substitutions; it is not a signature.
    """
    batch = read_results(path)
    if not isinstance(batch.run, dict) or "result_ownership" not in batch.run:
        raise ValueError("formal audit requires replay source evidence")
    _validate_result_ownership(batch.run, batch.instances)
    if batch.run["result_ownership"]["run_id"] != run_id or set(owners) != set(batch.instances):
        raise ValueError("audit run or instance ownership mismatch")
    for instance_id, data in batch.instances.items():
        validate_source_tables(
            data.tables, run_id=run_id, account=owners[instance_id], instance_id=instance_id
        )
    return batch
