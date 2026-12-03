"""Publish and read complete Mini batch results."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from math import fsum
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from joseph_mini.trading.day_engine import DayResult
from joseph_mini.trading.ledger import EntryType

_INCOMPLETE = ".batch-incomplete"
_MANIFEST = "manifest.json"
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
}


@dataclass(frozen=True)
class BatchInstanceResult:
    instance_id: str
    klass: str
    days: tuple[tuple[date, DayResult], ...]
    provenance: list[dict[str, Any]]
    decision_timing: str


@dataclass(frozen=True)
class PublishedInstance:
    summary: dict[str, Any]
    tables: dict[str, pa.Table]


@dataclass(frozen=True)
class PublishedBatch:
    manifest: dict[str, Any]
    instances: dict[str, PublishedInstance]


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
    decision_timing: Literal["next_open", "same_close"]
    look_ahead_sensitive: bool
    files: dict[str, str]


class _Manifest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    format_version: Literal["v1"]
    status: Literal["complete"]
    start: date
    end: date
    instances: list[_ManifestInstance] = Field(min_length=1)


def _files(instance_id: str) -> dict[str, str]:
    return {
        "summary": f"{instance_id}/summary.json",
        **{name: f"{instance_id}/{name}.parquet" for name in _SCHEMAS},
    }


def reserve_output(path: Path) -> None:
    """Reserve a new or empty directory for one writer."""
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or any(path.iterdir()):
        raise ValueError(f"output directory must be new or empty: {path}")
    (path / _INCOMPLETE).touch(exist_ok=False)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def _instance_rows(instance: BatchInstanceResult) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in _SCHEMAS}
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
        for fill in result.fills:
            rows["fills"].append(
                {
                    "trading_date": day,
                    "timestamp": fill.timestamp.isoformat(),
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
    return rows


def write_results(
    path: Path, start: date, end: date, instances: Sequence[BatchInstanceResult]
) -> None:
    """Write instance files, then atomically publish the complete manifest."""
    reservation = path / _INCOMPLETE
    if set(path.iterdir()) != {reservation}:
        raise ValueError("batch output requires a fresh reservation")
    if start > end:
        raise ValueError("invalid batch result interval")
    manifest = _Manifest(
        format_version="v1",
        status="complete",
        start=start,
        end=end,
        instances=[
            _ManifestInstance.model_validate(
                {
                    "instance_id": instance.instance_id,
                    "klass": instance.klass,
                    "provenance": instance.provenance,
                    "decision_timing": instance.decision_timing,
                    "look_ahead_sensitive": instance.decision_timing == "same_close",
                    "files": _files(instance.instance_id),
                }
            )
            for instance in instances
        ],
    )
    for index, (instance, registration) in enumerate(zip(instances, manifest.instances), start=1):
        if instance.instance_id != f"strategy-{index}":
            raise ValueError("invalid batch instance ID")
        dates = [day for day, _ in instance.days]
        if not dates or dates != sorted(set(dates)) or dates[0] < start or dates[-1] > end:
            raise ValueError(f"invalid replay days for {instance.instance_id}")
        (path / instance.instance_id).mkdir()
        rows = _instance_rows(instance)
        summary = _Summary(
            terminal_equity=instance.days[-1][1].capital,
            total_fees=fsum(row["fee"] for row in rows["fills"]),
            fill_count=len(rows["fills"]),
        )
        _write_json(path / registration.files["summary"], summary.model_dump())
        for name, schema in _SCHEMAS.items():
            table = pa.Table.from_pylist(rows[name], schema=schema)
            with (path / registration.files[name]).open("xb") as file:
                pq.write_table(table, file)
    temporary_manifest = path / ".manifest.json.tmp"
    _write_json(temporary_manifest, manifest.model_dump(mode="json"))
    (path / _MANIFEST).hardlink_to(temporary_manifest)
    temporary_manifest.unlink()
    reservation.unlink()


def _required_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or invalid batch result file: {path.name}")
    return path


def read_results(path: Path) -> PublishedBatch:
    """Load a complete v1 manifest, summaries and all required tables."""
    manifest = _Manifest.model_validate_json(_required_file(path / _MANIFEST).read_bytes())
    if manifest.start > manifest.end:
        raise ValueError("invalid batch result interval")
    instances = {}
    for index, instance in enumerate(manifest.instances, start=1):
        instance_id = f"strategy-{index}"
        if instance.instance_id != instance_id or instance.files != _files(instance_id):
            raise ValueError("invalid batch instance ID or result paths")
        if (path / instance_id).is_symlink():
            raise ValueError(f"invalid batch instance directory: {instance_id}")
        if instance.look_ahead_sensitive != (instance.decision_timing == "same_close"):
            raise ValueError(f"inconsistent decision timing for {instance_id}")
        summary_file = _required_file(path / instance.files["summary"])
        summary = _Summary.model_validate_json(summary_file.read_bytes())
        tables = {}
        for name, schema in _SCHEMAS.items():
            with pq.ParquetFile(_required_file(path / instance.files[name])) as file:
                table = file.read()
            if not table.schema.equals(schema):
                raise ValueError(f"incompatible schema for {instance_id}/{name}.parquet")
            tables[name] = table
        instances[instance_id] = PublishedInstance(summary.model_dump(), tables)
    return PublishedBatch(manifest.model_dump(mode="json"), instances)
