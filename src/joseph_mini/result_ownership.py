"""Source ownership evidence for audit consumers of result tables.

Bind each table at its source, while the owning account and instance are known.
The consumer supplies the expected run and ownership from an independent run
context. This evidence detects accidental substitution, not deliberate forgery.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa

_KEY = b"joseph.result_ownership.v1"
_REQUIRED = frozenset({"orders", "fills", "ledger"})


def bind_source_tables(
    tables: Mapping[str, pa.Table], *, run_id: str, account: str, instance_id: str
) -> dict[str, pa.Table]:
    """Attach source identity to each table, including empty tables."""
    if not all(
        isinstance(v, str) and v.strip() and v == v.strip() for v in (run_id, account, instance_id)
    ):
        raise ValueError("source identity must be nonempty strings")
    if not _REQUIRED <= tables.keys():
        raise ValueError("source requires orders, fills and ledger tables")
    result = {}
    for name, table in tables.items():
        if not isinstance(name, str) or not name or not isinstance(table, pa.Table):
            raise ValueError("invalid source table")
        metadata = dict(table.schema.metadata or {})
        if _KEY in metadata:
            raise ValueError("source ownership already attached")
        metadata[_KEY] = json.dumps(
            {"run_id": run_id, "account": account, "instance_id": instance_id, "table": name},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        result[name] = table.replace_schema_metadata(metadata)
    return result


def validate_source_tables(
    tables: Mapping[str, pa.Table], *, run_id: str, account: str, instance_id: str
) -> None:
    """Reject absent, malformed or mismatched ownership for a formal audit."""
    if not all(
        isinstance(v, str) and v.strip() and v == v.strip() for v in (run_id, account, instance_id)
    ):
        raise ValueError("expected identity must be nonempty strings")
    if not _REQUIRED <= tables.keys():
        raise ValueError("audit requires orders, fills and ledger tables")
    for name, table in tables.items():
        if not isinstance(name, str) or not name or not isinstance(table, pa.Table):
            raise ValueError("invalid audit table")
        raw = (table.schema.metadata or {}).get(_KEY)
        try:
            value = json.loads(raw) if raw is not None else None
        except (ValueError, UnicodeDecodeError, TypeError):
            raise ValueError(f"invalid source evidence for {name}") from None
        expected = {"run_id": run_id, "account": account, "instance_id": instance_id, "table": name}
        if value != expected:
            raise ValueError(f"missing or mismatched source evidence for {name}")


@dataclass(frozen=True)
class ReplaySource:
    """Private replay handoff retaining the exact account results."""

    run_id: str
    account: str
    instance_id: str
    days: object
    initial_days: object
    _snapshot: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "_snapshot", pickle.dumps((self.days, self.initial_days), protocol=5)
        )

    def check(
        self, *, run_id: str, account: str, instance_id: str, days: object, initial_days: object
    ) -> None:
        if (
            (self.run_id, self.account, self.instance_id) != (run_id, account, instance_id)
            or self.days is not days
            or self.initial_days is not initial_days
            or self._snapshot != pickle.dumps((days, initial_days), protocol=5)
        ):
            raise ValueError("replay source does not match account, instance or results")


class ProjectedRows(dict[str, list[dict[str, Any]]]):
    """Keep each table attached to its producer until Arrow conversion."""

    def __init__(self, source: ReplaySource, rows: dict[str, list[dict[str, Any]]]):
        super().__init__(rows)
        self._source = source
        self._tables = {
            name: (table, pickle.dumps(table, protocol=5)) for name, table in rows.items()
        }

    def verify(self, source: ReplaySource) -> None:
        if (
            self._source is not source
            or self.keys() != self._tables.keys()
            or any(
                self[name] is not table or pickle.dumps(table, protocol=5) != snapshot
                for name, (table, snapshot) in self._tables.items()
            )
        ):
            raise ValueError("replay source projection mismatch")
