"""Adapter from an explicit cash-plan factory to the batch command."""

import importlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from joseph_mini.batch_results import reserve_output
from joseph_mini.cash_batch import CashSession
from joseph_mini.cash_weights import CashAccountPlan, run_cash_weights


@dataclass(frozen=True)
class CashBatchInput:
    sessions: list[CashSession]
    accounts: Mapping[str, CashAccountPlan]


def run_cash_plans(batch: CashBatchInput) -> dict[str, list[dict[str, Any]]]:
    """Run independent accounts over one shared calendar, suitable for notebooks."""
    if not batch.accounts:
        raise ValueError("Expected at least one account")
    return {
        name: [
            {
                "trading_date": row.day.isoformat(),
                "equity": row.nav,
                "cash": row.cash,
                "receivable": row.receivable,
                "fees": row.fees,
            }
            for row in run_cash_weights(batch.sessions, plan)
        ]
        for name, plan in batch.accounts.items()
    }


def run_cash_cli(config: Mapping[str, Any], output: Path) -> None:
    """Load the named external factory exactly once and publish daily account NAV."""
    factory_path = config.get("cash_plugin")
    if not isinstance(factory_path, str) or factory_path.count(":") != 1:
        raise ValueError("cash_plugin must be module:function")
    module, name = factory_path.split(":")
    if (
        not module
        or not name
        or not all(part.isidentifier() for part in module.split("."))
        or not name.isidentifier()
    ):
        raise ValueError("invalid cash_plugin")
    start, end = date.fromisoformat(str(config["start"])), date.fromisoformat(str(config["end"]))
    if start > end:
        raise ValueError("invalid date window")
    factory = getattr(importlib.import_module(module), name)
    batch = factory(dict(config))
    if not isinstance(batch, CashBatchInput):
        raise TypeError("cash plugin must return CashBatchInput")
    if any(not start <= row.day <= end for row in batch.sessions):
        raise ValueError("session outside date window")
    results = run_cash_plans(batch)
    reserve_output(output)
    (output / "cash_daily.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (output / ".batch-incomplete").unlink()
