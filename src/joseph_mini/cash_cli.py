"""Adapter from an explicit cash-plan factory to the batch command."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from joseph_mini.batch_results import reserve_output
from joseph_mini.cash_batch import CashSession
from joseph_mini.cash_config import CashConfig, instantiate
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
    """Validate components, then run independently funded accounts."""
    parsed = CashConfig.model_validate(config)
    factors, strategies, portfolios, gateway, builder = instantiate(parsed)
    sessions, previous_day, decisions = builder(
        parsed.model_dump(), factors, strategies, portfolios
    )
    if not isinstance(sessions, list) or not all(isinstance(row, CashSession) for row in sessions):
        raise ValueError("invalid cash sessions")
    if not isinstance(previous_day, date) or not isinstance(decisions, dict):
        raise TypeError("invalid daily inputs")
    if not set(strategies).issubset(decisions) or any(
        not isinstance(key, str) or not key.strip() or not callable(value)
        for key, value in decisions.items()
    ):
        raise ValueError("invalid daily decisions")
    if any(not parsed.start <= row.day <= parsed.end for row in sessions):
        raise ValueError("session outside date window")
    accounts = {
        key: CashAccountPlan(previous_day, parsed.account.initial_capital, 0, decide, gateway)
        for key, decide in decisions.items()
    }
    results = run_cash_plans(CashBatchInput(sessions, accounts))
    reserve_output(output)
    (output / "cash_daily.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (output / ".batch-incomplete").unlink()
