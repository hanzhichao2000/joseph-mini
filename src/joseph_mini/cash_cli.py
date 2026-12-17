"""Adapter from an explicit cash-plan factory to the batch command."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from joseph_mini.batch_config import BatchConfig
from joseph_mini.batch_results import reserve_output
from joseph_mini.cash_batch import CashSession
from joseph_mini.cash_config import instantiate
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


def _shared_decision(callbacks: list[Any]) -> Any:
    """Pool simultaneous target weights. An idle budget stays in cash."""
    from math import isfinite

    def decide(previous: date, day: date) -> dict[str, float] | None:
        plans = [callback(previous, day) for callback in callbacks]
        if all(plan is None for plan in plans):
            return None
        if any(plan is None for plan in plans):
            raise ValueError("shared cash strategies must share review dates")
        target: dict[str, float] = {}
        for weights in plans:
            if (
                any(isinstance(w, bool) or not isfinite(w) or w < 0 for w in weights.values())
                or sum(weights.values()) > 1 + 1e-15
            ):
                raise ValueError("invalid strategy allocation")
            for symbol, weight in weights.items():
                target[symbol] = target.get(symbol, 0.0) + float(weight) / len(plans)
        return target

    return decide


def run_cash_cli(config: BatchConfig, output: Path, *, base_dir: Path | None = None) -> None:
    """Only declared accounts share capital. Reference series remain outside the ledger."""
    admitted = (
        frozenset(item.symbol for item in config.universe)
        if isinstance(config.universe, list)
        else frozenset()
    )
    factors, strategies, portfolios, (gateways, open_gateway), builder = instantiate(
        config, base_dir
    )
    if config.start is None or config.end is None:
        raise ValueError("missing cash session window")
    sessions, previous_day, decisions = builder(
        config.model_dump(), factors, strategies, portfolios
    )
    if (
        not isinstance(sessions, list)
        or not sessions
        or not all(isinstance(row, CashSession) for row in sessions)
    ):
        raise ValueError("invalid cash sessions")
    if not isinstance(previous_day, date) or not isinstance(decisions, dict):
        raise TypeError("invalid daily inputs")
    if not set(strategies).issubset(decisions) or any(
        not isinstance(key, str) or not key.strip() or not callable(value)
        for key, value in decisions.items()
    ):
        raise ValueError("invalid daily decisions")
    if any(not config.start <= row.day <= config.end for row in sessions):
        raise ValueError("session outside date window")

    def checked(callback: Any) -> Any:
        def decide(previous: date, day: date) -> dict[str, float] | None:
            weights = callback(previous, day)
            if weights is None:
                return None
            if not isinstance(weights, Mapping):
                raise TypeError("cash decision must be a mapping or None")
            snapshot = dict(weights)
            if not snapshot.keys() <= admitted:
                raise ValueError("cash decision contains a symbol outside the admitted universe")
            return snapshot

        return decide

    decisions = {key: checked(callback) for key, callback in decisions.items()}
    accounts = {}
    for account in config.accounts:
        group = [decisions[s.id] for s in config.strategies if s.account == account.id]
        decide = group[0] if len(group) == 1 else _shared_decision(group)
        accounts[account.id] = CashAccountPlan(
            previous_day, account.initial_capital, 0, decide, gateways[account.id]
        )
    references = sorted(decisions.keys() - strategies.keys())
    if references:
        capitals = {account.initial_capital for account in config.accounts}
        if len(capitals) != 1 or accounts.keys() & set(references):
            raise ValueError("benchmark labels must be distinct and reference capital unambiguous")
        for key in references:
            accounts[key] = CashAccountPlan(
                previous_day, capitals.copy().pop(), 0, decisions[key], open_gateway()
            )
    results = run_cash_plans(CashBatchInput(sessions, accounts))
    metadata = {
        "configuration": {
            "strategies": [
                {
                    "id": strategy.id,
                    "klass": strategy.klass,
                    "portfolio": strategy.portfolio,
                    "accounts": strategy.accounts,
                }
                for strategy in config.strategies
            ]
        },
        "accounts": {
            a.id: {
                "initial_capital": a.initial_capital,
                "kind": a.kind,
                "strategies": [s.id for s in config.strategies if s.account == a.id],
            }
            for a in config.accounts
        },
        "benchmarks": references,
        "gateway": {
            "klass": config.gateway,
            "params": next(iter(gateways.values())).effective_params,
        },
        "sources": config.dal.sources,
    }
    reserve_output(output)
    for name, data in (("cash_daily", results), ("cash_run", metadata)):
        (output / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    (output / ".batch-incomplete").unlink()
