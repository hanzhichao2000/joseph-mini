"""Validation of explicitly supplied, immutable intraday contract permissions."""

from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any

from joseph_api.execution import OrderCommand


def freeze_risk_terms(value: Mapping[str, Any], *, account_id: str | None) -> Mapping[str, Any]:
    if set(value) != {"account_id", "revision", "contracts"}:
        raise ValueError("invalid coherent risk terms")
    if not isinstance(account_id, str) or value["account_id"] != account_id:
        raise ValueError("coherent risk account mismatch")
    revision = value["revision"]
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("coherent risk revision is required")
    contracts = value["contracts"]
    if not isinstance(contracts, Mapping) or not contracts:
        raise ValueError("coherent risk contracts are required")
    frozen = {}
    for symbol, item in contracts.items():
        if not isinstance(symbol, str) or not symbol or not isinstance(item, Mapping):
            raise ValueError("invalid coherent risk contract")
        if set(item) != {"valid_from", "valid_until", "allowed", "max_long", "max_short"}:
            raise ValueError("invalid coherent risk contract terms")
        start, end = item["valid_from"], item["valid_until"]
        if (
            not isinstance(start, datetime)
            or not isinstance(end, datetime)
            or start.utcoffset() is None
            or end.utcoffset() is None
            or start.tzinfo != end.tzinfo
            or start >= end
        ):
            raise ValueError("invalid coherent risk validity")
        allowed = item["allowed"]
        if not isinstance(allowed, (tuple, list)):
            raise TypeError("invalid coherent risk permissions")
        normalized = []
        for pair in allowed:
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or pair[0] not in ("BUY", "SELL")
                or pair[1] not in ("OPEN", "CLOSE_TODAY", "CLOSE_YESTERDAY")
            ):
                raise ValueError("invalid coherent risk permission")
            normalized.append(tuple(pair))
        if len(set(normalized)) != len(normalized):
            raise ValueError("duplicate coherent risk permission")
        for field in ("max_long", "max_short"):
            if type(item[field]) is not int or item[field] < 0:
                raise ValueError("coherent risk position limits must be nonnegative integers")
        frozen[symbol] = MappingProxyType(
            {
                "valid_from": start,
                "valid_until": end,
                "allowed": tuple(normalized),
                "max_long": item["max_long"],
                "max_short": item["max_short"],
            }
        )
    return MappingProxyType(
        {"account_id": account_id, "revision": revision, "contracts": MappingProxyType(frozen)}
    )


def check_risk_terms(
    terms: Mapping[str, Any] | None, *, account_id: str | None, command: OrderCommand, at: datetime
) -> None:
    if terms is None or terms["account_id"] != account_id:
        raise ValueError("coherent risk terms are unavailable for this account")
    item = terms["contracts"].get(command.symbol)
    if item is None:
        raise ValueError("coherent risk terms are unavailable for this contract")
    start, end = item["valid_from"], item["valid_until"]
    if at.utcoffset() is None or at.tzinfo != start.tzinfo or not start <= at < end:
        raise ValueError("coherent risk terms are not valid at this clock")
    if (command.side, command.offset) not in item["allowed"]:
        raise ValueError("coherent risk terms do not permit this order")
