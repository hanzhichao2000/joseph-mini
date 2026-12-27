"""Independent point-in-time observations from caller-supplied admitted daily closes.

The caller owns admission and supplies the complete dated candidate mapping and history.
This module neither fetches data nor constructs portfolio weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, date, datetime
from math import isfinite
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DailyClose:
    contract: str
    day: date
    available_at: datetime
    close: float


@dataclass(frozen=True)
class FactorRequest:
    id: str
    kind: Any
    lookback: int | None = None
    path: Path | None = None
    model_id: str | None = None
    horizon: int | None = None
    assets: frozenset[str] | None = None


@dataclass(frozen=True)
class Observation:
    asset: str
    factor_id: str
    day: date
    cutoff: datetime
    value: float | None
    reason: str | None = None
    diagnostic_only: bool = False
    availability_assumption: str | None = None


def _aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _validate_decision_clock(cutoff: datetime, entry_at: datetime) -> None:
    if (
        not _aware(cutoff)
        or not _aware(entry_at)
        or cutoff.astimezone(UTC) >= entry_at.astimezone(UTC)
    ):
        raise ValueError("cutoff and entry must be aware and cutoff must precede entry")


def observe(
    rows: Sequence[DailyClose],
    day: date,
    cutoff: datetime,
    entry_at: datetime,
    candidates: Mapping[str, tuple[str, str | None]],
    requests: Sequence[FactorRequest],
    *,
    requested: AbstractSet[str] | None = None,
    sessions: Sequence[date] | None = None,
) -> list[Observation]:
    """Compute a complete candidate cross section and then select requested assets.

    Each call is isolated: historical observations, candidate mappings and cutoff are
    part of its input. The caller supplies warmup rows; future or invisible rows are
    excluded. Identical calculations are shared only within this call.
    """
    from joseph_alpha.components import Carry, ExternalForecast, Momentum  # type: ignore[import-untyped]

    _validate_decision_clock(cutoff, entry_at)
    if requested is not None and not requested <= candidates.keys():
        raise ValueError("requested assets must belong to candidates")
    if len({r.id for r in requests}) != len(requests):
        raise ValueError("duplicate factor id")
    if sessions is not None and (list(sessions) != sorted(set(sessions)) or day not in sessions):
        raise ValueError("sessions must be sorted, unique and contain observation day")
    components: dict[str, tuple[str, Any, Any]] = {}
    for request in requests:
        if not request.id:
            raise ValueError("invalid factor id")
        if request.assets is not None and not request.assets <= candidates.keys():
            raise ValueError("factor assets must belong to candidates")
        if request.assets == frozenset():
            continue
        component = request.kind
        identity: Any = id(component)
        if isinstance(component, str):
            if component == "momentum":
                component = Momentum(request.lookback)
                identity = ("momentum", request.lookback)
            elif component == "carry":
                component = Carry()
                identity = ("carry",)
            elif component == "forecast":
                if request.path is None or request.model_id is None or request.horizon is None:
                    raise ValueError("forecast requires path, model_id and horizon")
                component = ExternalForecast(
                    request.path, model_id=request.model_id, horizon=request.horizon
                )
                identity = ("forecast", request.path, request.model_id, request.horizon)
            else:
                raise ValueError("unknown factor kind")
        if isinstance(component, ExternalForecast):
            kind = "forecast"
        elif isinstance(component, Carry):
            kind = "carry"
        elif callable(getattr(component, "compute", None)):
            kind = "window"
            lookback = getattr(component, "lookback", None)
            if type(lookback) is not int or lookback < 1 or sessions is None:
                raise ValueError("window factor requires positive lookback and sessions")
            if type(component) is Momentum:
                identity = ("momentum", lookback)
        else:
            raise TypeError("unsupported factor component")
        components[request.id] = (kind, component, identity)

    decision_utc = cutoff.astimezone(UTC)
    history: dict[str, dict[date, float]] = {}
    seen: set[tuple[str, date]] = set()
    for row in rows:
        if (
            not row.contract
            or not _aware(row.available_at)
            or not isfinite(row.close)
            or row.close <= 0
        ):
            raise ValueError("invalid daily close")
        row_key = (row.contract, row.day)
        if row_key in seen:
            raise ValueError("duplicate daily close")
        seen.add(row_key)
        if row.day <= day and row.available_at.astimezone(UTC) <= decision_utc:
            history.setdefault(row.contract, {})[row.day] = row.close

    cache: dict[tuple[Any, ...], tuple[float | None, str | None, bool, str | None]] = {}
    output: list[Observation] = []
    for asset, (near, far) in candidates.items():
        if not asset or not near:
            raise ValueError("candidate requires asset and near contract")
        for request in requests:
            if request.id not in components or (
                request.assets is not None and asset not in request.assets
            ):
                continue
            kind, component, identity = components[request.id]
            key = (
                identity,
                asset
                if kind == "forecast" or (kind == "window" and type(component) is not Momentum)
                else near,
                far if kind == "carry" else None,
            )
            if key not in cache:
                value: float | None = None
                reason: str | None = None
                diagnostic_only = False
                assumption: str | None = None
                if kind == "window":
                    assert sessions is not None
                    days = [d for d in sessions if d <= day]
                    count = component.lookback + 1
                    closes = history.get(near, {})
                    if len(days) < count:
                        reason = "warmup"
                    elif any(d not in closes for d in days[-count:]):
                        reason = "missing_close"
                    else:
                        safe_component = (
                            component if type(component) is Momentum else deepcopy(component)
                        )
                        value = float(safe_component.compute([closes[d] for d in days[-count:]]))
                elif kind == "carry":
                    near_close = history.get(near, {}).get(day)
                    far_close = history.get(far, {}).get(day) if far is not None else None
                    if near_close is None or far_close is None:
                        reason = "missing_close"
                    else:
                        safe_component = (
                            component if type(component) is Carry else deepcopy(component)
                        )
                        value = float(safe_component.compute([near_close, far_close]))
                else:
                    try:
                        safe_forecast = (
                            component
                            if type(component) is ExternalForecast
                            else deepcopy(component)
                        )
                        point = safe_forecast.at(day, asset, entry_at, decision_at=cutoff)
                        value = float(point.score)
                        diagnostic_only = bool(point.assumed)
                        assumption = point.assumption
                    except ValueError:
                        reason = "forecast_unavailable"
                if value is not None and not isfinite(value):
                    raise ValueError("factor returned non-finite value")
                cache[key] = (value, reason, diagnostic_only, assumption)
            value, reason, diagnostic_only, assumption = cache[key]
            if requested is None or asset in requested:
                output.append(
                    Observation(
                        asset, request.id, day, cutoff, value, reason, diagnostic_only, assumption
                    )
                )
    return output
