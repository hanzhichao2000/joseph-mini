"""Independent daily research over DAL-admitted observations and a supplied calendar."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from math import isfinite
from typing import Any

from joseph_dal.admission import CapabilityAdmission
from joseph_dal.universe_filter import Resolved

from joseph_mini.capabilities import capability_descriptor

from .research import DailyClose, FactorRequest, _validate_decision_clock, observe


@dataclass(frozen=True)
class Review:
    day: date
    cutoff: datetime
    entry_at: datetime
    candidates: Mapping[str, tuple[str, str | None]]

    @classmethod
    def from_resolutions(
        cls,
        day: date,
        cutoff: datetime,
        entry_at: datetime,
        selections: Mapping[str, Resolved],
        *,
        far: Mapping[str, Resolved] | None = None,
    ) -> "Review":
        """Bind only same-session, visible DAL resolutions to logical assets."""

        def contract(resolved: Resolved) -> str:
            if (
                not isinstance(resolved, Resolved)
                or resolved.receipt.day != day
                or cutoff.utcoffset() is None
                or resolved.receipt.cutoff.utcoffset() is None
                or resolved.receipt.cutoff.astimezone(UTC) > cutoff.astimezone(UTC)
                or resolved.receipt.previous_day >= day
            ):
                raise ValueError("expected a visible same-session resolution")
            return resolved.contract

        if far and not far.keys() <= selections.keys():
            raise ValueError("far leg without a main")
        return cls(
            day,
            cutoff,
            entry_at,
            {
                k: (contract(r), contract(far[k]) if far and k in far else None)
                for k, r in selections.items()
            },
        )


@dataclass(frozen=True)
class Sample:
    day: date
    cutoff: datetime
    asset: str
    contract: str | None
    factor_id: str
    horizon: int
    score: float | None
    actual: float | None
    reason: str | None
    availability_assumption: str | None = None


def _clock(row: Mapping[str, Any], field: str) -> datetime:
    stamp = row["known_at"]
    field_stamp = row["field_known_at"][field]
    if (
        not isinstance(stamp, datetime)
        or not isinstance(field_stamp, datetime)
        or stamp.utcoffset() is None
        or field_stamp.utcoffset() is None
    ):
        raise ValueError("expected aware availability clocks")
    return max(stamp.astimezone(UTC), field_stamp.astimezone(UTC))


def _price(value: Any) -> bool:
    return type(value) in (float, int) and isfinite(value) and value > 0


class FactorStudy:
    """Use physical daily bars and resolve the target once at each decision."""

    def __init__(
        self,
        bars: CapabilityAdmission,
        *,
        sessions: Sequence[date],
        expiry: Mapping[str, date],
        inputs: Sequence[CapabilityAdmission] = (),
    ) -> None:
        if not sessions or sorted(set(sessions)) != list(sessions):
            raise ValueError("expected increasing unique sessions")
        self.sessions = tuple(sessions)
        self._index = {d: i for i, d in enumerate(sessions)}
        self._expiry = dict(expiry)
        self.provenance = [source.provenance for source in (bars, *inputs)]
        self._bars: dict[tuple[str, date], Mapping[str, Any]] = {}
        self._closes: dict[tuple[str, date], DailyClose] = {}
        seen = set()
        for source in (bars, *inputs):
            descriptor = capability_descriptor(source.capability_id)
            if (
                descriptor.policy.minute
                or descriptor.schema is None
                or not {"open", "close"} <= set(descriptor.schema.fields)
            ):
                raise ValueError("expected admitted daily bars")
            for row in source.events(source.scope):
                day = row["day"]
                if isinstance(day, str):
                    day = date.fromisoformat(day)
                symbol = row["symbol"]
                key = (symbol, day)
                if key in seen or day not in self._index:
                    raise ValueError("duplicate or off-calendar daily bar")
                seen.add(key)
                if source is bars:
                    self._bars[key] = row
                if _price(row.get("close")):
                    self._closes[key] = DailyClose(symbol, day, _clock(row, "close"), row["close"])
        self._future = capability_descriptor(bars.capability_id).policy.authority_governed

    def _label(
        self, symbol: str | None, index: int, h: int, as_of: datetime | None
    ) -> tuple[float | None, str | None]:
        if not symbol or (self._future and symbol not in self._expiry):
            return None, "unresolved"
        if index + h >= len(self.sessions):
            return None, "unmatured"
        window = self.sessions[index + 1 : index + h + 1]
        if self._future and self._expiry[symbol] < window[-1]:
            return None, "post_expiry"
        for day in window:
            row = self._bars.get((symbol, day))
            if row is None:
                return None, "crossed_gap"
            for field in ("open", "close") if day == window[0] else ("close",):
                if not _price(row.get(field)):
                    return None, "crossed_gap"
                known = _clock(row, field)
                if as_of is not None and known > as_of:
                    return None, "unmatured"
        start = self._bars[symbol, window[0]]["open"]
        end = self._bars[symbol, window[-1]]["close"]
        return float(end / start - 1), None

    def prepare(
        self,
        reviews: Iterable[Review],
        factors: Sequence[FactorRequest],
        *,
        horizons: Sequence[int],
        targets: Mapping[tuple[date, str], str] | None = None,
        as_of: datetime | None = None,
        labels: Mapping[tuple[date, str, int], tuple[float | None, str | None]] | None = None,
    ) -> list[Sample]:
        """Fixed decision contract, T+1 open through T+h close. Never splice rolls."""
        if (
            not horizons
            or len(set(horizons)) != len(horizons)
            or any(type(h) is not int or h < 1 for h in horizons)
        ):
            raise ValueError("expected distinct positive horizons")
        if as_of is not None and as_of.utcoffset() is None:
            raise ValueError("expected aware label cutoff")
        if labels is None and as_of is None:
            raise ValueError("generated labels require an explicit maturity cutoff")
        if labels is not None and as_of is not None:
            raise ValueError("external labels require caller-verified maturity")
        bound = []
        width = 1
        for f in factors:
            if f.assets == frozenset():
                continue
            if isinstance(f.kind, str) and f.kind == "forecast":
                from joseph_alpha.forecasts import ExternalForecast  # type: ignore[import-untyped]

                if not f.path or not f.model_id or not f.horizon:
                    raise ValueError("missing forecast identity")
                f = replace(
                    f, kind=ExternalForecast(f.path, model_id=f.model_id, horizon=f.horizon)
                )
            if hasattr(f.kind, "model_id") and f.kind.model_id != f.id:
                raise ValueError("use the original forecast model_id")
            width = max(width, (getattr(f.kind, "lookback", f.lookback) or 0) + 1)
            bound.append(f)
        result = []
        seen = set()
        spans = {f.id: getattr(f.kind, "horizon", f.horizon) for f in bound}
        for review in reviews:
            i = self._index[review.day]
            _validate_decision_clock(review.cutoff, review.entry_at)
            history = self.sessions[max(0, i + 1 - width) : i + 1]
            contracts = {leg for pair in review.candidates.values() for leg in pair if leg}
            points = observe(
                [self._closes[c, d] for c in contracts for d in history if (c, d) in self._closes],
                review.day,
                review.cutoff,
                review.entry_at,
                review.candidates,
                bound,
                sessions=history,
            )
            for point in points:
                key = (point.day, point.asset)
                contract = (
                    review.candidates[point.asset][0] if targets is None else targets.get(key)
                )
                for h in horizons:
                    if spans[point.factor_id] not in (None, h):
                        raise ValueError("forecast horizon mismatch")
                    identity = (key, point.factor_id, h)
                    if identity in seen:
                        raise ValueError("duplicate research observation")
                    seen.add(identity)
                    if labels is None:
                        actual, reason = self._label(contract, i, h, as_of)
                    else:
                        actual, reason = labels.get(
                            (point.day, point.asset, h), (None, "missing_label")
                        )
                    result.append(
                        Sample(
                            point.day,
                            point.cutoff,
                            point.asset,
                            contract,
                            point.factor_id,
                            h,
                            point.value,
                            actual,
                            point.reason or reason,
                            point.availability_assumption,
                        )
                    )
        return result
