"""Target-aware reports over independent research samples."""

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from math import isfinite
from pathlib import Path
from statistics import fmean
from typing import Any

from .factor_evaluation import evaluate_factor
from .paired import paired_loss_comparison
from .research_sample import Sample


@dataclass(frozen=True)
class Output:
    """One label convention. Keep target identity outside the frozen forecast file."""

    target: str
    unit: str
    label_version: str
    samples: list[Sample]
    returns: bool = False
    prediction: bool = True
    business_reasons: tuple[str, ...] = ("post_expiry", "crossed_gap", "unresolved", "unmatured")


def _compare(
    model: dict[date, Sample], reference: dict[date, Sample], sessions: Sequence[date], lag: int
) -> dict[str, Any]:
    days = [d for d in sessions if d in model and d in reference]
    result: dict[str, Any] = {
        "n": len(days),
        "lag": lag,
        "method": "Bartlett HAC 95%",
        "loss": "absolute",
        "order": "model - baseline",
    }
    if not days:
        return dict(result, reason="no_pairs")
    losses, base = [], []
    for d in days:
        a, b = model[d], reference[d]
        same_instant = a.cutoff.astimezone(UTC) == b.cutoff.astimezone(UTC)
        if not same_instant or (a.actual, a.contract) != (b.actual, b.contract):
            raise ValueError("inconsistent label, contract or decision cutoff")
        assert a.score is not None and b.score is not None and a.actual is not None
        losses.append(abs(a.score - a.actual))
        base.append(abs(b.score - a.actual))
    result["mean_difference"] = fmean(x - y for x, y in zip(losses, base, strict=True))
    common = set(days)
    result["gaps"] = [d for d in sessions if days[0] < d < days[-1] and d not in common]
    if result["gaps"]:
        return dict(result, reason="internal_gap")
    if len(days) < 2 or lag >= len(days):
        return dict(result, reason="insufficient_pairs")
    return result | asdict(paired_loss_comparison(losses, base, lag=lag))


def evaluate_outputs(
    outputs: Sequence[Output],
    *,
    sessions: Sequence[date],
    mode: str = "time_series",
    baseline: str | None = None,
    lag: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Compare predicted values only within a target, asset, horizon and label definition."""
    if not sessions or sorted(set(sessions)) != list(sessions):
        raise ValueError("declare the complete ordered observation calendar")
    if mode not in ("time_series", "cross_sectional"):
        raise ValueError("unknown factor mode")
    if (baseline is None) != (lag is None) or (
        lag is not None and (type(lag) is not int or lag < 0)
    ):
        raise ValueError("declare a baseline and nonnegative lag together")
    report: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("metrics", "factors", "coverage", "exclusions", "comparisons")
    }
    grouped: dict[tuple[str, int, str, str], dict[date, Sample]] = defaultdict(dict)
    definitions: dict[str, Output] = {}
    grid = set(sessions)
    for item in outputs:
        if (
            not item.target
            or not item.unit
            or not item.label_version
            or type(item.returns) is not bool
            or type(item.prediction) is not bool
        ):
            raise ValueError("expected target, unit, label version and semantics")
        prior = definitions.setdefault(item.target, item)
        if (
            prior.unit,
            prior.label_version,
            prior.returns,
            prior.prediction,
            prior.business_reasons,
        ) != (item.unit, item.label_version, item.returns, item.prediction, item.business_reasons):
            raise ValueError("inconsistent target metadata")
        if item.returns and item.unit != "ratio":
            raise ValueError("directional returns require ratio labels")
        for row in item.samples:
            if (
                isinstance(row.day, datetime)
                or row.day not in grid
                or row.cutoff.utcoffset() is None
                or type(row.horizon) is not int
                or row.horizon < 1
                or not row.asset
                or not row.factor_id
            ):
                raise ValueError("invalid observation key")
            table = grouped[item.target, row.horizon, row.factor_id, row.asset]
            if row.day in table:
                raise ValueError("duplicate observation")
            table[row.day] = row
    factors: dict[tuple[str, int, str, str | None], list[dict[str, Any]]] = defaultdict(list)
    valid: dict[tuple[str, int, str, str], dict[date, Sample]] = {}
    for key, table in grouped.items():
        target, h, model, asset = key
        spec = definitions[target]
        meta = {
            "target": target,
            "unit": spec.unit,
            "label_version": spec.label_version,
            "horizon": h,
            "model_id": model,
            "asset": asset,
        }
        pairs: dict[date, Sample] = {}
        valid[key] = pairs
        business = engineering = 0
        losses = []
        factor_instants: set[datetime] = set()
        for day, row in sorted(table.items()):
            if row.availability_assumption is not None:
                engineering += 1
                report["exclusions"].append(
                    dict(
                        meta,
                        day=day,
                        reason="assumed_availability",
                        assumption=row.availability_assumption,
                    )
                )
                continue
            if (
                row.reason
                or row.score is None
                or row.actual is None
                or not isfinite(row.score)
                or not isfinite(row.actual)
            ):
                reason = row.reason or "invalid_pair"
                if reason in spec.business_reasons:
                    business += 1
                else:
                    engineering += 1
                report["exclusions"].append(dict(meta, day=day, reason=reason))
                continue
            pairs[day] = row
            if spec.prediction:
                losses.append(abs(row.score - row.actual))
            if spec.returns:
                # A different session label must not disguise a duplicate observation.
                instant = row.cutoff.astimezone(UTC)
                if instant in factor_instants:
                    raise ValueError("duplicate observation")
                factor_instants.add(instant)
                group = (target, h, model, asset if mode == "time_series" else None)
                factors[group].append(
                    {
                        "timestamp": row.day if mode == "time_series" else instant,
                        "symbol": asset,
                        "score": row.score,
                        "forward_return": row.actual,
                    }
                )
        report["coverage"].append(
            dict(
                meta,
                candidates=len(table),
                business=business,
                engineering=engineering,
                valid=len(pairs),
            )
        )
        if spec.prediction:
            report["metrics"].append(
                dict(meta, n=len(losses), mae=fmean(losses) if losses else None)
            )
    for (target, h, model, group_asset), rows in factors.items():
        summary = evaluate_factor(rows, mode=mode)
        report["factors"].append(
            {
                "target": target,
                "label_version": definitions[target].label_version,
                "horizon": h,
                "model_id": model,
                "asset": group_asset,
                "mode": mode,
                "periods": summary.periods,
                **summary.summary,
            }
        )
    if baseline is not None and lag is not None:
        for (target, h, model, asset), observations in valid.items():
            if model == baseline:
                continue
            spec = definitions[target]
            reference = valid.get((target, h, baseline, asset))
            if reference is None or not spec.prediction:
                raise ValueError(
                    "expected comparable predictions and baseline per target, asset and horizon"
                )
            report["comparisons"].append(
                {
                    "target": target,
                    "asset": asset,
                    "horizon": h,
                    "model_id": model,
                    "baseline": baseline,
                    "unit": spec.unit,
                    "label_version": spec.label_version,
                    **_compare(observations, reference, sessions, lag),
                }
            )
    return report


def _json(value: Any) -> Any:
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_json(v) for v in value]
    return value


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    data = json.loads(args.file.read_text(encoding="utf-8"))
    outputs = []
    for payload in data.pop("outputs"):
        samples = [
            Sample(
                **(
                    r
                    | {
                        "day": date.fromisoformat(r["day"]),
                        "cutoff": datetime.fromisoformat(r["cutoff"]),
                    }
                )
            )
            for r in payload.pop("samples")
        ]
        outputs.append(Output(samples=samples, **payload))
    data["sessions"] = [date.fromisoformat(d) for d in data["sessions"]]
    print(json.dumps(_json(evaluate_outputs(outputs, **data)), default=str, allow_nan=False))


if __name__ == "__main__":
    main()
