"""Build deterministic research governance fixtures."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from joseph_mini.experimental.holdout import drop_cross_boundary_labels
from joseph_mini.experimental.stats import tsic_regression

root = Path(__file__).parent
rng = np.random.default_rng(1641641)
spec = {
    "mechanism": "momentum",
    "field_semantics": ["price"],
    "direction": "positive",
    "prediction_target": "return",
    "horizon": "5d",
    "baseline": "zero",
    "failure_criteria": ["negative"],
    "evidence_requirements": ["holdout"],
}
revised = {**spec, "mechanism": "revised momentum", "horizon": "10d"}
(root / "hypotheses.json").write_text(json.dumps([spec, revised], indent=2) + "\n")

dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-08-28"))
formula_hashes = np.array([f"formula-{i:02d}" for i in range(10)])
returns = rng.normal(size=len(dates))
scores = rng.normal(size=(len(formula_hashes), len(dates)))
scores[:5] += np.arange(1, 6)[:, None] * 0.15 * returns
scores[4] += 100
window_start = date(2024, 8, 1)
discovery = dates < np.datetime64(window_start)
discovery_dates = dates[discovery].astype(object)
results = {}
for hypothesis in (spec, revised):
    horizon = int(hypothesis["horizon"].removesuffix("d"))
    mask, _ = drop_cross_boundary_labels(
        discovery_dates, [timedelta(days=horizon)] * len(discovery_dates), window_start
    )
    results[hypothesis["horizon"]] = [
        tsic_regression(score[discovery][mask], returns[discovery][mask]) for score in scores
    ]
np.savez(
    root / "series.npz",
    dates=dates,
    scores=scores,
    formula_hashes=formula_hashes,
    forward_returns=returns,
)


def trial(i: int, hypothesis: int = 0) -> dict:
    return {
        "hypothesis": hypothesis,
        "formula_hash": f"formula-{i % 10:02d}",
        "params_hash": str(i),
        "direction": (spec, revised)[hypothesis]["direction"],
        "window": ["2024-01-01", "2024-12-31"],
        "horizon": (spec, revised)[hypothesis]["horizon"],
        "prediction_target": (spec, revised)[hypothesis]["prediction_target"],
        "result": None
        if i % 13 == 0
        else {
            "p_value": results[(spec, revised)[hypothesis]["horizon"]][i % 10].p_value,
            "t_stat": results[(spec, revised)[hypothesis]["horizon"]][i % 10].t_stat,
            "outcome": None,
        },
    }


first = [trial(i) for i in range(40)]
second = [*first[:10], *(trial(i) for i in range(40, 70))]
third = [*first[10:15], *(trial(i) for i in range(70, 100)), *(trial(i, 1) for i in range(5))]
for i, batch in enumerate((first, second, third), 1):
    (root / f"trials_batch{i}.json").write_text(json.dumps(batch, indent=2) + "\n")
