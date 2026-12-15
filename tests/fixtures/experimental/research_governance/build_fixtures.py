"""Build deterministic research governance fixtures."""

import json
from pathlib import Path

import numpy as np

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


def trial(i: int, hypothesis: int = 0) -> dict:
    return {
        "hypothesis": hypothesis,
        "formula_hash": f"formula-{i % 10:02d}",
        "params_hash": str(i),
        "direction": (spec, revised)[hypothesis]["direction"],
        "window": ["2024-01-01", "2024-12-31"],
        "horizon": (spec, revised)[hypothesis]["horizon"],
        "prediction_target": (spec, revised)[hypothesis]["prediction_target"],
        "p_value": None if i % 13 == 0 else float(rng.uniform()),
        "outcome": None,
    }


first = [trial(i) for i in range(40)]
second = [*first[:10], *(trial(i) for i in range(40, 70))]
third = [*first[10:15], *(trial(i) for i in range(70, 100)), *(trial(i, 1) for i in range(5))]
for i, batch in enumerate((first, second, third), 1):
    (root / f"trials_batch{i}.json").write_text(json.dumps(batch, indent=2) + "\n")
dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-08-28"))
formula_hashes = np.array([f"formula-{i:02d}" for i in range(10)])
scores = rng.normal(size=(len(formula_hashes), 240))
returns = 0.3 * scores[0] + rng.normal(size=240)
np.savez(
    root / "series.npz",
    dates=dates,
    scores=scores,
    formula_hashes=formula_hashes,
    forward_returns=returns,
)
