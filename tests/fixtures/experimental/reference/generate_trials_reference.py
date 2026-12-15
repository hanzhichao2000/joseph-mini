"""Generate full trial-set FDR references using statsmodels."""

import json
from pathlib import Path

import statsmodels
from statsmodels.stats.multitest import multipletests

root = Path(__file__).parent
fixtures = root.parent / "research_governance"
seen = set()
p_values = []
for batch in range(1, 4):
    for trial in json.loads((fixtures / f"trials_batch{batch}.json").read_text()):
        key = tuple(
            str(trial[field])
            for field in (
                "hypothesis",
                "formula_hash",
                "params_hash",
                "direction",
                "window",
                "horizon",
            )
        )
        if key not in seen:
            seen.add(key)
            if trial["p_value"] is not None:
                p_values.append(trial["p_value"])
reference = {"statsmodels_version": statsmodels.__version__, "p_values": p_values}
for method, name in (("bh", "fdr_bh"), ("by", "fdr_by")):
    reject, adjusted, _, _ = multipletests(p_values, alpha=0.05, method=name)
    reference[method] = {"reject": reject.tolist(), "adjusted": adjusted.tolist()}
(root / "fdr_trials_reference.json").write_text(json.dumps(reference, indent=2) + "\n")
