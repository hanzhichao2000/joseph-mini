"""Generate full trial-set FDR references using statsmodels 0.15.0."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import statsmodels
from statsmodels.stats.multitest import multipletests

root = Path(__file__).parent
sys.path.insert(0, str(root.parents[2]))
from test_experimental_trials_fixture import make_ledger

if statsmodels.__version__ != "0.15.0":
    raise RuntimeError("statsmodels 0.15.0 is required")

with TemporaryDirectory(dir=root) as directory:
    ledger = make_ledger(Path(directory))
    inputs = {record.trial_key: record.trial.p_value for record in ledger.test_set()}

reference = {"statsmodels_version": statsmodels.__version__, "inputs": inputs, "outputs": {}}
for method, name in (("bh", "fdr_bh"), ("by", "fdr_by")):
    reject, adjusted, _, _ = multipletests(list(inputs.values()), alpha=0.05, method=name)
    reference["outputs"][method] = {
        key: {"reject": bool(flag), "adjusted": float(value)}
        for key, flag, value in zip(inputs, reject, adjusted, strict=True)
    }
(root / "fdr_trials_reference.json").write_text(json.dumps(reference, indent=2) + "\n")
