"""Generate reference data using statsmodels; version recorded in each output."""

import json
from pathlib import Path

import numpy as np
import statsmodels
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.sandwich_covariance import cov_hac

root = Path(__file__).parent
rng = np.random.default_rng(467)
factor = rng.normal(size=240)
returns = 0.3 * factor + rng.normal(size=240)
p_values = [0.001, 0.01, 0.01, 0.03, 0.04, 0.2, 0.5, 1.0]
inputs = {"factor": factor.tolist(), "forward_return": returns.tolist(), "p_values": p_values}
(root / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
lag = int(np.floor(4 * (len(factor) / 100) ** (2 / 9)))
fit = sm.OLS(returns, sm.add_constant(factor)).fit()
se = float(np.sqrt(cov_hac(fit, nlags=lag, use_correction=False)[1, 1]))
hac = {
    "statsmodels_version": statsmodels.__version__,
    "lag": lag,
    "beta": float(fit.params[1]),
    "se_hac": se,
    "t_stat": float(fit.params[1] / se),
}
(root / "hac_reference.json").write_text(json.dumps(hac, indent=2) + "\n")
fdr = {"statsmodels_version": statsmodels.__version__}
for method, sm_method in (("bh", "fdr_bh"), ("by", "fdr_by")):
    reject, adjusted, _, _ = multipletests(p_values, alpha=0.05, method=sm_method)
    fdr[method] = {"reject": reject.tolist(), "adjusted": adjusted.tolist()}
(root / "fdr_reference.json").write_text(json.dumps(fdr, indent=2) + "\n")
