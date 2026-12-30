"""Fixed evaluation remains usable without research governance or private packages."""

import os
import subprocess
import sys
from pathlib import Path


def test_fixed_evaluation_without_governance_or_private_packages():
    root = Path(__file__).resolve().parents[1]
    code = """
import importlib.abc
import sys
from datetime import UTC, date, datetime
import numpy as np
import pytest

class BlockGovernance(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("joseph_mini.experimental.stats", "joseph_mini.experimental.trials",
                   "joseph_mini.experimental.search", "joseph_mini.experimental.holdout")
        if fullname in blocked or (fullname.startswith("joseph_") and
                                   not fullname.startswith("joseph_mini")):
            raise ImportError("blocked dependency: " + fullname)
        return None

sys.meta_path.insert(0, BlockGovernance())
from joseph_mini.experimental.fixed_stats import monthly_scores, tsic_regression
x = np.arange(8.0)
assert abs(tsic_regression(x, x * 2 + np.sin(x), lag=1).beta - 2) < 0.2
assert monthly_scores([date(2025, 1, i + 1) for i in range(8)], x, x,
                      horizon="1d").valid_months == 1
from joseph_mini.experimental.research_sample import Sample
from joseph_mini.experimental.research_report import Output, evaluate_outputs
day = date(2025, 1, 1)
sample = Sample(day, datetime(2025, 1, 1, tzinfo=UTC), "A", "A", "model", 1, 1., 2., None)
assert evaluate_outputs([Output("price", "ratio", "v1", [sample])], sessions=[day])["metrics"]
raise SystemExit(pytest.main([
    "-q", "tests/test_experimental_analytics.py::test_factor_preserves_reviews_ties_and_late_listings",
    "tests/test_experimental_factor_evaluation.py::test_three_modes_keys_and_hand_computed_values",
    "tests/test_experimental_signal_evaluation.py::test_grouping_default_equal_month_and_pooled_hand_computed",
    "tests/test_experimental_paired.py::test_paired_mean_matches_full_bartlett_covariance_matrix",
]))
"""
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONPATH"] = str(root / "src")
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
