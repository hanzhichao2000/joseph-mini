# Offline paired signal charts

`joseph_mini.experimental.signal_charts.render_signal_charts` renders the five
paired signal views from the tables returned by `evaluate_signals`. It does not
rerun the evaluation. Select one symbol and horizon; preserve all result tables,
including exclusions, from the same evaluation. The function raises `ValueError`
when the sample and exclusion records disagree. It returns a script-free HTML
fragment with inline SVG, suitable for an offline report.

```python
from joseph_mini.experimental.signal_charts import render_signal_charts
from joseph_mini.experimental.signal_evaluation import evaluate_signals

signals = [
    {"date": day, "available_at": "", "symbol": "AU", "score": score,
     "horizon": 5, "model_id": "model-a", "fold": "example"}
    for day, score in [("2025-01-02", 0.1), ("2025-01-03", 0.2)]
]
labels = [
    {"date": "2025-01-02", "entry": "2025-01-03", "exit": "2025-01-08",
     "symbol": "AU", "horizon": 5, "actual": 0.01},
    {"date": "2025-01-03", "entry": "2025-01-04", "exit": "2025-01-09",
     "symbol": "AU", "horizon": 5, "actual": 0.02},
]
result = evaluate_signals(signals, labels)
charts_html = render_signal_charts(result, symbol="AU", horizon=5)
```

Monthly IC and group values come from the evaluation tables. The scatter and
standardized time series use common dates and the evaluation's exclusions.
Missing months are not filled with zero. Scatter sampling keeps entire dates.
This experimental display describes the supplied sample and does not establish
trading performance.

Group bars and high-minus-low labels use the supplied evaluation values. If an
upstream group or high-minus-low metric is non-finite despite having samples,
the group chart marks that metric unavailable and retains any finite bars; it
does not recalculate or replace the value. A group with no samples is not an
unavailable metric, and an entirely empty group chart is omitted as before.
