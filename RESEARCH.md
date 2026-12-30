# Independent factor observations

`joseph_mini.experimental.research.observe` computes observations without starting Batch,
loading a model, or creating portfolio weights. Install the project’s dev
extra to use the built-in components. The caller must supply DAL-admitted daily closes,
physical contract mappings, their availability timestamps, and the complete candidate
universe; this function does not perform or verify admission.

```python
from datetime import date, datetime, timezone
from joseph_alpha.components import Momentum
from joseph_mini.experimental.research import DailyClose, FactorRequest, observe

utc = timezone.utc
days = [date(2025, 1, 2), date(2025, 1, 3)]
rows = [
    DailyClose("contract", days[0], datetime(2025, 1, 2, 15, tzinfo=utc), 100),
    DailyClose("contract", days[1], datetime(2025, 1, 3, 15, tzinfo=utc), 102),
]
observations = observe(
    rows, days[-1], datetime(2025, 1, 3, 15, tzinfo=utc),
    datetime(2025, 1, 3, 16, tzinfo=utc), {"asset": ("contract", None)},
    [FactorRequest("trend", Momentum(1))], sessions=days,
)
```

Pass Alpha `Momentum`, `Carry`, or `ExternalForecast` instances, or a custom component
with a positive `lookback` and `compute(closes)`. Convenience strings `momentum`,
`carry`, and `forecast` accept the corresponding parameters on `FactorRequest`.
ExternalForecast reads Alpha's seven-column frozen forecast format and checks its
availability against the decision and entry clocks. No future forecast is used.

Window factors require an ordered, unique trading calendar including the observation
date. Supply sufficient history for warmup. A missing calendar session yields
`missing_close`, while insufficient calendar history yields `warmup`; neither is
silently bridged. Each row must carry an aware availability timestamp and only rows
visible at the cutoff are used. Carry requires both physical closes on the observation
session. Forecast visibility failures yield `forecast_unavailable`.

`requested` filters returned assets after calculation across candidates, preserving a
complete cross section for dynamic selection. For a later stage whose scope is already
known, set `FactorRequest.assets` to the required candidate set; an empty set skips the
factor. Matching dependencies are reused inside one call. Calls do not share a cache,
so a changed input, mapping, cutoff, or component state cannot reuse a prior result.
Custom components are deep-copied before each independent asset computation; mutable
instance state is not shared across assets or calls. Their class-level and external
side effects remain the component author’s responsibility.

An ExternalForecast value based on an assumed availability time is marked
`diagnostic_only=True` and `availability_assumption` contains the declared assumption.
Other observations default to `diagnostic_only=False` and no assumption. Consumers
must exclude diagnostic-only values from ordinary evidence or trading decisions.
When comparing with an incremental stream, supply the same historical information
that the stream received: a late historical row may be visible at a later cutoff even
though a stream previously observed a gap.

## Decision clocks and trading days

Both `observe` and `FactorStudy.prepare` require timezone-aware clocks.
The decision cutoff must strictly precede entry in absolute time, even across
a daylight-saving transition. Equal instants with different offsets are rejected.

Use each asset's declared trading date for `Sample.day`. In a multi-market
strategy, build samples on the appropriate session calendar for each market.
The report's `time_series` mode groups each asset by the month of that date.
For example, a New York close on December 31 at 16:00 EST belongs to December
even when the decision timestamp is written as January 1 at 05:00 in Shanghai.
The report does not infer trading dates from offsets or exchange names.

For `cross_sectional`, use a common decision instant. Different offsets for
the same instant group together. Separate closes on the same date stay
separate. Period timestamps retain the evaluator's Shanghai display convention.
Only use data available by the shared cutoff. The report does not forward-fill
across markets. For paired HAC comparisons, use a sampling grid appropriate
to each series. Run separate comparisons when market calendars differ.

## From admitted prices to reports

Use the same physical daily bars for the study and the later replay. The host
supplies verified session dates, expiration dates, a decision time and the
first executable instant. Keep the selection receipts with the run. Raw
candidate pairs can also come from a verified two-leg mapping. The first
leg stays fixed throughout each label, even on a roll.

```python
from joseph_mini.experimental.research_study import FactorStudy, Review
from joseph_mini.experimental.research_report import Output, evaluate_outputs

study = FactorStudy(admission.capability("future-bar"), sessions=sessions, expiry=expiry)
review = Review.from_resolutions(day, cutoff, next_open, {"asset": main_resolution})
samples = study.prepare([review], [FactorRequest("trend", Momentum(20))],
                        horizons=[1, 5], as_of=label_cutoff)
report = evaluate_outputs(
    [Output("forward_return", "ratio", "fixed-v1", samples, returns=True, prediction=False)],
    sessions=sessions, mode="time_series",
)
```

For multiple reviews pass their iterable to prepare. The entry is the open on
T+1 and the exit the close on T+h. Include warmup and forward sessions. A
missing expiry, gap, expired contract or incomplete window produces a reason.
The optional inputs argument accepts additional admitted daily sources.
For a signal on a different asset, supply targets keyed by (day, logical asset)
with physical target values. The study retains input provenance. Validate all
supplied mappings and calendars upstream. No order, account or portfolio is used.

For two forecasts with the same model ID and horizon, use separate seven-column
files and prepare each with its own FactorRequest using the original model ID.
Wrap each list in a separate Output with its target, unit and label version.
For an external target such as volatility, pass labels keyed by (day, asset,
horizon) with (actual, reason) values. The caller verifies external label units,
maturity and availability. Leave returns false for volatility. Only declare
returns for simple ratio returns. Set prediction false for arbitrary scores.
The original signal evaluator remains available for its seven-column metrics.

Run `python -m joseph_mini.experimental.research_report request.json` for JSON
output. The request has keys sessions (ordered ISO observation dates), outputs
(a list of Output records including Sample fields), mode, and optionally baseline
and lag together. Serialize Python records with dataclasses.asdict and
json.dumps(default=str). Times must carry offsets. Each sample's factor_id
identifies the model. Use a common decision instant for cross-sectional peers.
Time series are split by asset. Coverage counts reconcile candidate records
to valid samples plus business and engineering exclusions. Configure
business_reasons per output for additional research exclusions.

Paired absolute loss is model minus baseline on identical labels. Each target,
asset and horizon has a separate comparison. Declare the full sampling grid
before evaluation. An internal gap suppresses the interval, retaining the point
estimate and missing dates. The Bartlett HAC 95% interval uses the declared row
lag. Undefined values serialize as null. See [trace comparison](PARITY.md).

Fixed-sample statistics are available from `joseph_mini.experimental.fixed_stats`:
`tsic_regression` and `monthly_scores` require NumPy but do not load search or
trial governance. The existing `joseph_mini.experimental.stats` imports remain
available for compatibility, including the statistical result types.
