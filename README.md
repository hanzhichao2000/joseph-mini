# joseph-mini

Trading core for the joseph-* family: runtime, portfolio, account, OMS, hard-risk and the day
loop; orders travel through a trading gateway. **One real account has one active JO execution
authority at a time**, and Runtime alone owns the account HALT latch.

Route A (dismantle-and-adopt), Project `joseph-build` #6:

- Receive mature modules from the dismantle line (#862), one unit at a time. Each handover names
  ownership, the exact commit, how existing entry points migrate, and what ran in isolation.
- A unit counts as adopted only when the clean-environment proof passes: install and start without
  the package, then install it and verify every supported entry point and must-run test.
- Strategy-specific replay and experimentation remain in the private sandbox; mini owns only
  reusable execution and the gateway seam.

Boundaries:

- `joseph-api` supplies the shared data model; `joseph-dal` supplies pinned revisions;
  `joseph-alpha` supplies factor/strategy definitions and the pure-Python backend.
- The trading gateway protocol is public and lives in `joseph-trading-gw`; bar fills are its
  `NaiveBarGateway` plugin, and tick fills are the private tick kernel, a plugin of the same protocol.
- A live venue is a gateway plugin; none ships yet, and a plugin never owns JO orders.
- Evidence attaches to GitHub Issues as run manifests; no report trees in this repository.

## Local hooks

Run `uv sync --locked --extra dev`, then `.venv/bin/pre-commit install && .venv/bin/pre-commit install --hook-type pre-push`.
The `keywords/public-boundary.txt` file holds publishable markers only; private-term scanning runs in the private hub on the PR head.

## Reproduce the public boundary check

Run the private dev CLI with `check-keywords keywords/public-boundary.txt .`.
Run the checker from a clean checkout to reproduce CI. It reads paths from the
Git index and content from the working tree. A run with local changes cannot
verify the staged snapshot.

## Run a configured batch

Install Mini and a compatible DAL distribution together with the strategy and
provider plugins named by your configuration. Plugins can also be made available on
the Python import path. Run
`joseph batch --path-config config.yaml --dir-output output/ --start 2025-01-02 --end 2025-01-31`
from that environment. The two date flags are optional and supplied together; without them the
configuration's dates are used. The output directory must be new or empty. See the
[installed fixture example](examples/batch-fixture/README.md) and the
batch invocation and result contract in the public documentation repository at
`packages/joseph-mini/contracts/batch-results.md`.

JSON and YAML use the same model. Supply inclusive dates, optional plugin import
names, named `portfolios`, `accounts` and ordered `strategies`. A strategy
references one portfolio ID and explicitly lists one account ID, for example
`accounts: [simulation]`. Multiple account IDs per strategy are not implemented. Capital belongs to the account. Supply costs through
`trading_gateway.params` or use the gateway defaults. Old singular portfolio
and account commission fields are rejected. A strategy must explicitly provide
`accounts: [simulation]` even when only one account is declared. Replace the old
`account: simulation` or omitted account binding with that list; both old forms
are rejected.

For futures, `EqualNotional` reserves a fixed share per instance.
`ActiveEqualNotional` splits the budget among active instances. Use one
allocation policy per account. The reference owner uses whole lots and accepts
an optional positive account `leverage_limit`. Only a virtual account can opt
into `fractional_diagnostic: true`. These are hypothetical units.
Each instance has a separate execution ledger, without order netting.
A physical account here is a local simulation. Map each logical ID to a distinct
simulation route via the JSON object `JOSEPH_MINI_SIMULATED_ROUTES`. Overlapping
or unverified futures products on a shared physical route are rejected.
The route identifies a local funding pool. Cash simulations also instantiate
a separate quote gateway per route. Route names stay out of the result files.

Opening checks deduct marked losses per position and reserve the remaining
cost of pending opens. Gains on other open positions cannot offset those
losses until realized or settled. This restriction applies to admission only.
Daily settlement books the actual gains and losses.

For futures, the contract and execution-cost multipliers must agree at admission
and again at the fill, even with an explicit commission override. The bar gateway
charges each ordinary close against today's lots first, then prior-day lots of
the same contract and direction. Explicit close offsets restrict that choice.
Partial fills use the remaining lots at execution. The gateway rounds once per
fill and the account books the reported fee once. Estimates never debit cash.
The order manager sums the binary quantities of each partially filled order
exactly and compares the rounded total with the order quantity. It rejects
excess fills without applying a tolerance.
The position manager carries addition roundoff between consecutive opening
reports of the same order, keeping prior-day lots separate. Consecutive partial
closes reduce the starting inventory by their cumulative quantity.
Batch fee allocation applies the same calculation to both today’s and
prior-day lots before pricing the next report. With prior-day lots present,
ordinary closes add the decimal quantities of individual reports before
subtracting from today’s starting lots to preserve half-cent fee boundaries.
When normalized close fees depend on consecutive reports, Mini verifies that
they belong to the same order before posting the adjusted fill.

Declare factors by ID, class and parameters. Install the matching Alpha package
for built-in factors. A strategy referencing a factor must implement
`bind_factors(registry)`. Paths for `ExternalForecast` resolve relative to
the configuration file. Use the actual execution calendar when checking
availability. Under `dal.sources`, list provider IDs in priority order for each requested capability. DAL checks and
fetches coverage for the preferred provider before considering a lower priority.
Only unsupported demands or insufficient coverage allow fallback. Operational
and data errors fail the run.

Calendar planning accepts a shorter leading history when the available calendar
is contiguous and supplies every requested warm-up session.

## Replay an archived diagnostic capture

Run the diagnostic tool from the repository root in the development environment.
For the default fixture format, omit `--capture-namespace` (default `example`).
For an older packet, supply its exact namespace from a trusted external specification.
For instance, a synthetic archive with namespace `archive1` uses:

```sh
python tools/replay_frozen_20d.py "$CAPTURE_DIR" "$REFERENCE_DIR" \
  --capture-namespace archive1 --output "$OUTPUT_DIR"
```

The namespace starts with a lowercase ASCII letter and contains up to 32 lowercase ASCII
letters or digits. It must match both the locator (`archive1-frozen-capture/v1`) and the
margin schema (`archive1-full-margin/v1` or `archive1-margin-rules/v1`). Full margin
requires the trading-date policy. Use an absolute capture directory and keep all inputs
unchanged. The tool checks the original hashes and never guesses the namespace. These
integrity checks cannot authenticate the packet or establish acceptance.

## Gateway setting

The reference order owner accepts fixed quantities only. It rejects cash budgets and funding
references before registering or submitting an order.

The `trading_gateway.klass` setting names an installed gateway plugin; it defaults to `NaiveBarGateway`, the bar gateway
of `joseph-trading-gw`. An id that is not installed fails before any data is read, and the run
record names the gateway that was attached. Mini imports the gateway host only: the bar plugin is
a dependency so that the default is installed, and a test fails on any import of a plugin.

How orders travel:

- The engine admits an order once, at its decision, and submits it to the gateway; it never
  reschedules it or submits it again.
- `same_close` fills at the decision bar's close and is marked look-ahead-sensitive. `next_open`,
  a weight strategy's declared `decision_timing`, is held by the gateway and filled at the open of
  the contract's next bar: the next bar of the day, or the first bar of the next trading day
  across a session boundary, on the admission of its decision. An order still held when the
  window ends is cancelled with the reason `window end`. Finalization orders use `same_close`.
- The legs of a roll leave together, the closing legs first and the opening leg waiting for them;
  an opening leg whose closing leg did not fill is cancelled with `dependency unfilled`.
- A cancelled order's published reason is the owner's when the risk re-check asked for the
  cancellation, and the gateway's otherwise: `window end`, `no fill at the bar`, `participation`
  or `dependency unfilled`. A cancellation takes effect when the gateway confirms it; a fill
  reported before that is applied.
- An order row carries `submitted_at`, the decision time, `placed_at`, when the gateway placed
  the order, and `filled_at`.
- A day that fails after its orders reached the gateway leaves the carried state at the previous
  successful day; a `TradingDayEngine` that saw such a day must be replaced before replaying.

Relative DAL paths resolve from the configuration directory. Automatic lookup
uses `dal.cache_dir` when set, or DAL's default cache root (`$XDG_CACHE_HOME/joseph-dal`
when `XDG_CACHE_HOME` is absolute, otherwise `~/.cache/joseph-dal`). For explicit
offline replay, omit `cache_dir` and supply `dal.revisions` (capability to list of
revision directories) or `dal.replay_manifests` (capability to DAL manifest file)
for each capability with one selected provider each. For a provider requiring a caller
expected record, set `dal.expected_records` to a trusted JSON RevisionRecord file for
that capability, independently of the revision receipt. The record is passed to DAL
when admitting the corresponding `dal.revisions` entry. Do not set an expected record for
`contract-authority`; its separate authority receipt is verified instead.

With `dal.revisions`, Mini admits each capability's pinned revisions once for the
whole run before the first session, strictly and from that one provider, and scopes every
later demand from that admission instead of admitting per demand. A cell a strategy
declares must be covered before replay; a cell only a later session can need is reported
when that session requires it. With DAL replay verification, an eligible immutable revision is
checked before replay and again before the results are published. Its actual file reads retain
the DAL verification rules. For a strategy that demands only its verified incremental clock,
Mini can reuse the admitted clock history when all fields are visible at each bar and trading
days arrive in order. Otherwise it uses the general as-of path. Replay manifests retain DAL's
exact-demand and source validation. For contract catalog and observation selector reads, Mini
validates the complete manifest demand and uses it only when it covers the requested session cells.
Selector plugins receive a scoped view of the verified revisions and manifest demand for each
request; the run provenance retains the original admission. This constrains supported scoped reads,
not direct filesystem access by in-process plugins.

Published-only providers of contract days, contract or index five-minute bars, contract
catalogs or observations require one file provider in `dal.sources.contract-authority`.
The authority receipt identifies the allowed source revisions. Mini verifies its files,
checks coverage including warmup days, and validates the admitted market revisions against
its lineage. Other providers can omit the authority unless they opt into this path.

- To pin the authority, set `dal.revisions.contract-authority: [revisions/authority]`
  to one revision directory relative to the configuration file or an absolute path.
  This works alongside automatic market lookup or fully pinned replay. An invalid pin
  fails even if the environment points to a valid receipt.
- Without this pin, set `JOSEPH_DAL_AUTHORITY` to a revision directory under the DAL
  cache root. Relative environment paths start at that root. Mini records this choice
  as unpinned. Missing or invalid authority inputs stop the run before market replay.
  DAL may retire a corrupt managed cache entry. Replace it with a verified publication.

The `contract_authority` field in `run.json` and the manifest provenance include the
receipt and `pinned` flag. Before comparing two published batches, pass both results
from `read_results` to `joseph_mini.comparison.require_pinned_authorities(baseline, candidate)`.
Both sides must have verifiable pin records.

When automatic sources include `contract-authority`, Mini admits the configured
file-only market inputs for the window. Session reads
use the first provider that covers the requested scope; an optional missing cell
becomes an error when a session requires it. Before replay, Mini reads each admitted
catalog revision once to prepare observation coverage. It uses the coverage cell supplied
by DAL for each row. Scoped reads share the admitted receipt in memory. The published
manifest continues to include the full receipt and the scope for each read. This path
requires DAL and provider implementations supporting partial published-only admission.

For futures, each listed plugin module exports `STRATEGIES`, `DAL_PROVIDERS`, or both. Each
mapping gives stable IDs and their classes. A package can expose these mappings
from `__init__.py`. Importing only declares registrations. DAL handles provider
activation when acquisition is needed. Multiple modules may register distinct strategies
and providers; duplicate IDs are rejected with both module names before acquisition.
Provider selection follows the order configured in `dal.sources`. Runtime configuration checks
provider declarations only for providers listed in `dal.sources`, not other providers exported by
those modules. A strategy implements
`joseph_mini.batch.Strategy`. A strategy that sizes its own targets may define
`bind_account(share)`: the batch calls it with the strategy's capital share (the account's
capital over the number of instances) before planning or data admission, and the strategy sizes
against that share. A weight strategy is never bound, and no strategy is handed the account or
the commission schedule. A strategy declares neither capital nor commission itself; the account and gateway own those settings. It declares DAL coverage cells and prepares day
plans from validated data. A strategy with `planning = "calendar"` and an integer
`warmup_sessions` has its sessions derived from an admitted `trading_calendar` before
its data demands. Mini owns date ordering, day replay, finalization and result
publication; a result records its run metadata and the orders, decisions and
allocations behind each fill. The `actions` trace table records risk cancellations with
`trading_date`, `timestamp`, `order_id`, `decision_id`, `action`, `reason`,
`required_margin`, and `available_margin`. The precomputed target path runs through the day
engine with the configured lot policy; a weight strategy's `decision_timing` selects `same_close` or
`next_open` as described under Gateway setting. Use `joseph-mini runtime-check` for the existing runtime
diagnostic.

A direct-quantity strategy can implement a synchronous `on_opportunity(context)`
method that returns a finite target quantity for each planned opportunity. Mini
fixes the timing at registration. This method defaults to `next_open`, where an
order can fill at the next bar for its contract. Explicit `same_close` is marked
as look-ahead sensitive. The prior precomputed direct path keeps its
`same_close` requirement. Weight strategies use their existing decision interface.

The batch scheduler calls `Engine.replay_batch_day` for each planned direct day.
After processing earlier orders, the engine passes an immutable
`joseph_mini.trading.day_engine.IntradayContext` with the trading date,
decision time (`as_of`), opportunity index, symbol, current closed bar price
(`close`), planned quantity, current long and short quantities for that symbol,
and all fills observed so far that trading day across symbols. Simultaneous
opportunities share the same account snapshot before new orders. A day without
opportunities has no callback. The plugin still receives the full input window
in `prepare(events)` and must keep its plan and retained data causal.

On callback failure Mini preserves the prior settled account state and publishes
no partial batch. Restart with a fresh engine and strategy. Mini cannot undo
plugin side effects. See the [two-day example](examples/batch-fixture/README.md#intraday-callback).

Run metadata records installed distribution versions for Alpha and both trading gateway
packages alongside Mini and its other recorded dependencies. A missing distribution is recorded
as `null`; the recorded configuration identifies the gateway selected for the run.

Incremental clock admission permits a leading run of deliberately empty sessions only
when the admitted provider supplies revision-bound proof of empty coverage. Those sessions
produce no decisions. Once a clock has events, every declared session and clock slot is
required; missing or unproven data still fails admission.

Weight strategy `decide` calls follow the admitted clock's stable UTC order, including when
explicit trading days overlap. Each view uses that decision's cutoff and declared session
lookback. Contract prices and their arrival times are matched to the decision's explicit trading
day. The daily universe snapshot uses previous-session inputs; missing, invalid, or unavailable
required fields produce a data error rather than silently excluding a contract. Target building
and the engine still advance by trading day, so a later trading day's
signal can be decided before the earlier day is built and settled. The day engine requires each
day's execution to follow the preceding settlement; overlapping execution bars are not supported.

For a weight strategy using a Universe selector, Mini resolves the daily selection before
requesting framework five-minute contract bars. A verified null selection leaves a flat
strategy out of that session's allocation and requires no framework bars. Carried positions
and unfinished orders still require their execution and settlement data. Strategy-declared
inputs remain subject to preflight. Missing catalog evidence or sessions without bars for a
selected contract produce a batch error.

With `min_sessions_before_expiry`, supply the published trading calendar
beyond the replay end for the requested expiry test. Every required day,
including closures, needs an explicit `is_trading` and a `known_at` by
the selection cutoff. Field availability also applies. Extra calendar days
do not extend replay or expose future bars.

Weight replay uses the latest positive settlement published for that contract and trading day
by the engine's settlement cutoff. If a required price is unavailable at that cutoff, replay
reports a settlement gap. Settlement also requires the contract multiplier and margin rate
visible at that cutoff. Intraday margin uses the rate already visible at the first replay
event of the session. Contracts the engine does not use need no settlement inputs.

## Historical portfolio volatility

Declare one fixed portfolio per consumer. Supply the ordered session calendar, decision date,
timezone-aware cutoff and local source bindings for that date. The source must publish positive
finite closes with verified availability by the cutoff. A 60-return window needs 61 closes per
symbol. Incomplete or mismatched coverage stops the calculation.

```python
from joseph_dal.demand import plan_daily
from joseph_dal.daily_inputs import prepare_daily
from joseph_mini.portfolio_risk import PortfolioVolatility

risk = PortfolioVolatility("example", "1", ("A", "B"), 60)
plan = plan_daily({"portfolio": [risk.window()]}, sessions=sessions, cutoffs={day: cutoff})
report = prepare_daily(plan, sources, cache_dir=cache_dir)
volatility = risk.calculate(
    report, consumer="portfolio", sessions=sessions, evaluation=day, cutoff=cutoff
)
```

Preparation reads cached observations by default. With a trusted source, explicitly pass
`allow_acquire=True` to prepare missing observations. The result is the unannualized sample
standard deviation (ddof 1) of daily simple returns on a daily-rebalanced equal-weight portfolio.
This diagnostic leaves capital allocation, live risk limits and order routing unchanged.

## Offline cash settlement

For a single long position, call `joseph_mini.cash.settle` once per session
with a target selected before that close. Pass the returned `cash`, `symbol`
and `shares` into the next call. An empty symbol means cash.

```python
from joseph_mini.cash import settle

day = settle(100, "", 0, "A", {"A": 10}, {}, {}, fee_bp=5)
held = settle(day.cash, day.symbol, day.shares, "A", {"A": 5}, {"A": 0}, {"A": 2}, 5)
```

Provide unadjusted closing prices, dividends per prior share and by default positive integer
split multipliers (use 0 and 1 for a held asset without actions). Distributions
credit before the split. A switch sells all shares and buys whole shares with
available cash. Unaffordable purchases leave cash. Fees and optional slippage
are additive basis points on raw traded value per side. NAV includes residual
cash. This helper assumes immediate settlement and never routes orders.

### Offline cash strategies

Use `joseph_mini.cash_batch.run_cash_batch` for a single holding at a time.
Supply ordered CashSession rows with raw closes, per-opening-share dividends
and split multipliers. The strategy receives the prior close date and next
session date. Restrict its inputs to the prior close. Return a symbol to rotate,
an empty string for cash or None to skip review. A missed purchase needs a new
decision. For deferred distributions supply pay_dates on the ex-date and
include payment sessions. Add CashDay.receivable to settlement.nav for equity.
For a fractional conversion, set the symbol's ratio in `splits` and its
`split_rounding` entry to `"up"` or `"down"`. Rounding applies to the total
opening units after multiplication. No cash compensation is modeled.
List halted symbols in `suspended` and provide a valuation mark for held
units. A halt on either side skips the entire switch. The requested target
stays in the log and the next review must issue a fresh decision.
This in-memory path leaves the configured futures batch and order routing unchanged.

### Experimental research analytics

Use `joseph_mini.experimental.analytics` with aligned arrays. Each row is a
review or trading session and columns follow the same asset order.

- `evaluate_factor(scores, forward_returns)` computes Rank IC for each review.
  Mark ineligible scores with NaN and supply complete forward windows.
- `evaluate_portfolio(weights, returns)` compounds long-only closing weights
  against the next session's returns. It assumes exact allocations, zero
  costs and zero interest on residual cash. Provide weights at every close.
- `evaluate_nav(dates, unit_nav)` reports risk, annual returns and drawdown
  for either ideal weights or a funded account. Divide account equity by
  initial capital to keep first-day fees in the result.

### Equal-weight benchmarks

Use `experimental.analytics.evaluate_equal_weight` on total-return levels
for the frictionless benchmark. Set membership on execution rows only.
For funded comparisons, `joseph_mini.cash_benchmark.run_equal_weight` takes
the same cash sessions and an execution-date to eligible-symbols mapping.
Both let weights drift between reviews. The funded benchmark sizes whole
units against a common budget after reserving fees on net trades. It honors
cash payment dates, conversions and suspensions.

### Composite weight decisions

A weight strategy may expose `decide_composite(as_of, view)` and return mappings
with `signal`, `as_of`, `selector`, and `weight`. The host requires a current,
visible mapping from its admitted data, combines contributions for the same
contract and instant, and invokes the strategy's `build_composite_targets`.
The run record's universe entries retain individual contributions and their
selector receipts. Strategies may declare `additional_instruments` as a tuple
of distinct selectors alongside `primary_instrument`; each selector requires
an admitted snapshot at the same cutoff. Signals resolving to one contract
are combined, while different contracts retain separate targets and share the
same account budget. An unchanged weight keeps that contract's original
quantity even if another leg changes or closes. A missing or conflicting
mapping fails before sizing.
A fixed physical leg requires a verified catalog scope containing that exact
contract and a visible contract-day product at the same cutoff. Dynamic
selectors provide their catalog scopes; an all-fixed strategy may declare a
unique `catalog_products` tuple of catalog IDs, or use its `products` tuple
when those IDs already match the catalog. Catalog scopes select data only;
they do not assert product identity. The run records the catalog receipt.
Missing, expired, conflicting or late evidence fails without inferring product
identity from a contract name.

The synthetic cash example declares its two symbols to be assets when calling
Alpha's selector. It requires an Alpha version with the `granularity` argument;
update and lock the compatible dependency before using that example.

### Cash accounts with external strategy plans

The batch command accepts the composable cash configuration shown in
`examples/cash_batch/config.yaml`. It declares dates, explicit plugin modules,
DAL capability provider lists, a named universe, factors, strategies and their
portfolios, initial capital, and a cash trading gateway with execution costs.
IDs may contain spaces. Strategy and portfolio `params.factor` values reference
factor IDs. Put `commission_bp`, `slippage_bp` and `fill_timing` under
`trading_gateway.params`. The gateway validates costs. Plugins extend the
`FACTORS`, `STRATEGIES`, `PORTFOLIOS` and `DAILY_INPUTS` registries. A module may
also declare `DAL_PROVIDERS`, but those providers do not become cash daily adapters.
Cash gateways are discovered by the gateway host. The selected gateway registration
determines the supported execution path; a universe list alone does not select cash
execution. The existing cash gateway requires a universe list and a cash-compatible
account. Duplicate registrations and unknown classes or references fail validation.

A single `dal.sources.daily_bars` provider selects a `DAILY_INPUTS` builder.
Attach a synchronous `validate_cash_universe(config)` to that callable; it receives a
separate normalized configuration and must use its authoritative offline catalog to
confirm every instrument and dataset restriction without data requests or credentials.
Only the literal `True` admits the configuration, before gateway construction or the
builder call. Missing hooks, errors and other results fail closed. Plain functions can
assign `build.validate_cash_universe = validate_cash_universe`; callable objects can
expose a method. Wrappers must check the dataset they actually build. Legacy builders
must migrate, and a DAL provider alone does not satisfy this contract. Catalog accuracy
belongs to the adapter. Every strategy and benchmark weight key, including zero weights,
must be in the configured universe.
It receives the normalized configuration dictionary and instantiated factors,
strategies, and portfolios keyed by ID (portfolios by strategy ID). It returns
`(sessions, previous_day, decisions)`, including every strategy ID and any
additional benchmark accounts. Each decision is a callable; every account starts
with the configured capital. Strategies sharing a cash account
must rebalance together. Mini averages their target weights before settlement.
This existing multi-strategy behavior differs from a composite strategy that first
combines its child signals into one target and then uses one account budget; it
does not establish composite-strategy or futures order-netting behavior.
Benchmark accounts require one unambiguous starting capital. This adapter
rejects cache and replay overrides. The adapter owns data access, calendar completeness,
provider validation and scheduling. The gateway's `quote` prices each signed
quantity and returns signed notional and commission; sizing and settlement use
those same quotes. The included plugin is synthetic and needs no external data.

For each session, `decide(previous_day, execution_day)` returns weights by symbol,
`{}` to move to cash, or `None` to hold until a review. Weights are nonnegative
and sum to at most one; machine-precision excess is normalized to one. The adapter
must use only information available by the
previous close; Mini cannot inspect or enforce its data access. Decisions execute
at the next supplied close. Whole units, turnover fees, dividend receivables,
conversions and suspensions affect account NAV. A suspension of any held or
targeted instrument skips that day's rebalance; a repeated single-asset 100%
target holds its units. Pay-date sessions must be included in the calendar.
The existing single-position and futures interfaces remain available.

Run the included synthetic plugin with:

```sh
PYTHONPATH=examples/cash_batch joseph batch \
  --path-config examples/cash_batch/config.yaml --dir-output /tmp/cash-example
```

`cash_run.json` records bindings, references, sources and effective gateway settings.
Its `configuration.strategies` lists each strategy's ID, class, portfolio ID and
account ID list. It omits strategy parameters and is not a full configuration echo.
The existing account-to-strategy mapping remains under `accounts`.
The output `cash_daily.json` maps account names to daily records containing
`trading_date`, `equity`, `cash`, `receivable`, and `fees`. It contains no
market history or individual trades. Python callers can run the identical logic
with `joseph_mini.cash_cli.run_cash_plans` and use the returned daily records
for P&L analysis. The output directory must be new or empty.

## Experimental research statistics

The optional analysis functions operate on arrays and require no trading runtime.
Run the following with the package installed and NumPy available.

```python
from joseph_mini.experimental.paired import label_overlap_summary, paired_loss_comparison
from joseph_mini.experimental.search import search_simulation

result = paired_loss_comparison([2, 1, 3, 1], [2, 3, 2, 2], lag=1)
print(result.mean_difference, result.lower, result.upper)
for row in search_simulation(rounds=100, budget=20, seed=42):
    print(row.setting, row.strategy, row.false_selection, row.detection)
```

Supply finite losses on identical dates in chronological order. Negative differences
favor the model. The pointwise normal 95% interval uses Bartlett HAC with lag in rows.
Use `label_overlap_summary(starts, ends)` with half-open date windows to count overlapping
pairs and the largest disjoint subset. Neither count estimates independent observations.

`paired_sensitivity(model_loss, baseline_loss, lags=[0, 2], horizon=5,
block_length=5, trials=1000, seed=42, subperiods=[(0, 20)],
rolling_window=10)` returns HAC intervals, every horizon offset mean, a seeded
contiguous moving-block bootstrap percentile 95% interval for the paired mean,
subperiod means and rolling means. Indices are zero-based and half-open; each
offset records its stride and count. Require `1 <= block_length < n` and at least
two bootstrap trials; these bounds do not guarantee a nondegenerate interval. Declare
lags and windows before looking at results. Supply a complete, equally spaced,
ordered grid; no missing pairs may be removed or compressed. Confirm the actual
label intervals and their overlap separately: row spacing and horizon alone do
not establish disjointness or independence. Offset samples need not be independent.
All intervals are pointwise diagnostics, not simultaneous bands.

`search_simulation(..., fresh=True)` also rescores every base and variant candidate
on independent fresh observations, retaining each original selected parent and
candidate identity. The fresh result records parents, all rescored identities and
survivors; it does not select new definitions. This is a fresh screen of all
candidates, not one-time confirmation of discovery survivors. The screening budget
is unchanged. Set `fresh_seed` to a distinct nonnegative integer for explicit
reproduction. With `student=True, fresh=True`, the null arms also screen the same
discovery and fresh candidate arrays using classical iid Student t scores; the
adaptive parent remains the one selected by discovery HAC. The optional SciPy
dependency is needed for this matched Student control.
`iid_null_calibration(rounds=1000, observations=250, seed=42)` compares HAC
normal rejection against the classical Student t test for iid Gaussian nulls on
the same samples. This optional control requires SciPy installed separately in
the analysis environment; it is not a core dependency.

Each simulated round shares inputs between fixed and adaptive searches. The adaptive
search makes variants of the strongest first-batch candidate by absolute t statistic.
Both use the default whole-budget screen. A round can both select an unrelated candidate
and detect the planted family. Rates include marginal Wilson 95% intervals and apply
only to this simulation. See the function docstring for the generator and sampling rules.

### Single daily ETF at the next close

Use a registered daily provider with a local catalog check
(`validate_cash_universe`), trading calendar and execution costs. Declare one
ETF in the universe and one whole-share account. A calendar strategy with
`clock = "daily_bars"` and `decision_timing = "next_close"` supplies one
long-only weight in [0, 1] each session, without warmup or lookback.
Use `EqualNotional`, the reference owner, immediate execution and
`NaiveBarGateway` with explicit participation in (0, 1].

Each daily bar and its fields must arrive by the close. Missing sessions fail validation. Each target uses marked equity
at the decision close. The owner reserves cash including estimated fees.
A gap that makes the outstanding purchase unaffordable cancels it before
matching. A fresh decision uses actual holdings. Suspended sessions have no
capacity. Fills debit or credit trade value and debit the reported fee once.
The ledger shows cash, daily equity includes marked shares, and account
availability excludes open buy reservations. There is no futures margin or
daily variation payment. Remaining shares stay in the account at window end.
This limited example rejects corporate actions and multi-instrument funding.

### Fixed daily futures at the next close

A weight strategy can declare `clock = "futures_bars"` and
`decision_timing = "next_close"` for one fixed physical contract and product.
Use whole lots, `NaiveBarGateway` and explicit participation in (0, 1].
Require a native daily bar for that contract on each planned session.
Dynamic selection is unsupported. No independent opening observation is needed.

A decision at the end of a bar is eligible only at the next trading session's
close. The gateway uses that close and the session volume times participation,
rounded down to lots. A zero volume or an optional bar `extra` flag
(`tradable: false` or `suspended: true`) gives zero capacity. Optional positive
`extra.limit_up` and `extra.limit_down` constrain buys and sells respectively.
Unfilled balances cancel at the attempted close. Settlement uses the admitted
contract settlement price. At window end pending orders cancel and remaining
positions stay in the results without a forced liquidation.

### Daily futures at the next open

A weight strategy with a `futures_bars` clock and `next_open` uses native daily
bars keyed by trading date and physical contract. Their fields
become visible at the supplied bar end. For mainland Chinese futures, the
exchange must match the contract prefix and the close must fall on the
declared trading date in Asia/Shanghai. CFFEX bars must also start on that
date. Commodity night sessions may start on an earlier date. The provider
is responsible for supplying the correct session schedule. The same Batch requires an independently
admitted `futures_open` observation for every replay day and executable physical contract.
The observation contains `day`, `subject`, `symbol`, `timestamp`, `known_at`,
`session_open`, `tradable`, `price`, and `capacity`; times are UTC and the
opening timestamp and session boundary must match the explicitly supplied daily
bar start. Tradability and positive opening capacity must be known at that time.
The daily high, low, close, and total volume never supply opening liquidity.

Declare one physical contract or one registered Universe selector as
`primary_instrument`, one product, and an integer-lot account. A selector resolves
from the previous session's admitted catalog and observations at the decision
clock. The strategy still declares its own physical `futures_bars` signal-clock
cells through `demands`; a selector is not a physical daily-bar cell. The strategy
must provide a suitable signal series across the entire replay. For execution,
Batch separately admits daily bars and opening observations for the selected
contract, held contracts, and contracts with unfinished orders. A target decided
at the daily close is executed no earlier than the next opening; the next day's
selection cannot change an already submitted order. Missing observations fail
the replay. A roll closes the old physical contract and opens the new one,
subject to opening capacity and account admission, and fees apply to actual fills.

Configure sources for both capabilities and the selector's catalog and observation
capabilities when used, and explicitly set the bar gateway's `participation` to a
value in `(0, 1]`. For example, a test plugin can provide
`dal.sources.futures_bars: [fixture]`, `dal.sources.futures_open: [fixture]`,
`strategies[].accounts: [simulation]`, and
`trading_gateway: {klass: NaiveBarGateway, params: {participation: 1.0}}` alongside the
usual calendar, contract-day and execution-cost sources. The names are plugin
examples, not ready-to-use market data. At the final settlement, an open
position requires an eligible closing observation; this opening-only path fails
closed instead of fabricating a closing fill.

A daily selector strategy may opt into history with `selection_history = True` and
set `lookback_sessions` to the number of return segments. Its `demands()` must
include exactly one physical `futures_bars` clock cell for each warm-up and replay
session, including the first session used as the initial price endpoint. In
`decide(as_of, view)`, `view.selection_history()` returns an immutable tuple of
rows limited to that lookback. Each row contains `day`, `previous_day`, `selector`,
`contract`, the selection `cutoff`, `reason`, `previous_close`, `close`, and
`previous_close_known_at` / `close_known_at`. A missing selection or price has a
reason and must not be treated as a return. Both closes in a row belong to the
same physical contract. The strategy can pass the mapped `(day, contract)` closes
and their known times to its trend calculation, and must use only rows without a
reason. The host resolves each warm-up selection at that session's own clock; it
never recomputes a past selection at the current decision time.

For example, a strategy can assemble the inputs for a same-contract trend function
from those rows:

```python
history = view.selection_history()
mapping = {}
closes = {}
for row in history:
    if row["reason"] is not None:
        continue
    contract = row["contract"]
    mapping[row["day"]] = (contract, row["cutoff"])
    closes[(row["previous_day"], contract)] = (
        row["previous_close"], row["previous_close_known_at"]
    )
    closes[(row["day"], contract)] = (row["close"], row["close_known_at"])
# trend_weights(sessions, {product: mapping}, {product: closes}, as_of, window)
```

Use the planned trading sessions for `sessions`; the trend calculation should
return an inactive weight if any segment is absent. This interface supplies
engineering observations, not a continuous price or a market-data completeness claim.
