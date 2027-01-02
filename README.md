# joseph-mini

Trading core for the joseph-* family: runtime, portfolio, account, OMS, hard-risk and the day
loop; orders travel through a trading gateway. **One real account has one active JO execution
authority at a time**, and Runtime alone owns the account HALT latch.

Mini owns reusable execution and the gateway seam; strategy-specific replay and experimentation
are outside Mini.

Boundaries:

- `joseph-api` supplies the shared data model; `joseph-dal` supplies pinned revisions;
  `joseph-alpha` supplies factor/strategy definitions and the pure-Python backend.
- The trading gateway protocol lives in `joseph-trading-gw`; bar fills are its `NaiveBarGateway`
  plugin, and tick fills use a plugin of the same protocol.
- A live venue is a gateway plugin; none ships yet, and a plugin never owns JO orders.

## Local hooks

Run `uv sync --locked --extra dev`, then `.venv/bin/pre-commit install && .venv/bin/pre-commit install --hook-type pre-push`.
The `keywords/public-boundary.txt` file holds publishable markers only.

## Reproduce the public boundary check

Include every intended path in the Git index, then run `python3 -I .github/check_public.py`.
The checker reads both paths and blob content from the index; unstaged and untracked content is not
covered.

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

`joseph ray` delegates to an optional installed extension. Install a compatible
extension to use it; Mini discovers exactly one `joseph.ray` entry point named
`cli`. That entry point must load a callable `main(argv: list[str]) -> int`;
it receives the arguments after `ray` and supplies the command's exit status.
Missing, duplicate, or failing extensions produce an error without running a batch.

JSON and YAML use the same model. Supply inclusive dates, optional plugin import
names, named `portfolios`, `accounts` and ordered `strategies`. A strategy
references one portfolio ID and explicitly lists one account ID, for example
`accounts: [simulation]`. Multiple account IDs per strategy are not implemented. Capital belongs to the account. Supply costs through
`trading_gateway.params` or use the gateway defaults. Old singular portfolio
and account commission fields are rejected. A strategy must explicitly provide
`accounts: [simulation]` even when only one account is declared. Replace the old
`account: simulation` or omitted account binding with that list; both old forms
are rejected.

Daily cash accounts now resize target buys by default at both `next_open`
and `next_close`. The Bar gateway fills the largest affordable whole-lot
quantity, including execution fees, and cancels the remainder. If less than
one lot fits it cancels the order. A cancelled order can have a nonzero
`filled_quantity`. The order table records the reason and the warning log
includes the account, order, symbol, requested quantity and filled quantity.
Set `resize_cash_buys: false` to restore whole-order cancellation for
independent purchases, including an initial buy without a sale. Linked
rotation buys always use a capped quantity.

Daily `next_open` defaults to `sell_then_buy`. Daily `next_close` defaults
to `sell_and_buy`. Both accept either funding policy.

- With `sell_then_buy`, a rotation may sell and buy multiple distinct
  instruments. Each sale must fill in full at the same execution time.
  Missing or partial sales cancel the dependent purchases. The account
  combines confirmed net proceeds and free cash once, then allocates that
  budget to buys in submission order. Same-event reuse of sale proceeds is
  a simulation assumption. The run records the funding policy, resizing
  option and whether same-open or same-close reuse was assumed.
- With `sell_and_buy`, purchases share the cash available at submission
  after reservations. Same-event sales cannot increase that budget.
  Independent close purchases compete in submission order when their bars
  arrive at the same time. Missing bars and pending cancellations keep their
  reservations until confirmed. Concurrent timed releases and interleaved
  symbols are unsupported when multiple close purchases compete.

For example, to reuse sale proceeds at the following daily close, set the
gateway's `fill_timing` to `next_close` and configure the account as follows.

```yaml
accounts:
  - id: simulation
    initial_capital: 100000
    lot_size: 1
    funding_policy: sell_then_buy
```

Resizing requires gateway budget and purchase review support. Two-phase
`same_close` is unchanged. If remaining reservations exceed cash after
report processing, replay rolls back the day.

Report checks for funded `next_close` cover ordinary fixed-quantity orders
on the locked GW/Bar 0.1.10 (`NaiveBarGateway`). The gateway must
invoke the bound callbacks. An approved purchase or a uniquely matched
sell allocation requires a corresponding fill report. Ambiguous allocations
and missing confirmations fail the day. Only confirmed fills enter the ledger.
A sale cancelled without an allocation or fill can legitimately have zero
executions. If a plugin claims to bind the callback, skips it and drops both
`PLACED` and `FILL`, the remaining `CANCEL` is indistinguishable from that
legitimate case. These checks provide no such guarantee for other gateways.

For synchronous futures, bind each strategy to the same portfolio ID and account.
Use `joseph_alpha.exposure.FixedBudget` to reserve equal slices of gross for the
declared selectors and scale each by its signed breakout strength. Flat legs
leave their slice in cash. Use `joseph_alpha.components.EqualWeight` to divide
gross across active instruments. Both require an Alpha build registering the
selected class and a strategy publishing snapshots on a verified common grid.
Strategies may expose a `budget_from` date for a later-listed selector. Its slice
starts on that configured date, including when the first contract has no
previous-day rank. A complete, visible previous-day catalog is required; an
empty catalog does not prove that the product is listed. The slice stays in cash
until a contract is independently resolved. Before the date the selector is
excluded from the budget, while the signal stream remains warm.
This date controls budget membership, not trade eligibility or ordinary exits.
Each boundary produces one portfolio decision. The portfolio ID identifies
one execution ledger. Its decisions retain strategy IDs, contributions and
the final signed weights. Each target's contributions must match the current
strategy snapshots for that selector; inconsistent portfolio output is rejected.
Mini resolves contracts and sizes physical legs.
The former Mini allocation class path is rejected. Historical short policies
`EqualNotional` and `ActiveEqualNotional` retain independent ledgers for older
inputs. Registered class paths are checked without importing arbitrary names.
The reference owner uses whole lots and accepts
an optional positive account `leverage_limit`. Only a virtual account can opt
into `fractional_diagnostic: true`. These are hypothetical units. Futures accounts choose
`margin_class` (`speculative` or `hedging`); see weight replay below.
Each historical instance has a separate execution ledger, without order netting.
A physical account here is a local simulation. Map each logical ID to a distinct
simulation route via the JSON object `JOSEPH_MINI_SIMULATED_ROUTES`. Overlapping
or unverified futures products on a shared physical route are rejected.
The route identifies a local funding pool. Route names stay out of the result files.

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
is contiguous and supplies every requested warm-up session. For fixed bundles,
the calendar scope can limit the estimated lookback. Gaps inside the requested
range still fail admission. For fixed minute futures with execution terms in a
bundle, framework daily bars cover the prior session (when planned) and replay
sessions. Explicit strategy demands retain their full warm-up history.

For research catalog bundles, the opening clock can reuse a minute admission from
the execution bars in the same run. Both requests must name the same physical
contracts for one planned strategy. They must match the same trading day, exact cells,
intervals, manifest, cutoff and binding. Only additional calendar days outside
that request may differ. Selectors, wildcards, multi-day requests, replay
windows and `JOSEPH_DAL_FULL_VERIFICATION=1` do not use this shortcut.

With a DAL version exposing `VERIFICATION_DECLARATIONS`, Mini registers the
DAL verification settings during runtime startup. The shared file is
`$XDG_CONFIG_HOME/joseph/.env` (absolute XDG root) or `~/.config/joseph/.env`.
In ordinary mode an environment override wins and produces a warning without
values. Controlled startup requires the shared file and rejects inherited
verification settings. Batch and prepare-only use the same frozen settings.
Provider sessions do not receive these host options.

DAL keeps ordinary verification by default. Set `JOSEPH_DAL_PERSONAL_RESEARCH=1`
only for immutable, private snapshots bound to a strict-local manifest.
In-place changes may go undetected. `JOSEPH_DAL_FULL_VERIFICATION=1` takes
precedence. `JOSEPH_DAL_VERIFY_CACHE` selects the private verification directory
and is redacted from published runtime configuration. Earlier DAL versions
keep their own verification behavior.

### Prepare the cache without replay

A reported Lake coverage gap stops preparation with a prominent error. The report
identifies the configured provider, capability, day, symbol and interval when
available, and provides a `backfill-plan` operation for review. A coverage gap
can reflect fixed snapshot scope or field evidence; it does not alone establish
that acquisition is needed. Preparation does not automatically acquire Lake data.
For configured direct providers, preparation warns before DAL admission that it checks any configured
cache first and may request missing data only when configuration and authorization
permit. The warning does not mean a request was dispatched; use the report
counters as evidence of observed activity. When DAL reports dispatches the CLI
prints their count separately. A dispatch need not be a network call.

Run `joseph batch --path-config config.yaml --prepare-only` to admit the data a
normal run needs before replay without running the batch. Do not pass
`--dir-output` with `--prepare-only`; `--dir-output` stays required without it.
Both combinations are checked as usage errors before any data access. The flag
performs the same calendar planning, pinned and window pre-admissions, decision
clock, per-instance demand and execution-cost admissions, plus whole-window
catalog and minute cells that replay would otherwise admit day by day. Futures
planning carries the complete warm-up and formal `session_days` in
`AdmissionContext`. Selector preparation uses the previous trading session's
catalog and physical daily bars, then admits the physical execution inputs needed
by replay. It refuses uncached (`cache: false` or
in-memory) providers because there is no cache to prepare, and it never reserves
or publishes an output directory, runs strategy decisions or orders, or strips
PIT availability markers.

When a capability has one provider with DAL snapshot evidence,
the report also includes `lake`: the already planned cells, separated by
instance and interval, and any gap cells carried by the DAL error. Planning may
fail before all demands exist. A reported gap can be a fixed-scope or field
evidence problem, so it does not by itself establish that Lake must acquire
data. The report lists the source, layout and command parameters that must be
supplied explicitly, along with the Lake plan, strict-local and authorized
execution commands. Extract a planned entry or reported gap request using the
report's command and supply the missing fields. For authorized execution,
set TARGET to the exact approved leaf, including the interval directory for
minute bars. See the Lake provider's backfill
request documentation for capability-specific requirements. Never infer a
production source or authorize acquisition from this report. Strict-local may
return a successful exit while still reporting missing cells. These hints do not
change preparation or its exit status.

Standard output carries exactly one JSON report. It has `status` (`prepared`,
`partial` or `failed`), `window`, ordered `stages` (`name` and `status`: `completed`,
`skipped` for stages that do not apply, `deferred`, `failed` or `unresolved`),
`capabilities` (cell count, revision IDs and status per admitted capability,
summarized from calendar, pinned, window and demand admissions),
`deferred` (genuinely optional scopes left for a later run, with capability,
count and reason; empty when none remain) and `read_policy` (the single observed
admission policy, or null when none or several policies were observed), plus DAL
cache provenance when present. Only instances with a dynamic selector without
selection evidence get an `observation-admission` stage; pure fixed composites
and fixed contracts never do. For such selectors, preparation admits T-1 catalog
and T-1 physical daily bars at replay's cutoff on the replay calendar and calls DAL's
`resolve` per day with the instance identity. `Resolved` contracts and the optional
per-strategy `prepare_coverage` list of canonical physical contracts (such as
initial-position, open-order or external-instrument declarations) use physical
minute cells for intraday `next_open`. Other execution modes retain their
product or physical cells. `NormalNull` is an empty selection and `DataError`
fails without substitution. `observation-admission` is `completed`
only when input admission and per-day `resolve` both finish. Missing required
selection input scope or a coverage/catalog conflict is `unresolved` (or
`failed`) with `status` not `prepared` and non-zero exit. `prepare_coverage`
defaults to `[]`, is never passed to strategy factories/decisions or injected into
trading state (and its empty value does not assert flat/no-order state), never
triggers duplicate physical bar/minute fetches beyond DAL's T-dated product binding,
and does not roll expired selections forward.

When preflight manifests carry `source_counters`, each capability entry includes
`source_counters` merged across that capability's admissions, and the report
includes a top-level `source_counters` aggregate across all of them; both are
omitted when no manifest reports them. `source_counters` comes only from the
plugin transport sink and reports `attempts` (physical transport requests, with
`by_outcome` `ok`/`failed` and `by_endpoint` counts), `pages`, `retries`,
`initial`, `batch_sizes` (`min`, `max`, `sum`), `live_client_constructions`,
`dispatches` and `observed_dispatches` (DAL-side sink counters, never vendor
calls), and `measured`. `measured` is true only when every dispatch reported at
least one transport attempt (`observed_dispatches == dispatches`); a warm
preparation served from cache therefore reports `measured: true` with zero
attempts, constructions and dispatches, while an uninstrumented provider
reports `measured: false` rather than substituting dispatch counts as provider
calls. `batch_sizes.min` is the smallest batch size among summaries with
attempts (0 when no attempt was recorded). Transport counters from failed
admission attempts whose preflight manifests report `source_counters` (such as
a calendar-prefix admission retried with a trimmed suffix, or a failed stage)
are merged once per failed admission into the global aggregate and into that
capability's `source_counters` when reported there, without adding their rows
or revisions to admitted capabilities. If a DAL `AdmissionError` or
`DalHostError` carries no counters itself, only its direct inner exception's
manifest is read once; a failed admission that dispatched but has no usable
counter report is marked unmeasured (`measured: false`) rather than measured
with zero attempts.

Capabilities whose admitted rows carry the row field `availability_convention`
also report `pit_availability`, mapping each convention name to its admitted
row count. Rows with `availability_convention` equal to `null` or missing are
counted under `actual_acquisition_clock` whenever at least one row carries the
field; `pit_availability` is omitted when no admitted row carries the field.
Repeated admissions of the same revision cell count its rows once. DAL computes
this summary from the rows its preflight already decoded and decodes only cells
that preflight did not scan. Published manifest provenance carries the same
summary per admission as `pit_availability`, with the observed `known_at`,
`field_known_at` and `observed_at` ranges, built from preflight records without
decoding rows. This summary is data-quality metadata only: it never marks a
field gap, triggers a re-query or rewrites row markers.

The command exits 0 when every applicable stage completed or
only deferred stages remain, and non-zero when a stage failed or is unresolved.
A fixed archive bundle that fails verification during cache selection produces
the same JSON failure report and exits 1.
Uncached-provider refusal and usage errors exit non-zero with a diagnostic on
standard error instead.

Preparation is only complete when a separate normal process can reuse it. After
`--prepare-only` exits 0, run `joseph batch --path-config config.yaml --dir-output warm/`
in a new process against the same configuration and cache. Every stage marked
`completed` reads from cache without fetching upstream data, and a fixed-contract
configuration runs warm without source calls and produces the same economic
results as a cold run.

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

For daily futures weight execution at `next_close`, a `future-bar` decision clock and a daily
bar gateway must be declared. Provide an explicit timezone-aware `decision_cutoffs` entry for
each session whose clock demand is a product; the value is an admission upper bound, while the
actual decision follows the admitted event time. Execution uses the next session's physical
contract close only when its row is available by the close. Missing or late data fails the run.
This daily timing does not enable minute `next_close` execution.

By default, the existing `dal.sources` priority list retains its ordinary single-source behavior.
When decisions and executions need distinct daily-bar sources, explicitly set
`dal.future_bar_roles: {decision: <provider>, execution: <provider>}` and list exactly those two
distinct providers under `dal.sources.future-bar`. The decision and execution admissions use
separate source bindings and caches; order in the source list does not choose a role. The dual
source mode requires a futures host with selectors only, execution terms, and daily `next_close`.
It rejects fixed contracts and mixed instrument lists before admission. It also rejects
fixed input pins and manifests until each role can bind its own authenticated input version;
ordinary single-source pinned and manifest inputs retain their existing behavior.


How orders travel:

- The engine admits an order once, at its decision, and submits it to the gateway; it never
  reschedules it or submits it again.
- A strategy's `decision_timing` belongs to decision scheduling and determines its result's
  look-ahead metadata. Gateway matching is configured independently with
  `trading_gateway.params.fill_timing`: `same_close` fills at the order's `as_of` bar close,
  `next_open` fills at the next eligible bar open (including across a session boundary), and
  `next_close` fills at the following trading session's admitted daily close. Order commands carry
  `as_of` and order intent, never a fill policy. A `same_close` decision is look-ahead-sensitive;
  a `same_close` fill setting alone does not set that metadata.
  In the funded daily-security path the decision and its order
  are recorded and submitted at review session T close with `as_of` at that close. The configured
  gateway fills at T for `same_close` or the following trading session for `next_close`. Result
  metadata for composed decisions records `decision_timing` and `look_ahead_sensitive` as null: gateway execution
  timing and any same-close look-ahead risk must be assessed from its configuration. Older
  result readers cannot read these null fields; current readers retain support for old results.
  Legacy daily ETF strategies retain their declared timing and look-ahead metadata.
  At every window end, unresolved orders cancel with `window end`; open positions are valued and
  retained without finalization orders, extra fills or fees. Each instance summary's deterministic
  `warnings` list identifies retained positions with `window_end_open_positions`. Legacy direct
  strategies also report `execution_source_continuity_unverified`: their inputs do not establish
  a trusted trading-source binding, so an underlying source switch may go undetected. Gateway
  execution validation uses the trading input class, independently of the strategy signal clock.
  A legacy daily record establishes that class only through its configured, registered adapter
  and an independent expected record matching the admitted revision and full requested coverage;
  an unsupported or unconfirmed `next_close` fails without a normal result summary. For minute
  futures weight execution, `--prepare-only` also validates gateway settings against admitted
  execution inputs before reporting success, even when `bar_class` is omitted. A replay
  that proceeds with unknown execution class records `execution_class_unverified` in its warnings.
- For daily futures weight replay with `next_close`, a configured `trading_sessions`
  template supplies the first start and last close for each admitted trading day. Without a
  template the existing Shanghai daily bounds apply. Session bounds do not establish when
  a price became available. Late execution prices fail at the configured close.
- With session admission enabled, the engine checks each target against the admitted
  calendar and configured session windows. The final five minutes of each window and
  times outside the windows block targets, including reductions. Naive timestamps use
  the template's local clock. Without a template the two legacy closing guards remain.
  Disabling session admission skips this target check.
- Futures catalog identities use DAL validation against the admitted product. Short
  legacy names inherit that product’s exchange. Conflicting contract identities fail.
- For a known execution bar class and explicit fill timing, Batch checks the selected
  gateway's execution validation hook before opening the session. The reference order
  owner binds each physical order ID to its account and symbol before submission and
  checks reports against that binding.
- A weight strategy whose clock is `future-bar-minute` gets framework execution bars at the
  clock's declared interval, and each replay bar starts one row interval before its end. Cells of
  1-minute and 5-minute intervals of one product coexist in a batch as separate cells with separate
  revisions and provenance. Selector, window and pinned admission demand the same interval. One
  demand mixing intervals is refused at admission, before any session runs; rows of several
  intervals inside one admitted cell fail as a data-integrity error naming the cell and intervals.
  External minute rows cannot claim the internal opening-point marker; such input is rejected.
  When one instance's clock, framework bars
  and strategy minute demands do not share one interval, the run completes and a
  `minute_interval_mismatch` entry naming each capability, interval and demanding component is
  added to that instance's `warnings` and printed to stderr; a single-interval instance has none.
- The legs of a roll leave together, the closing legs first and the opening leg waiting for them;
  an opening leg whose closing leg did not fill is cancelled with `dependency unfilled`.
- A cancelled order's published reason is the owner's when the risk re-check asked for the
  cancellation, and the gateway's otherwise: `window end`, `no fill at the bar`, `participation`
  or `dependency unfilled`. A cancellation takes effect when the gateway confirms it; a fill
  reported before that is applied.
- An order row carries `submitted_at`, normally the decision timestamp, `placed_at`, when the
  gateway placed the order, and `filled_at`. In the funded daily-security `next_close` path
  `submitted_at` and the command's `as_of` are the review close. A decision row's `timestamp` and
  `execution_date` identify that review close; the gateway's fill policy determines `filled_at`.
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
when admitting the corresponding `dal.revisions` entry. A historical authority receipt
requires an independent expected record keyed by `future-contract-authority`; its original
receipt identity is preserved.

With `dal.revisions`, Mini admits each capability's pinned revisions once for the
whole run before the first session, strictly and from that one provider, and scopes every
later demand from that admission instead of admitting per demand. A cell a strategy
declares must be covered before replay; a cell only a later session can need is reported
when that session requires it. With DAL replay verification, an eligible immutable revision is
checked before replay and again before the results are published. Its actual file reads retain
the DAL verification rules. For a strategy that demands only its verified incremental clock,
Mini can reuse the admitted clock history when all fields are visible at each bar and trading
days arrive in order. Otherwise it uses the general as-of path. Clock rows identify their
cell symbol by non-empty `subject` (the product for futures), else `symbol`, else `instrument`
(canonical spot rows). Setting top-level `verify_clock_grid: false` (default `true`) skips the
full incremental clock grid scan and replay visibility still uses the general as-of path;
`manifest.json` records `clock_admission: "skipped"` so the relaxation is explicit
(omitted on verified runs). Replay manifests retain DAL's
exact-demand and source validation. For contract catalog and observation selector reads, Mini
validates the complete manifest demand and uses it only when it covers the requested session cells.
Selector plugins receive a scoped view of the verified revisions and manifest demand for each
request; the run provenance retains the original admission. This constrains supported scoped reads,
not direct filesystem access by in-process plugins.

Published-only providers of contract days, contract or index five-minute bars, contract
catalogs or observations require one file provider in `dal.sources.future-contract-authority`.
The authority receipt identifies the allowed source revisions. Mini verifies its files,
checks coverage including warmup days, and validates the admitted market revisions against
its lineage. Other providers can omit the authority unless they opt into this path.
A selected historical index-minute adapter also requires authority; standalone spot-minute
sources do not. In a governed futures window, an ambiguous published-only spot-minute source
is rejected unless an independently verified original record identifies an index source.

- To pin the authority, set `dal.revisions.future-contract-authority: [revisions/authority]`
  to one revision directory relative to the configuration file or an absolute path.
  This works alongside automatic market lookup or fully pinned replay. For a historical
  `contract-authority` receipt, also supply its independent original record under
  `dal.expected_records.future-contract-authority`. An invalid pin fails even if the
  environment points to a valid receipt.
- Without this pin, set `JOSEPH_DAL_AUTHORITY` to a revision directory under the DAL
  cache root. Relative environment paths start at that root. Mini records this choice
  as unpinned. Missing or invalid authority inputs stop the run before market replay.
  DAL may retire a corrupt managed cache entry. Replace it with a verified publication.

The `contract_authority` field in `run.json` and the manifest provenance include the
receipt and `pinned` flag. Before comparing two published batches, pass both results
from `read_results` to `joseph_mini.comparison.require_pinned_authorities(baseline, candidate)`.
Both sides must have verifiable pin records.

When automatic sources include `future-contract-authority`, Mini admits only the
authority-governed market inputs for the window (contract days and five-minute bars,
catalogs, and observations). Non-governed configured sources such as example bars,
standalone spot-minute data, and `futures_open` stay on the normal cached/default
admission path; their published provenance keeps the ordinary shape without a window
receipt. Opt-in catalog projections to observations or future bars require a configured
file-only provider and source for each projected target; a missing or non-file target
fails closed before replay. For mixed native and plugin selectors, future-bar projection
is limited to native selector session days while observations cover every projected
catalog day. Governed window session reads use the first provider that covers the
requested scope; an optional missing cell becomes an error when a session requires it.
Before replay, Mini reads each admitted catalog revision once through DAL projection.
Scoped reads share the admitted receipt in memory. The published manifest continues to
include the full receipt and the scope for each read. This path requires DAL and provider
implementations supporting partial published-only admission.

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
`warmup_sessions` has its sessions derived from an admitted `trading-calendar` before
its data demands. Mini owns date ordering, day replay, window-end valuation, retained-position warnings and result
publication; a result records its run metadata and the orders, decisions and
allocations behind each fill. The `actions` trace table records risk cancellations, and on the timer path owner deadline cancels and wake-ups, with
`trading_date`, `timestamp`, `order_id`, `decision_id`, `action`, `reason`,
`required_margin`, and `available_margin`. The precomputed target path runs through the day
engine with the configured lot policy; a weight strategy's `decision_timing` selects `same_close`,
`next_open`, or `next_close` as described under Gateway setting. Use `joseph-mini runtime-check` for the existing runtime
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

For pinned BTCUSDT and ETHUSDT spot-minute research, a compatible API and DAL
installation can deliver `crypto-spot-bar-minute` rows through the same direct
strategy `demands` and `prepare` interface. Use one-minute, product-qualified
coverage cells with `dal.revisions` and independent `dal.expected_records`.
Decode the admitted row with DAL, apply the strategy's availability checks and
pass the resulting archived `SpotClosedMinute` to `Bar.from_spot_minute(record)`.
The bar carries the qualified instrument, UTC open, exclusive minute end and
the open's UTC date. A minute ending at midnight belongs to the preceding day.
Keep the original record and its provenance for research evidence. The bar's
timestamp measures completion, and the source's first-known clocks stay on the
record.

Use these bars as decision observations in `ReplayDay.opportunities`, in timestamp
order. Each observation must complete after the previous replay day's settlement
and at or before its own day's settlement. A flat target produces an allocation
trace with reason `spot observation only`. A nonzero target fails the batch with
an explicit spot execution error. Spot
observations cannot be used as gateway execution bars. Traceable flat decisions
cover strategy consumption only, with no spot order, fill or cash-account
execution semantics.

On callback failure Mini preserves the prior settled account state and publishes
no partial batch. Restart with a fresh engine and strategy. Mini cannot undo
plugin side effects. See the [two-day example](examples/batch-fixture/README.md#intraday-callback).

A direct-quantity strategy can instead declare host-scheduled timers. It sets
`timer_subscriptions` to a sequence of `joseph_mini.oms.TimerSubscription`, and
implements `decide_timer(invocation, view)`, which returns a `TimerDecision` or a mapping of
symbol to target quantity. The strategy must use `planning = "calendar"` and
`decision_timing = "next_open"`. It must not define `on_opportunity` or `decisions`, and its
`prepare` returns days with execution `bars` but no opportunities. The run config needs a
`trading_sessions` template. Quote the times, because YAML reads an unquoted `13:00` as a
number:

```yaml
trading_sessions:
  timezone: Asia/Shanghai
  windows:
    - {start: "09:30", end: "11:30"}
    - {start: "13:00", end: "15:00"}
    # add {start: "21:00", end: "23:00", previous_evening: true} for a night session
```

The host replays the timers (described under the order owner below) over the admitted
`future-bar-minute` rows of the strategy's own demands and the admitted trading calendar. A row
is visible at its `known_at`, or at its `timestamp` when it has no `known_at`. A missing required
input fails the run unless the subscription sets `on_missing_input="skip"`. Each submitted target
becomes a next-open order submitted at the fire time. Bars reach the replay at the time they
become visible. All targets of one fire are admitted together at the fire time, against only the
bars visible by then. Each order is anchored on the latest completed bar of its contract visible
at or before the fire time. It is handed to the gateway only after every bar that opened before
the fire time, so it fills at the open of the first bar whose open time is at or after the fire
time; an earlier open is never backfilled. For
example, a 13:01:30 timer over one-minute bars fills at the open of the bar ending 13:03, not
at the 13:01 open. When no such bar exists that day, the target is recorded as not placed. A
contract without any visible bar at the fire time follows `on_missing_input`. Decision records carry the subscription, boundary, and the
scheduled, fired, event and visible times. Boundaries that were skipped, cancelled or not placed
are listed with their reasons in the `timer_boundaries_not_executed` summary warning. Strategies
without `timer_subscriptions` or configured `timers` are unaffected.

A run config can add or replace timers of one strategy instance without code changes. The
entries of `strategies[].timers` take the `TimerSubscription` fields, with `id` for the
subscription id, ISO 8601 durations such as `PT30M` or `-PT5M` and timezone-aware instants:

```yaml
strategies:
  - id: strategy-1
    klass: EveryHalfHour
    timers:
      - {id: late, kind: once, at: "2025-01-02T14:30:00+08:00"}
      - {id: every-30m, kind: periodic, every: PT1H, replace: true}
```

A new id follows the strategy's subscriptions in config order. An id the strategy already
declares fails the run unless the entry sets `replace: true`; it then replaces the whole
subscription in its place. `replace` naming an id the strategy does not declare, or one id twice in
the config, fails. The strategy still decides every timer through `decide_timer`, and configured
timers on a strategy without it fail before planning or admission. A strategy's
`timer_subscriptions` may be empty, but the merged set must not be. When a config declares
`timers`, the run record lists the merged set under `strategies[].timers`, each entry with its
`source`: `strategy`, `config` or `config-replace`.

A `TimerDecision` may also `schedule` new subscriptions while the run replays. Timers are
requested only by timer decisions; bar callbacks cannot request them.

A 30-minute rebalance declares, beside its usual `prepare` and `demands`:

```python
from datetime import timedelta
from joseph_mini.oms import TimerSubscription

class EveryHalfHour:
    planning, decision_timing = "calendar", "next_open"
    timer_subscriptions = (TimerSubscription("every-30m", "periodic", every=timedelta(minutes=30)),)

    def decide_timer(self, invocation, view):
        return {"CFFEX.IF2503": 1.0}  # target quantity per symbol; {} submits nothing
```

A weight strategy with the `future-bar-minute` clock opts in the same way, with
`decision_timing = "next_open"` and the same `trading_sessions` config. Its
`timer_subscriptions` may be empty. The host asks `decide_timer(invocation, view)` only at
fired boundaries, never at clock events. The `view` is the strategy's usual decision view as of
the fire time, so it shows only rows visible by then. The call returns `(symbol, weight)`
pairs, a mapping of symbol to weight or a `TimerDecision` whose `targets` are weights. A symbol
may be a product, a Universe selector or a physical contract. Products and selectors resolve
through the day's admitted selection, exactly as for clock decisions. A required input, a target
and a scope symbol are checked against the contract they resolve to that day. No other contract
substitutes it. Each target also needs its contract's clock bar ending at the boundary to be
visible; otherwise `on_missing_input` applies. Every boundary must be a period end of the clock
bars, so the decision fills at the next bar's open. For example, a 13:01 decision over one-minute
bars fills at the open of the bar ending 13:02. An off-grid boundary such as 13:01:30 fails
the run. All weights of one fire form one decision at the fire time. The host records one
decision per weight with the timer times. The strategy must not define `decisions`,
`decide_composite` or selection evidence. Security markets are not supported.

```python
class EntryExit:  # a weight strategy with clock = "future-bar-minute"
    decision_timing = "next_open"
    timer_subscriptions = (
        TimerSubscription("entry", "session_relative", anchor="close",
                          offset=-timedelta(hours=1, minutes=59)),  # 13:01
        TimerSubscription("exit", "session_relative", anchor="close",
                          offset=-timedelta(minutes=5)),  # 14:55
    )

    def decide_timer(self, invocation, view):
        return [("IF", 0.5 if invocation.subscription_id == "entry" else 0.0)]
```

`python tools/timer_replay_benchmark.py --days 5` runs such a strategy and its Bar-only
equivalent on seeded synthetic bars. It prints wall time, peak traced memory, fills and
fired, skipped and duplicate boundary counts as JSON. It is a report, not a test.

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

For supported futures weight strategies, `universe.symbols` can declare the instruments once:

```yaml
universe:
  symbols:
    - symbol: SHFE.rb@1
  filters:
    futures:
      min_volume: 0
```

By default, use one symbol per exchange-qualified product. A composite strategy
can opt into distinct selectors or fixed contracts for the same product:

```yaml
universe:
  allow_duplicate_products: true
  symbols:
    - symbol: SHFE.ag%1
    - symbol: SHFE.ag*1
```

Symbols must still be unique. Decisions must identify each leg by its full symbol.
A product alone cannot identify a leg when the product repeats. Each selection
keeps its own evidence. Weights resolving to the same physical contract combine
before sizing, while different contracts trade separately.

Mini supplies the instruments and products from this list; do not repeat
`primary_instrument`, `additional_instruments`, or `products` in strategy parameters.
The futures filter uses the existing DAL selector. This object form currently supports the
futures entry path; use the existing daily universe list for spot ETF strategies. Nonempty
`filters.spot` is rejected because spot filtering is not implemented.

With `min_sessions_before_expiry`, supply the published trading calendar
beyond the replay end for the requested expiry test. Every required day,
including closures, needs an explicit `is_trading` and a `known_at` by
the selection cutoff. Field availability also applies. Extra calendar days
do not extend replay or expose future bars.

Batch binds product-level minute requests for a single futures selector when the
strategy supplies an explicit `decision_cutoffs` schedule and uses a manifest or
pinned minute revisions. The framework asks DAL Universe to resolve the previous
session's inputs once per instance and trading day. Preparation and replay each use
that day's result for the physical minute request and for any incremental clock
grid. A product cell and its selected contract cannot both claim the same grid
slot. Time, interval and required-field checks still apply. Strategies with their own
selection evidence, listing budgets or multiple instruments retain their own paths.

For these bound minute selectors with `next_open`, the explicit cutoff selects
a contract from prior-session inputs. The strategy clock uses the selected
contract's completed minutes. A separately declared product clock retains
its own input cells. Each execution leg has its own opening time.

For intraday `next_open`, ordinary selectors and synchronous portfolios share
one physical execution scope per instance and session. It includes selected
contracts and fixed legs. Preparation also checks each child's `prepare_coverage`
and possible carry from earlier replay selections through their verified maturity.
Warmup signals alone create no trading obligation. Strategy-provided selection
evidence remains a runtime input. Preparation can check its declared legs
without calling strategy hooks.

Replay adds actual positions and unfinished orders until their last obligation
ends. An empty selection with no obligations requires no execution minutes.
Opening checks, matching, fees and margins use the same legs. For ordinary
providers, day-level `execution-terms` requests carry the physical contract
binding. Providers must honor that binding. Product catalogs and historical
daily bars retain the coverage needed for selection. Daily execution keeps
its independent opening clock.

The internal `weights` module has been retired. `futures_inputs` indexes admitted
data, `futures_targets` resolves target identities and `futures_plan` assembles
engine days. Target builders receive only the cutoff-bound lookups `main`,
`price`, `multiplier` and the sizing operation `allocation.target`. Raw market
inputs, commission schedules and account controls stay with the host.
Portfolio owns sizing. The shared scheduler submits plans to the
trading engine, which owns positions, orders and accounting through its components.

Weight replay uses the latest positive settlement published for that contract and trading day
by the engine's settlement cutoff. If a required price is unavailable at that cutoff, replay
reports a settlement gap. Settlement also requires the contract multiplier and the margin
rates visible at that cutoff. Intraday margin uses the rates already visible at the first
replay event of the session. Contracts the engine does not use need no settlement inputs.
Boolean prices are invalid, including at the direct engine and ledger entry points.
Price conflicts are checked for required contracts only. Estimate authorization
still applies to every marked observation.

With `dal.research_inputs`, futures settlement defaults to 18:00 local strategy
time when the execution mode permits an omitted schedule. Explicit settlement
cutoffs take precedence. A later observation cannot move the cutoff. To consume
a research close estimate for a missing or zero settlement, include
`dal.research_settlement: {path: <sidecar>, sha256: <digest>}` with the matching
research manifest and a DAL installation supporting `research_close_context`.
DAL 0.4.16 lacks this feature. Mini uses the admitted value for each required
leg, including held positions. It never calculates a replacement from the close.
Unverified marks fail. Affected instances record the symbol, day, estimate and
evidence in `summary.warnings`. The account tables retain their existing schema.
A later previous-settlement discrepancy belongs to DAL diagnostics and cannot
rewrite a completed day.

For settled rolls with an opening maturity record and a known next session,
a position expiring before that session requires working close orders covering
the outstanding quantity before the opening feed starts, even when the strategy
produces no new targets. Orders pending cancellation do not count. A full order
can still fill partially, so the engine checks the remaining position after
execution against the maturity known at the open. A conflicting later catalog cannot extend that deadline.

Margin is exact per contract, position direction and account class. Each account sets
`margin_class: speculative` (default) or `hedging`. A speculative account reads the
`future-bar` fields `margin_rate_long` and `margin_rate_short`; a hedging account reads
`hedge_margin_rate_long` and `hedge_margin_rate_short`. Every field is a ratio of notional
with its own availability clock. A long leg uses the long rate and a short leg the short
rate when opening, reducing, closing, and revalued at settlement. A missing or not yet
visible field fails the run with an error naming it; the generic `margin_rate` and the
other direction's rate are never substituted. Engine callers that pass an explicit scalar
or per-symbol `margin_rate` apply that value to both directions, and `MarginRates(long,
short)` supplies a pair.

## Order owner contract

The batch account view offers `risk_projection(at, symbols=())` as an immutable,
host-produced view of cash, held legs and requested contract economics. It does not
include outstanding orders or reservations. Each leg preserves booked margin and
separately reports margin valued at the current mark. Directional rates and margin
groups remain explicit. The account identity comes from the batch account binding;
calls without that binding fail. Missing marks for held positions and missing or
unsupported economics fail rather than substituting defaults.

The projection includes an opaque binding generation, source times for the requested
marks, and separate ledger and valuation content identifiers. Its report watermark is
`None` until the host has matched the owner's processed prefix to every delivered
report and booked the associated fills. A prefix entry is the report ID and the SHA-256
digest of RFC 8785 canonical JSON from `report.model_dump(mode="json", exclude_none=False)`;
duplicate deliveries stay in order.
An owner explicitly selecting `coherent_risk = True` must implement all three optional
reconciliation, progress and dispatch guard hooks. The host checks report and fill agreement and enters the owner
guard around actual synchronous gateway submission. Held orders are checked again at
handover, and the checked path refuses linked orders and cancellation of unsent held
orders. Owner wakeups are also rejected on this checked path. The
existing batch snapshot and owners without these hooks remain supported.

The optional internal intraday replay driver uses a restricted port instead of handing a
market source to the owner. At each visible clock it begins the clock, reconciles before
each mark event, then advances the checked session once, reconciles the resulting reports,
submits the collected decisions in order and steps once. It steps the admitted end even
when there are no events, and finishes only the final window. Actual submission time is
passed separately from the order's decision time. A checked owner must confirm the session
identity and receive explicit immutable, account-matched contract terms with aware validity
times, permissions and position limits; missing or incompatible terms refuse the run or
affected order. The owner remains responsible for position and close reservation checks.
For checked sessions the trusted host supplies `checked_session_factory`, which must
construct a new session, and the owner confirms its session identity independently.
The checked Tick driver accepts admitted non-index and mixed futures books using gross
account margin; index-only books retain the qualified larger-side basis. Checked direct
orders still require positive whole lots. Bar replay keeps its existing admission rules.
Tick limit intents may specify a future UTC `deadline` within the same admitted physical
session. The host wakes the owner at that clock even without a market event. At a shared
Tick and deadline, visible fills are reconciled before the owner expires any remainder.
New intents from that Tick group are submitted before the owner step, so admission cannot
assume the expiring order's reservation has already been released.
Deadline wakeups do not call the strategy or add market events; strategy timers remain
unsupported on this path. Checkpoints replay saved deadlines.
Checked Tick permissions use `OPEN`, `CLOSE_TODAY` and `CLOSE_YESTERDAY`; an ambiguous
`CLOSE` is refused. A report conflict or ambiguous send stops that checked session even
if a plugin catches the underlying exception. Each checked direct submission freezes
the requested physical command and actual clock; extra, changed or unreported physical
sends fail the day. Reconciliation must drain the checked report iterator completely.
The checked owner receives a stable session capability with only submit, cancel and
reports; host authorization and clock controls are not forwarded. Report iterators may
not overlap or survive their reconciliation. A refused direct order retains its reason
as a rejected order record and does not reuse its physical identity.

Checked sessions also require an explicit gateway identity and complete window. The
trusted factory declares that identity and exposes the same frozen cost input object
used by the host. Its revision and covered window are included in the account valuation
and are checked throughout the session. Checked costs have known timestamps and fixed,
whole-cent fees with zero proportional rates. Owner discovery validates both the
`direct-quantity` and `tick` batch capabilities before opening the session; the owner
instance must agree with its factory. A factory is trusted to construct the session it
declares.

During a visible event, after reconciliation and its mark update and before advancing
the clock, `IntradayReplayPort.snapshot(at)` returns a frozen account projection and the
day's confirmed, booked fills. It rejects other clock phases and does not expose the
account view or gateway. Confirmed placement, cancellation and rejection reports update
direct order records, including outstanding orders carried into a later day.
Each visible fill includes its execution timestamp and `visible_at`, the first host
reconciliation clock that confirmed and booked it. Repeated reports do not move this
clock. A successful checked day carries its last marks into the next day of the same
session with their original source times; opening new risk requires current-day marks
for the submitted contract and all held contracts. The complete host window must match
the frozen cost window, and checked reports must identify the declared gateway, an
already submitted order, and a clock within the admitted window.
For checked Tick accounts, cash entries and held cost bases retain exact decimal
input values across fills and settlement. The host computes marked margin and PnL
from those values before converting the projection to floats. Cash and PnL conversion
never overstates the exact amount; this does not add a tolerance to risk checks.
Checked projections additionally provide `cash_balance_exact` and each held leg's
`unrealized_pnl_exact` as reduced signed `numerator/denominator` strings with a
positive denominator; zero is `0/1`. These exact facts are included in valuation
revisions and allow consumers to combine amounts before comparing available funds.
The fields are absent (`None`) on the existing non-checked projection path.

`joseph_mini.oms` provides the order owner contract, discovery in the `joseph_oms.owners`
entry-point group, and baseline and extension admission vectors. It depends only on `joseph-api`
among Joseph packages, plus `rfc8785` for canonicalization, and imports no owner plugin or other
`joseph_mini` module. The host-owned `RunClockQueue` orders backtest tick, bar-known-at and timer
events by `(clock, category_rank, source_sequence)`, steps the owner after each clock and never
moves the run clock backwards. A queue created with `watermarked=True` closes a clock only
after `advance_watermark` reaches it or `close_input` ends the input; an exception from an event
or owner step stops the queue. The authoritative protocol, including the run clock and event
queue rules, is `contracts/order-owner-protocol.md` in the public documentation repository.

`TimerReplay` is the opt-in path for host-scheduled timers; existing bar callbacks do not use
it. A `TimerSubscription` is one-shot, periodic from each session open, or relative to the
trading day's open or close. Boundaries come from the admitted trading calendar and a
`TradingSessions` template: breaks such as lunch are skipped by default, a previous-evening
session belongs to the next trading day and is not held after a market closure. Window edges
follow `include_open` and `include_close`. By default a periodic timer skips the open of every
window, including a reopen after a break such as 13:00. It runs on a grid that starts at the
first window open of each session. `once` and `session_relative` timers fire at a window
open. Every kind fires at a window close, including a break start such as 11:30. A skipped
edge records `session endpoint excluded`. The trading
calendar is not checked point-in-time; each record keeps the row's `known_at` as provenance
only. Each invocation is
`(subscription_id, boundary instant)`; it is decided and submitted at most once, also after a
restore from the persisted `ledger`. A decision is validated before it is recorded. Invalid
targets or a cancel naming an unknown subscription record the invocation as `failed`, so a
restore fails again and submits nothing. Timers enter the run clock queue at rank 2, in declaration
order at one instant. A decision's `schedule` adds subscriptions during the replay. Each needs an id
unused in the run, including cancelled and expired ids. Only its boundaries strictly after the
decision's clock fire, so a `once` at or before that clock is invalid. The same decision cannot
cancel it. Requested subscriptions take the source sequence after the initial ones, in request
order, and follow the same input, expiry, scope and overlap rules. The requester's `fired` record
keeps the request (`subscription_record` form); a restore registers it again before draining, so
the ids, sequences and boundaries are identical. An invalid request is a failed decision. A requested
boundary outside the replay window is left to the window that contains it. After `close_input`, the
queue still accepts a timer strictly later than the run clock, but no market event. A declared `InputRequirement` must be met by the completed bar of that
exact symbol and interval once the bucket closes; otherwise the run fails, or skips the
boundary with the reason when `on_missing_input="skip"`. Another contract or an aggregate
never substitutes the required bar, also across a contract roll. Two rows for one symbol,
interval and period end fail the replay; rows are not deduplicated. Each record states the scheduled,
fired, event and visible times, and skips and cancellations state their reason. Two
subscriptions whose targets or `scope` manage one contract at the same instant fail the run.
A subscription's optional `scope` lists further symbols it manages beside its targets. An
optional `resolve(symbol, invocation)` maps a required, target or scope symbol to the contract it
names for the invocation; by default every symbol is a contract. With `target_interval`, each
target also needs its contract's completed bar of that interval at the boundary. A cancel recorded
in a restored `ledger` also applies to boundaries the ledger does not hold. A replay can
therefore run window by window over one ledger.

On the timer path of a batch run, the owner's own timers reuse the existing protocol fields:
a planned child's `deadline` cancels it if still unfilled at that time (`deadline-cancel`), and a
plan's `next_wakeup` asks the execution algorithm again at that time (`trigger="wakeup"`). Both
need an owner declaring `stepping` and `deadline-cancel`; the bundled `mini-reference` owner and
the Bar-only path keep refusing them. A deadline not later than the admission time, or a wake-up
not later than the current time, is refused with that reason; a plan with gap-fill is refused.
The host schedules each pending deadline and wake-up on the run's execution timeline, so the
owner steps exactly once at that time even when no bar arrives then. At one instant, bars known
by then are applied first, then the instant's strategy targets are admitted, then the owner steps
and handles due deadlines (after window end and risk handling) and wake-ups. The owner marks only
bars visible at or before that time, and a child placed at a wake-up never fills at a bar that
opened before it. A deadline carried past the day's end cancels at its time on the next day,
before that day's bars; a carried wake-up runs at the next day's first timeline time, after that
time's bars and targets, in the same owner step. The `actions` table records each `cancel` with reason `deadline` and each
`wakeup` with its time. Pending deadlines and wake-ups are part of the owner checkpoint, so a
restore schedules them again without repeating a cancel.
Vector digests live only in each packaged suite's `digests` field.

Inspect installed owners and verify the packaged vectors; the compatibility check uses a minimal
owner descriptor, so it needs no installed plugin:

```python
from types import SimpleNamespace
from joseph_mini.oms import (
    discover_order_owners,
    load_vector_suite,
    validate_compatibility,
    verify_vector_digests,
)

print("owners:", sorted(discover_order_owners()))
for name in ("baseline", "extensions"):
    suite = load_vector_suite(name)
    verify_vector_digests(suite)
    print(name, len(suite["cases"]))
owner = SimpleNamespace(owner_id="example", features=(), admitted_gateways=("example",))
validate_compatibility(
    owner=owner,
    gateway_id="example",
    algo_id="example",
    algo_features=("single-physical",),
    algo_owner_needs=(),
)
print("compatible")
```

```sh
python -c 'from joseph_mini.oms import load_vector_suite, verify_vector_digests; [verify_vector_digests(load_vector_suite(s)) for s in ("baseline", "extensions")]; print("vector digests verified")'
```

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

## Experimental hard-risk policy

`joseph_mini.experimental.hard_risk` is the reusable home of the experimental hard-risk
contract and its default implementation. `HardRiskPolicy` has three operations:
`admit_targets` sizes an ordered target basket, `admit_opening` evaluates one opening order,
and `review_execution` keeps or cancels a pending order. Inputs are read-only decision
snapshots. Price and fee estimates use the owner-supplied economics interface; repeated
estimates with the same parameters are stable within one decision and never read later state.

```python
from joseph_mini.experimental.hard_risk import (
    DefaultHardRiskPolicy,
    HardRiskPolicy,
    MarginCheckResult,
    SimpleMarginChecker,
)

policy = DefaultHardRiskPolicy()
assert isinstance(policy, HardRiskPolicy)
```

The registered `mini-reference` owner uses that default. Pass `hard_risk=` through the existing
owner composition point to replace it; the host supplies the checked session:

```python
from joseph_mini.oms import open_order_owner

owner = open_order_owner(
    "mini-reference", session=session, hard_risk=DefaultHardRiskPolicy()
)
```

The policy computes decisions without receiving the mutable owner, ledger, execution algorithm,
or gateway session. The owner retains all account, reservation, order, cancellation, stop, and
publication authority. Funded targets trim to affordable whole units.
Without execution-time resizing, an unaffordable pending buy is cancelled in
full with `insufficient cash at execution`. Affordable siblings remain.
Margin, leverage, lot and suspended-basket checks still apply.

When the gateway explicitly supports purchase review, funded buy orders are reviewed
at execution using the actual price, quantity and fee, while other active orders retain
their cash reservations. Older gateways retain the existing close-price review.
The gateway must deliver each reviewed order's terminal report before reviewing the
next purchase. After a partial fill it must cancel the remaining quantity and deliver
the terminal report first; interleaving another purchase review with an unfinished
partial order is not supported. A partial fill whose balance is cancelled or rejected
keeps its confirmed units booked, releases the hold on the unfilled balance and lets
the day continue; the next decision plans the shortfall from actual holdings as a new
order. This holds for every funded execution clock in which a participation cap can
produce a partial fill, namely same-close and next-close fills; the daily next-open
opening-point path refuses a participation cap and so cannot produce one. A partial
target whose terminal report never arrives still stops the day. A terminal report
delivered twice with the same content is idempotent, while a cancel followed by a
reject, or a reject with a different reason, fails the day.

The former `joseph_mini.trading.hard_risk` module and
`joseph_mini.trading.day_engine.SimpleMarginChecker` export are retired. Import
`SimpleMarginChecker` and `MarginCheckResult` from the experimental module instead. Direct
`MiniReferenceOrderOwner` construction now takes `hard_risk=DefaultHardRiskPolicy()` explicitly;
ordinary host composition keeps the `mini-reference` ID and its default policy. Batch-specific
subclasses that use the registered class-compatibility path inherit
`ExperimentalMiniReferenceOrderOwner`; independent owner factories may instead compose the policy
without inheriting the reference implementation.

Promotion out of `experimental` requires a separate change with a demonstrated consumer,
contract and compatibility review, migration evidence, full affected regressions, public-boundary
review, and owner acceptance. It preserves the registered owner ID and documented reason strings
unless a versioned contract explicitly changes them.

## Experimental research analytics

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

### Single-account batch evaluation

Use `joseph_mini.experimental.strategy_evaluation.evaluate_batch(batch)` or
`evaluate_batch_result(result_dir)` for a single account. For funded spot
positions, the ledger closes to cash. Equity also includes marked positions
and outstanding dividends. A payment moves the dividend from receivables
to cash without adding a second return. For example, buying 100 of assets
with 1 in fees from 1,000 leaves cash of 899 and equity of 999.

The evaluator checks trade values and commissions against fills and matches
each dividend payment to an outstanding accrual. Eligible units follow
opening holdings from prior fills and conversions, before same-day fills.
Conversion quantities must match the ratio rounded up or down because
the result omits the rounding direction. The result tables lack a unique
dividend event ID, so identical payments can only be distinguished when
separate accruals are recorded. Position values use the published marks.
Futures results without funded balances retain their settlement checks.

Each sleeve has one opening `INIT`, dated no later than its first daily close.
The evaluator carries it into that close once and requires all later postings to
belong to reported trading dates. It checks opening balances, account totals and
independently recorded fixed allocations; pooled nominal budgets do not prove an
individual opening. Invalid dates and monetary mismatches fail separately. A
zero-opening or transferred sleeve contributes to the portfolio but is excluded
from its own performance report. Original posting dates remain unchanged.

### Equal-weight benchmarks

Use `experimental.analytics.evaluate_equal_weight` on total-return levels
for the frictionless benchmark. Set membership on execution rows only.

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
contract and a visible `future-bar` product at the same cutoff. Dynamic
selectors provide their catalog scopes; an all-fixed strategy may declare a
unique `catalog_products` tuple of catalog IDs, or use its `products` tuple
when those IDs already match the catalog. Catalog scopes select data only;
they do not assert product identity. The run records the catalog receipt.
Missing, expired, conflicting or late evidence fails without inferring product
identity from a contract name.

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

### Daily ETFs at the next close

Use a registered daily provider with a local catalog check
(`validate_daily_universe`) and a trading calendar. For daily ETFs, set
`trading_gateway.params.commission_bp` on `NaiveBarGateway` for a fixed
per-side rate. Use 0 for zero commission. Without a fixed rate, declare a
DAL execution-costs source. Futures still require their contract terms.
Declare the ETFs
in the universe and a separate whole-share account per daily strategy. A calendar strategy with
`clock = "spot-bar"` and `decision_timing = "next_close"` supplies
long-only weights totaling at most one each session. It may declare warmup sessions
and a lookback window; its daily bar demands must cover every admitted symbol for
each warmup and replay session. All symbols must have the same daily close time.
Use `EqualNotional`, the reference owner, immediate execution and
`NaiveBarGateway` with explicit participation in (0, 1] for next-close execution.

Daily execution requires the provider to supply an explicit `asset_type` of `ETF` for
trading targets. An explicitly identified `INDEX` can be declared as a read-only auxiliary
signal; it cannot be traded, and contradictory tradability or asset identity is rejected.
Missing asset identity is rejected rather than inferred from a symbol.

Complete raw daily OHLC values are passed through to the execution bar; close-only inputs retain their point-bar compatibility representation. Partial or inconsistent OHLC is rejected. A daily close timestamp does not establish an opening time, so the point timestamp remains unchanged.

Each daily bar and its fields must arrive by the close. Missing sessions fail validation.
After successful admission, Batch counts absent daily security observations once per
run across instances by source, capability, symbol, time and granularity. A missing
daily bar suppresses reviews that need its window. With daily next-open execution,
a valid close-only observation still supplies a settlement mark. Its absent opening
point produces no execution event, and the gateway retains control of pending orders.
Neither pre-listing dates nor declared suspensions spend the gap allowance.

The first ten unique gaps emit warnings on stderr. The eleventh stops replay.
Runs with gaps print a final count and first gap even on failure. Successful runs
also record `runtime_data_gap` in each affected instance summary. Missing required
settlement prices for holdings or pending orders, missing session clocks, unsafe
corporate actions, malformed inputs and admission errors still stop the run.
No gap policy changes the preflight, sourcing or cache rules.

ETF weight reviews set targets at the decision close; the unified funded execution path sizes the
basket from marked equity and visible prices at that same close. For both the warmup review and trading sessions,
`daily_securities.plan_security_day` builds the funded plan from normalized rows, targets,
positions and the strategy time zone. The daily scheduler submits that plan through the
same engine path as other weight strategies. Shared decision and snapshot records live in
`weight_types`. The decision records the review close
in `trading_date`, `timestamp` and `execution_date`; the order is materialized and submitted
there with the same `as_of` and `submitted_at`. The configured `same_close` or `next_close`
gateway then fills at that close or the following trading session's close. The command carries
no fill-policy field. Composed result metadata records `decision_timing` and `look_ahead_sensitive` as null;
legacy daily ETF strategies retain their declared timing metadata. `same_close` fills can introduce look-ahead risk. A review at the last warmup close can establish opening holdings
before the first configured session. Its decision, sizing, orders, fills and ledger entries retain
their actual warmup dates in the execution tables; daily and position rows remain within the
configured window. Opening fees contribute to `total_fees` once and are not charged again to the
first window day. Execution-cost admission includes these actual pre-window review dates.
Direct `DailySecurity` strategies with `next_close` are unsupported and rejected
before replay. The owner reserves cash including estimated fees.
Admission trims each target to affordable whole units. At execution the daily
cash policy above determines whether an unaffordable target buy is reduced or
cancelled in full. Suspended or non-tradable members still skip the whole basket.
A fresh decision uses actual holdings. Suspended sessions have no
capacity. Fills debit or credit trade value and debit the reported fee once.
The ledger shows cash, daily equity includes marked shares, and account
availability excludes open buy reservations. There is no futures margin or
daily variation payment. Remaining shares stay in the account at window end and are identified by
the instance summary's `window_end_open_positions` warning.
For raw bars a strategy can declare dated `security_events` keyed by (date, symbol).
An explicit suspension carries the prior mark with zero execution volume.
Dividend accrual multiplies eligible units and per-unit cash using their decimal values.
The amount must survive conversion to the payment field without changing its decimal value.
Distributions enter equity on the ex-date and become spendable at the replay's
settlement timestamp on the payment date. If payment falls between replay
sessions, the cash becomes spendable at the first event of the next session.
These timestamps do not establish the actual payment time.
Conversions adjust shares before trading and invalidate pending order quantities.
The ranking series uses the close times the split ratio divided by the prior
close less any distribution as its daily growth factor. A switch uses only cash already received when orders
are admitted: proceeds from a sale can fund a purchase only after a later decision.
Unsold shares remain in the account and cannot fund purchases.
For strategies with `hold_between_reviews`, a small purchase on the day
another holding sells can leave the switch incomplete. At the next decision
the strategy can use the proceeds to buy more. A cancelled purchase leaves
that opportunity open. A subsequent buy fill restores the usual holding
rule, as does reaching the target. A zero weight still requests an exit.

In manifest mode, daily securities use independently pinned `spot-bar`,
`trading-calendar`, `corporate-action`, and `security-status` evidence. Status
supplies listing and tradability; corporate-action rows supply distributions and
conversions. A missing role or incomplete evidence fails admission. When timely,
complete status evidence shows a security is unlisted throughout the planned
warm-up and replay, its declaration remains in the universe and its pre-listing
price cells are excluded; an independent benchmark account can remain in cash.
A security listing during the window accumulates visible price history from its
first available listed session. Missing or late status, a missing listed price, and a trading
halt are not evidence of a pre-listing period. This route still requires aligned
price observations for each session across the declared universe; an entirely
unlisted universe cannot supply the session close. In manifest mode the built-in
composed host uses the eligibility grid internally; custom strategy eligibility
callbacks receive no dated listings or halts, while the executor still filters
and checks the declared price demands. Legacy non-manifest configurations retain
their existing corporate-action path.

### Composed daily decisions

Set `decision_path: composed` with `mode: event`, a `timezone` and the explicit
universe list; `hybrid` is not implemented yet. The same configuration model and
loader apply, and every composed field is rejected on the ordinary path. One
account with a positive integer `lot_size` and one portfolio serve one strategy;
several strategies on one portfolio or account are not implemented. Each role
names its class from the installed Alpha registries and passes `params` to its
constructor. A fully qualified class path must match the registered factory's
module and name, for example `joseph_alpha.components.Momentum` or
`joseph_alpha.signals.ReturnScore`; it never imports an arbitrary configured path.
Existing short registry names remain supported for compatibility; prefer full
paths for new configurations as short names are phased out. The gateway path
`joseph_trading_gw_bar.BarGateway` binds to the existing `NaiveBarGateway`
registration while the declared path is preserved in configuration. The host adds
the strategy's source and clock bindings described below. The installed Alpha must provide the composed roles,
otherwise the run names the missing class before any data loads.

- `factors`: declare `inputs: [adj_close]` for the adjusted close used by the
  factor. Omitting `inputs` preserves the legacy adjusted-close binding; empty or
  unsupported inputs are rejected before data access. Execution and valuation use
  raw `close`. Optionally narrow `instruments` and, when the constructor accepts it, a
`lookback`. Optional `subscriptions` are `{event: bar, instruments, interval: 1d}`
inside those instruments.
- `signal_generators`: pass exactly one declared factor through to `factors`.
Factor and signal subscriptions may be omitted when their daily input is implied.
- `strategies`: consume one signal inside their `instruments`, or no signal only when
the registered strategy declares `accepts_no_signal = True`, and declare
`schedule: {at: trading_day_close, every_trading_days: N}` or
`schedule: {at: month_last_close}`. Both accept `once_when_ready: true`. The existing clock subscription
`{event: clock, schedule: session_close, every_sessions: N}` remains supported;
declaring both forms is an error. A constructor parameter `factor` or
`rebalance_interval` receives the signal's factor (or `None`) and the clock interval; an
explicit value must agree.
- `portfolios`: `params` reach the constructor unchanged, so gross exposure stays
with the portfolio. A portfolio that names a risk factor must reference a declared
factor; its only subscription is `{event: snapshot}`.

For monthly returns, set `sampling: month_end` on the factor. A 12-month
lookback needs 13 month-end closes. The admitted calendar determines the
warm-up and must include a session in the following month to confirm a month-end.
The final session does not trigger a new order.

For a read-only comparison, include the instrument in the data universe and
in the factor and signal scopes. List only tradable instruments in the strategy's
`instruments`. Declare `auxiliary_signals: {score: [SYMBOL]}` on that strategy.
Its registered class must declare the same `auxiliary_instruments`. A missing
required observation prevents publication. The comparison grants no trading rights.

Omitted component `instruments` inherit the ordered declared universe; an explicit
empty list is invalid and an explicit subset narrows the scope. Signal-free roles
receive the review timestamp and the ordered eligible members without synthesizing
a score. Independent portfolio risk factors are still evaluated.

The clock starts at the last warm-up session: the host asks for one more warm-up
session than the largest factor `lookback`, and that close plus the `lookback`
before it form the first review. Further reviews fall every `N` sessions on the
calendar. The final session has no next execution boundary and never reviews. After
planning, `review_days` lists the review closes and `needs_review` answers from it;
the daily executor runs `decide` at such a close and immediately submits the resulting order
intent. The gateway's `same_close` or `next_close` policy controls when it fills.

The decisions table records the review close in `trading_date`, `timestamp` and
`execution_date`. A suspended basket retains its decision
and lists the affected instruments in the payload under `skipped_suspended`.
No orders or sizing requests are generated for that basket. The sizing table
links actual requests to each decision by ID and records both dates. The daily
table includes cash, receivables, position value and corporate actions when
available. Regenerate older outputs before reading them with this schema. When a completed result
declares account ownership, account-day keys must be unique and agree with
recorded ownership and instance dates. Total-account days require every account
detail; a static daily-security account with one strategy requires every instance
day. Shared accounts with asynchronous settlement may omit days that cannot be
aggregated, and the reader cannot prove their completeness from these files alone.
Older results without an account-detail contract remain readable.

Each review close that runs the roles does so once, except the closes a
`once_when_ready` clock skips after it has fired (see below): every factor column
is computed over the last
`lookback + 1` visible adjusted closes (`adj_close`, produced by the daily
executor) of its instruments. A row without a usable required adjusted close
prevents publication and records the reason in `missing_reviews`; the previous
snapshot and one-time trigger remain intact. A column with an insufficient
visible window may wait while other ready columns proceed; the raw close is for
execution only and is never a fallback. The generator receives the values with the
factor ID as source, the strategy publishes one snapshot for its declared
instruments (ties break by that order) and the portfolio composes every retained
snapshot with the risk values. Weights are the portfolio's signed weights,
unchanged. The host hands the daily executor retired holdings first at zero and
then the ranked targets, or `None` when there is no plan: `None` keeps the previous
plan, while an empty list is an explicit selection that retires every holding. The
executor sizes the batch and exits every holding outside it. Every review that
runs the roles appends one `trace` entry with the boundary, as-of time, factor
values and missing reasons, signal, snapshots, portfolio targets and the returned
targets (or `None`).

A clock with `once_when_ready: true` publishes at most one plan. Each review runs
the role chain; an empty strategy snapshot publishes no plan and keeps the trigger,
and the first snapshot that selects anything fires. Later review closes run no
role, publish nothing and append no trace while holdings, corporate actions and
valuation continue; the executor reads the trace only for a review that appended
one and checks its boundary.

The daily bar demands cover the whole configured pool, single-instrument
strategies included, for every warm-up and replay session. Before planning, the
executor uses the provider's listing dates and suspended cells to remove cells
from that raw grid. The built-in composed host receives this grid privately through
`bind_daily_eligibility`; listing dates also restrict the ordered members passed to
the strategy. Manifest-mode custom callbacks do not receive the dated grid. This route accepts a static declared universe only. Dynamic membership
exit is not implemented: it requires authoritative, time-effective membership
evidence and independent reconciliation of existing positions; a halt or missing
quote does not establish an exit. Plugin modules exporting `SIGNAL_GENERATORS` or
`PORTFOLIOS` load only on the composed path; an ordinary plugin that also exports
them still loads by its ordinary roles.

### Daily futures at the next close

A weight strategy can declare `decision_timing = "next_close"` for fixed contracts or selectors.
It declares its native data demands, and common pre-flight admits them before replay. Native
commodity strategies use the admitted daily observation time and calendar for their decisions;
they do not require a separate decision-clock source. Use whole lots, `NaiveBarGateway`, and
explicit participation in (0, 1]. Execution uses each physical contract's admitted `future-bar`
row; no independent opening observation is needed.

For one fixed physical contract you can explicitly confirm the close after the
physical session ends. Supply `close_confirmation_cutoffs` as a date-to-instant
map covering every replay session, for example
`{"2025-01-02": "2025-01-02T17:00:00+08:00"}` for a one-day replay.
Use the same instant for the daily source timestamp, settlement and decision.
If supplied, `decision_cutoffs` must match the entire confirmation map and
`post_close_time` must match each confirmation in the strategy timezone.
Separate `session_close` and `settlement_cutoffs` are unsupported here. A prior
session's order can use the next session's published close. The fill timestamp
is the time of modeled confirmation. The observation retains the physical
close and source timestamp. No order decided at confirmation can use that
day's close. The bar and execution fields must be visible at confirmation,
which must follow physical close on the same trading date. Without this map
the physical close remains the cutoff.

In fixed-contract daily `next_close` replay, cached and in-memory `future-bar`
rows may carry `field_known_at` alone or alongside matching `availability`
clocks. Mini checks the admitted day, physical `symbol` and corresponding
`product` even when `subject` is absent. If present, `subject` must equal
`symbol`. Any explicit subject clock must be timezone-aware and visible at
arrival. Mini omits this redundant key from the decision view after
validation and keeps the source row intact. Product and selector views
retain their existing product identity checks.

For in-process fixed daily replay set `dal.memory_future_bars: true` and set
`cache: false` on the `future-bar` provider alone. Use separate cacheable
trading calendar, contract catalog and execution terms sources. Mini admits
these reference inputs separately in temporary storage under their regular
revision rules. The market rows and result tables stay in memory. Use
`run_batch(config, base_dir=...)` without an output directory. This path
does not support cache preparation, bundles, pinned revisions, selectors or
a cache directory. The provider must supply an exact physical symbol and day
per event. Mini merges the in-memory provider's `field_known_at` with
`availability` for strategy views, execution and settlement. When both maps
name the same field, their timezone-aware instants must agree. With field
clocks supplied, cover all OHLC fields, volume, open interest and settlement.
An unavailable execution or settlement field stops the replay. Keep origin
and availability assumptions with the input receipt.

A selector-based snapshot strategy supplies its selector-to-contract mappings through
`selection_evidence(as_of, view)` after publishing. The hook receives the same decision view;
Mini checks selector identity, declared product, and physical contract shape before ordering.
Missing or inconsistent target or held mappings stop the replay. The strategy owns selection;
Mini does not rerank its contracts. Snapshots and their contributions remain unchanged. A
strategy may return no update on a session or publish an empty snapshot to exit holdings.

For an admitted daily bar, an optional timezone-aware `extra.visibility_assumption` sets when
its close becomes available to a decision; it must not precede the actual close timestamp.

A decision at the end of a bar is eligible only at the next trading session's
close. The gateway uses that close and the session volume times participation,
rounded down to lots. A zero volume or an optional bar `extra` flag
(`tradable: false` or `suspended: true`) gives zero capacity. Optional positive
`extra.limit_up` and `extra.limit_down` constrain buys and sells respectively.
Unfilled balances cancel at the attempted close. Settlement uses the admitted
contract settlement price. At window end pending orders cancel and remaining
positions stay in the results without a forced liquidation; the instance summary identifies them
in its `window_end_open_positions` warning.

### Daily futures at the next open

With versioned execution terms, use a `future-bar` decision clock, an
integer-lot account and explicit timezone-aware `session_close`,
`settlement_cutoffs` and `decision_cutoffs` for each trading day. Settlement
must follow the close and precede or coincide with the decision. Supply
`trading_sessions` for the instrument's physical opening time. The admitted
settlement price and its publication time are separate from the closing mark.

Use `NaiveBarGateway` with `fill_timing: next_open` and participation in (0, 1].
Leave `bar_class` unset. Batch admits the opening inputs and asks gateway Core
to resolve a daily stream with an independent open observation. Core maps this
to the Bar adapter's `opening_point` and checks effective capacity support.
Use separate runs for incompatible opening bindings. An opening observation
grants no Tick subscription. Resend the complete corrected batch after a failed
feed preflight or terminate the session.
The selected order owner must also admit the gateway. Both gateway core and
the Bar plugin must support this class. Version 0.1.7 lacks this capability.
Older installations fail before submission without an unclassified fallback.

An admitted opening event has `execution_point="open"`, `open_time=timestamp`,
a separate positive `opening_capacity` in lots and zero volume. The closing
mark is a valuation with no opening capacity. The gateway shares the floored
participation budget across commands for each contract opening, prices fills
and charges fees. A daily bar's volume never establishes that budget. Inspect
`effective_gateway_params` in the run record to verify the binding.

An optional weight strategy method
`decide_after_settlement(as_of, view, account)` returns one finite
`(product, weight)` pair for every declared product. It receives a single
immutable account across products before new orders. Inspect `positions`,
`pending_orders` (quantity minus filled quantity is outstanding), that day's
`fills`, `occupied_margin`, `frozen_margin`, `available_funds` and `net_equity`.
Available funds include the risk reservation for pending fees, slippage and
potential losses. An unconfirmed cancellation retains its remaining reservation.
Portfolio nets contributions per physical contract within the instance and
decision. It uses the funded subaccount's settled equity, visible price and
multiplier as exact decimal ratios, truncating toward zero once even for
repeated weights. The order owner handles actual and pending positions and
risk admission. Other execution modes retain their sizing policies.
Admission uses visible next-session terms. A session with frozen costs must
use its own day's records exclusively and cannot combine the two modes.
For multiple selectors each contract retains its own selection receipt.
The host records decisions automatically unless the callback appends its own
records. Custom records must match the product, weight, trading date, local
decision timestamp and `YYYY-MM-DD#i` identifier, where `i` is the zero-based
planned product index. Rearranging the returned weights does not renumber orders.
After the opening reports and settlement, a previous contract needs next-session
terms only if still targeted, held or covered by an unfinished order. Cancelling
a remainder without confirmation does not remove that obligation.
The following session's terms must already be visible when admitting an order.
A later price gap does not resize an admitted order.
The last day settles and reports remaining positions without requesting a new
target. Timers and strategy-provided selection evidence are unsupported with
this feedback method.

#### Legacy daily observations

A weight strategy with `next_open` can use native daily bars keyed by trading date
and physical contract. Its declared clock may use any source identifier; Mini uses the
admitted event's daily granularity to select the daily-bar adapter. Their fields
become visible at the supplied bar end. For mainland Chinese futures, the
exchange must match the contract prefix and the close must fall on the
declared trading date in Asia/Shanghai. CFFEX bars must also start on that
date. Commodity night sessions may start on an earlier date. The provider
is responsible for supplying the correct session schedule. The same Batch requires an independently
admitted `futures_open` observation for every replay day and executable physical contract.
The observation contains `day`, `subject`, `symbol`, `timestamp`, `known_at`,
`session_open`, `tradable`, `price`, and `capacity`; times are UTC and the
opening timestamp and session boundary must match the explicitly supplied daily
bar start. Settled next-open replay accepts ISO dates and UTC timestamps or the
corresponding typed date and UTC datetime values returned by DAL.
Tradability and positive opening capacity must be known at that time.
The daily high, low, close, and total volume never supply opening liquidity.

Declare one physical contract or one registered Universe selector as
`primary_instrument`, one product, and an integer-lot account. A selector resolves
from the previous session's admitted catalog and observations at the decision
clock. The strategy still declares its own physical daily signal-clock cells through
`demands`; a selector is not a physical daily-bar cell. The strategy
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
`dal.sources.daily-signal: [fixture]`, `dal.sources.futures_open: [fixture]`,
`strategies[].accounts: [simulation]`, and
`trading_gateway: {klass: NaiveBarGateway, params: {participation: 1.0}}` alongside the
usual calendar, `future-bar` and execution-cost sources. The names are plugin
examples, not ready-to-use market data. At the final settlement, an open
position requires an eligible closing observation; this opening-only path fails
closed instead of fabricating a closing fill.

A daily selector strategy may opt into history with `selection_history = True` and
set `lookback_sessions` to the number of return segments. Its `demands()` must
include exactly one physical daily clock cell for each warm-up and replay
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

### Notebook batch results

For a notebook kernel with the optional Rich, pandas, matplotlib and exchange-calendars packages,
use the installed Batch command and validate its results before plotting:

```python
from joseph_mini import notebook as batch
from joseph_mini.experimental.performance import performance

config = batch.load("batch.yaml", revisions_root="path-to-frozen-inputs")
batch.show_config(config)
run = batch.run(config)  # use progress=False to hide progress
results = batch.read_results(run, calendar="XSHG")
report = performance(results)
display(report.net, report.summary, report.annual_returns)
report.plot(strategies=["strategy"])
```

When supplied, the frozen input root contains a directory for each configured data capability and
an independent `expected/<capability>.json` file, outside the revision and not an alias of its
receipt. Without it, the existing configuration is used.
During a notebook run, progress shows the current stage and completed sessions when known.
Set `progress=False` to disable it; CI runs stay quiet. The CLI shows progress on interactive
terminals and accepts `--no-progress` to turn it off. Only a successful run shows completion.
Batch output and diagnostic logs remain in a private local directory; `run.output` identifies the
published results for independent checks. The command must be installed in the notebook kernel's
Python environment.

### Daily research in memory

Use trusted configuration and plugins only. For in-process runs, declare both
`spot-bar` and `trading-calendar` under `dal.sources` and configure both
registrations under `dal.providers` with the same exchange calendar.
Move the old `dal.memory.providers` mapping directly to `dal.providers`.
Each provider receives its own settings. DAL resolves `cache` from the provider
entry, then the provider’s `cache_default`, then true. An uncached source cannot
use pinned revisions, expected records, corporate-action verification or
contract authority. Tiingo and its exchange calendar default to uncached.
Daily bars require an explicit symbol mapping. The installed DAL must support
memory admission. With the Tiingo memory extra, supply `JOSEPH_TIINGO_TOKEN`
privately. Use `notebook.run(config)` and pass its return value directly to
`notebook.read_results`. An uncached batch cannot use a cache directory, mix with cached sources or publish to an output directory. Execution costs require a published revision. Keep notebook outputs private and unsaved.

Bind momentum to `adj_close` for the vendor's adjusted series. Fills use
raw prices. The Tiingo adapter assumes session-close visibility and credits
dividends on the ex-date. These assumptions do not establish historical
receipt or actual payment times. Splits in traded symbols stop this run.

### Versioned futures inputs in Batch

The locked dependency set selects DAL's versioned registry (joseph-dal on
`main` at `090ee0dc69d6dd922bdbe6b66b17d9f9bd0f71eb`; `futures_v2` is removed).
Pin the original environment and configuration together for historical replay.
The candidate rejects legacy futures observations and cost rows before acquisition.
A local replay bundle uses an independently supplied SHA-256 of the file bytes.

```yaml
dal:
  sources:
    spot-bar: [prices]
  manifest:
    path: frozen.json
    sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
```

Use a verified digest in place of the example. The reference excludes
`revisions`, `expected_records` and `replay_manifests`; combining it with any
of those fields fails configuration validation before data access.

For a research input bundle, optionally declare `dal.research_inputs` with nonempty
`source`, `reason`, and `scope`, plus `manifest_sha256` equal to the configured
`dal.manifest.sha256`. This declaration marks the run as low quality: preparation
reports and each execution summary include a `research_inputs_low_quality` warning
with the declaration and bundle digest. The digest binds the warning to that input
bundle; changing bundles requires a matching declaration. Research clock assumptions
are applied as described below and do not establish historical availability or relax
input validation. Omit the declaration for ordinary fixed inputs.

For an explicitly bound research bundle only, `dal.research_futures_catalog: true`
opts into research catalog membership admission. It requires `dal.manifest` and a
matching `dal.research_inputs` declaration, plus a DAL version supporting research
catalog cutoffs and member proofs. The default is `false` and retains strict catalog
admission. Each execution session needs its own timezone-aware decision clock; a
missing clock fails preparation instead of borrowing another session's clock. In
Asia/Shanghai, a missing warmup clock assumes 18:00 on that warmup session; an
earlier explicit warmup cutoff takes precedence. During selector preparation, market input coverage includes admitted prior
contracts that may still be held after a roll. Research membership is validated through
member proofs and does not establish historical availability; the low-quality warning
remains attached to the run.

For settled daily next-open execution, the decision can require the next
session's effective margin terms for newly planned contracts and actual
remaining obligations. Before the next catalog is published, an adjacent
verified research receipt can prove the same contract only within its
explicit listing interval. At the open, Batch checks actual positions and
outstanding orders again. Both preparation and execution report late fee
assumptions with their source clocks. No late price or settlement is admitted
on the basis of a fee assumption.

Keep the existing calendar, strategy clock and minute
sources. Configure these entries under `dal.sources` for a futures weight
strategy with one fixed physical contract such as `CFFEX.IF2502` per instance.

- `future-bar` v2 supplies daily prices and settlement for the physical contract.
- `future-contract-catalog` v2 supplies session membership, multiplier and tick size.
- `execution-terms` v1 supplies fees and directional margins for the account's
  speculative or hedging class. These are trading inputs. Price reads alone
  do not request them. Securities retain their existing commission or
  `execution-costs` inputs.

For fixed single-contract daily weight execution at `next_close`, Batch checks for
an `execution-terms` source after calendar planning and before requesting daily
bars. A missing source fails execution-cost admission. Preparation retains the
completed calendar evidence and leaves unattempted stages unresolved.

For next-open execution, every requested member must have a complete bar by the
first admitted decision of the session. A later bar cannot replace that input.
Contracts may open at different times. Preparation checks terms at the first
admitted decision clock for each session.
For intraday `next_open`, every session after the first can receive a pending
order from the previous session. The session's fees and margins must also be
available by the first physical execution bar's open, derived from its timestamp
and admitted interval. For a five-minute bar ending at 09:35, inputs known at
09:30 qualify and inputs known at 09:32 fail. Missing opening evidence fails
preparation. Execution applies the same cutoff even when the gateway reports
the fill at bar close. Intraday `next_open` requires a timezone-aware `timestamp`.
When supplied, `bar_timestamp` must identify the same instant. Delayed bars
are unsupported because their arrival time cannot establish the market open.
Missing or late required fields fail
without falling back to older daily fields or futures `execution-costs`.

Direct-quantity futures strategies using these terms declare a fixed
`primary_instrument`, the venue `timezone` and `execution_cutoff(day)`. The
callback supplies the earliest possible execution time for the session as
a timezone-aware datetime. Terms must already be visible at that instant.
A market-only direct strategy without execution inputs cannot price orders.

The supported intraday weight path covers `same_close` and `next_open`.
Daily open execution needs a separate open-time visibility check because the
daily decision row can arrive after the fill. Daily futures clocks and composite strategies remain outside this opt-in.
A single selector instrument such as `CFFEX.IF%1` or `CFFEX.IF*1` with an
activated Universe filter is also supported.

#### Manifest bundles and snapshot roles

`dal.manifest` references one local JSON bundle of fixed roles keyed by
canonical capability ID, authenticated by the independently configured
`sha256` of its file bytes. When Batch loads a YAML or JSON configuration file,
it resolves a relative `dal.manifest.path` from that file's directory and uses
the resolved path for validation and admission. Each role holds either snapshot `root`/`pin`/`scope`
or receipt `revisions` references (`root`, `revision_id`, `content_digest` and
`scope`), never both. Build and write bundles with DAL's manifest helpers; Batch
never rewrites or trusts a bundle's own digest claims.

Switching between a direct provider and a snapshot provider is a YAML-only
change to `dal.sources` and `dal.providers` (plus `dal.manifest`). Add
`joseph_dal_lake` to `plugins` and point each snapshot role's single provider
ID at a file-only snapshot factory with matching `root` and `pin` settings:

```yaml
dal:
  sources:
    future-contract-catalog: [lake_future_contract_catalog]
    execution-terms: [lake_execution_terms]
    future-bar: [lake_future_bar]
  providers:
    lake_future_contract_catalog: {root: /data/catalog, pin: <catalog-digest>}
    lake_execution_terms: {root: /data/terms, pin: <terms-digest>}
    lake_future_bar: {root: /data/bars, pin: <bar-digest>}
  manifest:
    path: /data/bundle.json
    sha256: <64-hex-bundle-digest>
```

Every demanded capability must have a role in the bundle and every role must
have exactly one provider in `dal.sources`. Batch passes `manifest`,
`instrument_kind` and session/cutoff context through generic DAL admission with
`read_policy` `strict_local`, retaining all configured role sources even when a
request demands one capability. DAL independently verifies file digests, role
pins and role scope, and refuses demands outside role scope. Mini never narrows
requests by provider name or storage type. The removed `lake_snapshots` key is
not accepted and fails extra-field configuration validation.

Leave `dal.cache_dir` unset for a bundle containing a fixed archive role.
Batch verifies the bundle with DAL before omitting the default cache for
that bundle. DAL rejects an explicitly configured cache for it.
Other bundles use Batch's normal cache settings.

For catalog and terms, Batch submits catalog product cells and day-only terms
cells in one group with `catalog_products` and no explicit contract binding, so
DAL verifies storage scope and binds or projects contracts itself. For a
selector, Batch admits the T-1 catalog and required T-1 physical `future-bar`
inputs at each session's cutoff and calls DAL's filter resolution entry. It
never requests `contract-observation` in this path. `NormalNull` adds no
selected-contract demand; `DataError` fails without substitution. A
maturity-only selector requests no daily-bar input when its filter needs none.

`--prepare-only` uses the same admission and account parameters as a normal run.
Within one preparation, each weight strategy reuses its own admitted execution-terms
clock for selector preparation. The earliest nonempty clock for each account and
day coordinates selection. Each leg still needs its own opening evidence when
an overnight order or position can trade. Direct strategies retain their own
execution cutoff.
Fixed contracts explicitly enumerate whole-window physical minute-bar and
daily-bar cells plus terms; selector preparation admits T-1 catalog and T-1
physical daily bars and resolves selection per day. `session_days` covers warmup
and formal sessions and the first selection day uses its true preceding trading
session. Product-level bar admission also needs the configured contract catalog
source, including when bar revisions are pinned; the catalog determines the
physical contracts covered by the product. Daily product clock admission checks
each session against its own explicit `decision_cutoffs` entry, including warmup
sessions. For a shared futures host deciding after settlement for the next
open, each product clock slot requires one visible daily bar per active
contract in that day's admitted catalog. The decision view retains all those
rows. On each non-final session, the host publishes once per subscribed
strategy at the configured decision cutoff, even if no new bar arrives then.
When settlement and the decision coincide, settlement and the account
deficit check run first. A failed settlement prevents publication. The bars
retain their original timestamps and field visibility limits.
If no strategy updates its snapshot, existing positions and working orders
remain subject to normal execution and risk rules. A zero portfolio target
can close a position. The host verifies new selection evidence and checks
the combined book before submitting orders. If a new contract changes the
collateral basis and causes a deficit, the batch fails before any new order
is submitted. This check does not repeat settlement or strategy publication.
The daily report keeps the collateral basis in effect at settlement.
Before publication, the account refreshes outstanding opening orders using
the visible next-session rates. An order awaiting cancellation keeps its
previous reserve until the terminal report. The final session reports any
positions left open without requesting another selector mapping.
Duplicate, unlisted and missing contracts fail verification. Minute clocks
and clocks without a daily catalog binding retain the single-row rule.
With `dal.research_inputs` and the Asia/Shanghai timezone, a missing
warmup cutoff uses 18:00 on the warmup date; later explicit cutoffs are capped at
18:00 for that day's product-bar admission. Earlier explicit cutoffs are preserved,
and formal sessions still require explicit decision cutoffs. Selector warmup uses
the same Shanghai limit. Formal decision receipts retain their explicit times.
This limit leaves physical session windows and settlement cutoffs unchanged.
These research clock assumptions are recorded in admission provenance. The machine-readable JSON report gives
per-capability cell counts under `capabilities`. Completed stages report `completed`; incomplete upstream or
dependent required stages report `partial`, `failed` or `unresolved` with a
non-zero CLI exit and no fallback provider or script bypass.

For domestic futures under `dal.research_inputs`, selector and fixed-composite
catalogs and daily observations from the prior session are limited to 18:00 Asia/Shanghai on that
session, or an earlier decision cutoff. The observation cutoff is retained
separately; the original selector receipt and snapshot share the selection cutoff.
When research inputs include execution terms with late observed clocks, available
fee and margin values may be used under an explicit historical availability
assumption. The run records a warning with the original clock; contract identity,
effective dates, required values, and ordinary strict execution remain checked.
For research daily next-open replay, an explicit settlement cutoff after the
physical close can confirm a daily row at that later cutoff; the row is not
available at the physical close or used as an opening-capacity observation.
A selected contract without an existing position or pending order is verified at
its decision time; a carried position or pending order still requires its own
admitted opening observation and contract evidence at that opening. Physical
close and later publication remain separate, including when publication and
settlement share a timestamp; the observation is processed before settlement.
For this settled daily selector path, prepare-only checks selection, execution
terms and daily coverage, and conservatively checks opening observations and
opening-time membership for prior formal selections through their expiry. Such
potential carry does not establish an actual position or pending order. Explicit
`prepare_coverage` contracts also require opening observations because they may
represent obligations outside the replay state. The run checks opening evidence for actual carried positions and unfinished orders on
each day before consuming an opening point. A newly selected leg with no prior
obligation is checked at the decision time.

### BREAKING / migration (V2-only futures)

Futures execution and selection are V2-only in Batch. The following keys and
inputs are removed and fail configuration or admission before data access:

- `dal.futures_v2` and `dal.lake_snapshots` are no longer accepted.
- Futures `execution-costs` without `execution-terms` is rejected; migrate
  futures rate and directional margin (speculative and hedging classes) to
  `execution-terms`. Securities keep their existing `execution-costs` or
  `commission_bp` settings.
- `contract-observation` is retired for selector selection; selector admission
  reads the T-1 `future-contract-catalog` and T-1 physical `future-bar` daily
  rows. `future-bar` fixtures must use the v2 row schema.

Replacements: configure `execution-terms` for futures fees and directional
margin, use `dal.manifest` (`path` and `sha256` of the bundle file) for fixed
replay instead of legacy snapshot pins or per-capability pins, and build row
providers or local fixtures against DAL's `default_registry()` v2 fields rather
than hand-written schema-1 rows. Replay historical runs only with the original
lock SHA and the original YAML. Consumers tracking `main` must refresh their DAL
and Mini locks together so both dependencies resolve matching commits.

### Daily securities with a fixed manifest

If Lake preparation fails during securities admission, check the fixed manifest
digest, role coverage and provider bindings. A failure before planning can leave
both the planned requests and reported gap cells empty. This does not establish
that the library lacks any data.

Configure independent `spot-bar`, `trading-calendar`, `security-status` and
`corporate-action` sources. Omit the legacy `corporate_actions` setting.
DAL verifies each role. Supply status for every symbol and session including
warm-up and pre-listing days. Status and effective events must be visible by
the session close. A suspended security uses the prior mark and cannot trade.
Use raw prices. Events are located by publication day, applied on the effective
date and paid once on the payment date. Conversions require an explicit
boolean `round_up` value.

For the composed daily next-open simulation, omit `participation` to select
opening-point execution with a gateway plugin that advertises this capability.
Older gateway versions must be upgraded to use this mode.

Execution uses the configured same-day session opening and raw daily open.
The opening price and daily tradability are simulation assumptions, not
point-in-time evidence. Gateway purchase review is required, and fills are not
limited by daily volume. A split during suspension is rejected.

Example configuration:

```yaml
trading_gateway:
  klass: NaiveBarGateway
  params:
    bar_class: daily
    fill_timing: next_open
trading_sessions:
  timezone: America/New_York
  windows:
    - start: '09:30'
      end: '16:00'
```

See [independent daily factor research and comparison](RESEARCH.md) for
admitted input windows, frozen predictions and paired loss reports, and
[spot inputs for futures timers](TIMERS.md) for intraday visibility.

### Optional account ownership audit

For a supervised Python replay, retain the execution receipt separately from the output
directory and derive the expected instance-to-account mapping from the approved run plan.

```python
from joseph_mini.batch import run_batch
from joseph_mini.batch_results import audit_results

receipts = []
run_batch(config, base_dir=base, output=out, ownership_audit=True,
          ownership_receipt=receipts.append)
run_id, = receipts
checked = audit_results(out, run_id=run_id, owners=expected_accounts)
```

The audit binds the replay, instance, account and table, including empty tables.
Order identifiers may repeat across accounts. Use the account and instance when joining
orders, fills and ledger entries. Audit-enabled files contain a fresh run identifier
and differ across executions. Default output remains deterministic. Ordinary
`read_results` can read legacy files, which lack the evidence required by the audit.
Keep the receipt only for a successful run. Never take the expected run identifier from
the files being audited. This detects substitution of intact tables, without authenticating
a malicious writer that can change both the data and its metadata. It does not establish
who initiated a closing order.

The trusted inputs are the in-process day scheduler's results, the configured account
routing and the table conversion code. The audit checks the replay handoff, projected
rows and bound Arrow tables before publication. It requires serializable day results.
A receipt callback failure can occur after files have been published. Without a retained
receipt, treat those files as unaudited.


### Resuming a simulated Tick batch

Use the same full-window configuration for both invocations. For a daily checkpoint,
choose an admitted
trading day that has at least one following day. The first invocation stops after
settlement, before any end-of-window cancellation. It creates a private checkpoint
file in an existing directory and leaves result publication to the second invocation.

```sh
joseph batch --path-config sample.yaml --checkpoint-after 2025-01-15 --checkpoint-file day.cut
joseph batch --path-config sample.yaml --resume-from day.cut --dir-output results
```

With Python, pass `tick_checkpoint=TickCheckpoint(path, after=day)` to `run_batch`
without an output for capture (returns `None`). Pass `tick_checkpoint=TickCheckpoint(path)`
to resume. Import `TickCheckpoint` from `joseph_mini.batch_tick_checkpoint`.
Use a `pathlib.Path` and a `datetime.date`. An existing checkpoint is never overwritten.

For an intraday checkpoint, replace `--checkpoint-after YYYY-MM-DD` with
`--checkpoint-after-ticks N` (Python: `TickCheckpoint(path, after_ticks=N)`).
Count individual Ticks from the start of the full window, starting at one, across
all contracts and trading days. This count is independent of source sequence numbers.
The count must end a complete visibility clock with a later Tick still in the
window. A cut inside a group is rejected without rounding. The host pauses after
group advancement, reconciliation, submission and the owner step, before settlement.
Resume with the same `--resume-from` option. Processing continues with the next
group, including any pending orders and the day's observation history.

The strategy must implement `checkpoint_state()` returning a JSON object and
`restore_state(state)` accepting that object. Include all continuation state such as
counters, random generator state and model identity. Use finite numbers, string keys
and lists. Strategy parameters and provider settings must also use JSON types.
Quote date-like strings in YAML. Restoring must reproduce the saved state on the next checkpoint call.
Keep these hooks free of side effects. A stateless strategy can return an empty
object and validate it on restore.

Use deterministic, isolated simulation plugins and the same installed code, pinned
data, configuration and runtime inputs. Recovery reopens the original full input
window and replays recorded intents through a fresh simulator, including risk checks,
accounting and settlement. It skips strategy decisions in the saved prefix. The
host checks observations, account facts, daily results, report progress and pending
contracts before restoring the strategy. A mismatch stops publication. No live
session is reattached. Only the ordinary final output is published.

Recovery time includes replay through the saved boundary. Checkpoint storage grows with
strategy state and nonempty decisions. Protect this file like order and account data.
The checksum detects accidental corruption. Only resume trusted files with trusted
plugins. The host cannot verify unreported strategy state, mutable external resources
or the behavior of a replacement plugin. Live routing and recovery in the middle of
a clock group are unsupported.

### Tick replay admission

The optional `tick_replay` block records a Tick input capability, a 64-character
content revision, a unique list of physical contract identities, `mode: tick`,
`policy: current_book` or `next_fresh_tick`, and `resolution: microsecond` or `nanosecond`. The standard Batch
host admits this profile only with a registered checked Tick gateway, compatible
account-bound owner, pinned calendar and published Tick provider. Missing
capabilities are rejected before reading market data. Mixed input is rejected.
The nanosecond profile requires `checked_tick_ns_v1 = True` independently on the
gateway, owner and published provider, plus an API and DAL that preserve exact clocks.
Nanoseconds, current-book matching, automatic offsets and owners with deadline
cancellation require the checked Native Tick clock driver before physical input opens.
Ordinary microsecond next-fresh-Tick replay without these features uses the original
run clock queue and needs no Native scheduler.
Use quoted UTC timestamp strings in YAML; Tick provider clocks must be exact
`EpochNanosecond` values and the provider's own schema and revision remain pinned.
A Tick configuration must explicitly name `checked_gateway_id` equal to
`trading_gateway.klass`; a declaration or a successful isolated capability check
does not enable replay.
Existing Bar configurations do not need this block. Fixed Tick replay explicitly
sets `tick_replay.contracts`, the Tick revision and pinned terms. The host admits
the pinned calendar, terms and ticks before constructing the strategy.

Tick Universe preparation uses `joseph batch --prepare-only --path-config CONFIG`.
Declare one futures selector in `universe.symbols` with the built-in `futures`
filter, explicit `decision_cutoffs` for the admitted trading days, and a same-day
`trading_sessions` template. The selector declaration excludes fixed contract,
Tick revision and terms bindings. Supply file-only DAL inputs for
`trading-calendar`, `future-contract-catalog` and `future-bar`, each with a fixed
input. The host verifies the effective trading day and its immediately preceding
session against the admitted calendar before asking DAL to resolve the selector.

Strict preparation requires historical calendar availability at the decision
cutoff. IM-B preparation requires `research_mode: im-b`,
`dal.research_futures_catalog`, and a fixed `dal.manifest` bound to
`dal.research_inputs`. The host uses the declared 09:00 Asia/Shanghai calendar
assumption when no actual publication is recorded, retaining original source clocks separately. DAL verifies
the research catalog and its declared export cutoff.
An expiry filter that needs future trading sessions requires the admitted trading status to be visible by the decision cutoff. An earlier publication cannot override a later field clock.

The host retains the DAL result and decision context for the current
preparation, and the CLI reports the existing selection receipt when available.
Tick execution requires a checked physical binding for the actual session
contracts, terms and inputs. The selector route stops at this boundary before
constructing a strategy or opening a checked Tick session.

The checked Tick gateway also requires `trading_gateway.params.fill_mode` to match
`tick_replay.policy`. For `current_book`, set a nonnegative integer
`current_book_max_age_ns` in the same parameters; it limits the age of a usable
book from its visibility time; zero permits a book visible at the current clock.
The `next_fresh_tick` mode does not accept a book age. The installed checked
gateway and TradingGW session must explicitly support the selected mode and its
configuration; otherwise preflight rejects the combination before reading market
data. These parameters are included in the checkpoint identity. A current book
is an optimistic simulation, not evidence of an exchange fill.

`tick_replay.research_mode: im-b` is the explicit nanosecond CFFEX IM research
availability contract. Fixed-contract research terms use `im-b-fixed-source-bindings-v2`.
For each contract and session, bind the effective contract catalog, execution terms,
settlement and raw-price evidence to their pinned source revisions. The catalog verifies
the explicitly named physical contract, its active interval and its multiplier.
An older research binding must be rebuilt with these explicit references. Calendar and effective terms are available under the declared
09:00 Asia/Shanghai assumption. Settlement first enters the ledger at the
declared 17:00 availability or a later verified publication time. The original
source clocks are retained alongside the research assumptions. Omitting
`research_mode` selects strict admission.

The bounded Tick profile also requires UTC `window_start` and `window_end`, a
`terms_file` with an independently supplied `terms_sha256`, and a separately
supplied `fee_revision`. The pinned `tick-terms-v1` document covers each admitted
contract and trading day, including frozen costs, risk limits, settlement and
its known time. A published Tick provider supplies `encode_tick(row) -> bytes`;
each admitted row must also carry a finite, positive `last_price`. The host binds
that value to the row identity and uses it only after the Tick is visible. Day-end
settlement is never used as a live mark. Decision account facts expose the ledger
and valuation revisions, held-leg booked and current margins, and current grouped
`margin_latest`; `margin_estimated` explicitly raises `NotImplementedError`.
These facts exclude pending reservations and do not establish available funds.
A complete profile alone does not establish the remaining host capabilities.
When the admitted `last_price` is an integer or decimal, its exact rational value
is also retained in the risk mark. A floating-point source has no exact mark.
Current margin figures are display values, not exact risk admission inputs.
`margin_usage` requires an exact joined owner snapshot with the same account,
ledger, valuation, cutoff, report progress and reservation revision. An admitted
im-b account exposes exact risk funds, maximum margin and risk level in the
`tick_decisions` table alongside source clocks, decisions and physical order IDs.
When automatic offsets are enabled, `auto_orders` retains each parent ID and quantity,
attempted physical children (including fallback), refused quantity and reasons.
For current-book replay the gateway must support `advance_before(before=...)`;
the host uses it before each new Tick clock to reconcile strictly earlier reports
without exposing that clock's group. Equal-time deadline precedence remains subject
to the checked gateway and owner contract.

The pinned terms JSON has `schema: "tick-terms-v1"` for microseconds or
`"tick-terms-v2-ns"` for nanoseconds, a UTC `known_at`, a
`risk` object (`account_id`, `revision`, and per-contract `contracts`), and a
`records` list. Each risk contract specifies `valid_from`, `valid_until`,
`allowed` side/offset pairs, `max_long` and `max_short`. Each contract/day record
specifies `symbol`, `day`, `known_at`, `multiplier`, `rate`, `fixed_per_lot`,
`close_rate`, `close_today_rate`, `close_fixed_per_lot`,
`close_today_fixed_per_lot`, `margin_rate`, `settlement` and
`settlement_known_at`. The calendar determines the effective session and must
show that the settlement was known by its end. A microsecond provider must reject input
whose timestamps cannot be represented without loss at microsecond precision.
This scalar-margin terms schema does not identify speculation or hedging or
provide all four direction and hedge rates. Checked Tick Batch therefore refuses
opening orders until an admitted terms and position contract can prove those
inputs; closing orders still go through the ordinary owner checks. Existing Bar
behavior is unchanged.
`tick_cost_revision` computes the separately supplied revision from the frozen
`CostRecord` values, coverage and complete run window; keep that expected value
independent of the document being checked. The `terms_sha256` likewise comes
from the separately pinned document identity. The microsecond profile rejects ISO
timestamp text with more than six fractional digits rather than rounding it. The
nanosecond fee revision uses the `tick-costs-v3-ns` canonical form. Nanosecond
checkpoints declare `epoch_ns_v1`; result manifests declare the same clock format and
their timestamp columns contain signed integer epoch nanoseconds. Older checkpoint and
result formats retain their existing interpretation.

The standard host binds the admitted input to one checked session and clock queue,
reconciles visible reports before each decision, and publishes only after the
whole window succeeds. This initial path supports one account and one strategy;
prepare-only, ownership audit, mixed inputs and timer subscriptions are rejected.
Explicit execution algorithms and `settlement_cutoffs`, `decision_cutoffs`,
`close_confirmation_cutoffs` or `session_close` are rejected: this path uses physical intents and the admitted
calendar sessions. A capability flag alone does not supply the required bindings.

A Tick strategy callback uses `on_tick(context: TickDecisionContext)` and returns
an ordered tuple of `TickOrderIntent` raw intents, or an empty tuple. The detached context
contains only the visible Tick prefix and account and fill facts at its cutoff; it
exposes no session or submission port. If the checked owner supplies active order facts, `context.account.active_orders_available`
is true and `context.account.active_orders` contains detached order status and exact
remaining quantity at the decision cutoff. A strategy may return `TickCancelIntent`
for a visible order that is not already pending cancellation; the host routes it
through the checked owner after advancing the group and reports an order that has
since become uncancellable in `context.account.cancellation_refusals`. Cancellation
requests do not imply confirmation: only owner-confirmed events change order state.
`context.account.refusals` contains named
physical admission refusals from earlier submissions in the current trading day;
they become visible only after the submission group is reconciled and reset at the
next trading day. `TickIntentValidator` validates supported
raw values before conversion to physical orders and stages them without sending.
Validation applies to values entering the intent; it cannot recover values coerced
by earlier code. The host explicitly advances the trusted trading day, resets the
daily visible prefix, and keeps order identities unique across days. It checks
order identities within its own staged stream; the owner must enforce run-wide
identity across all strategies and existing orders. The host must still reconcile
and dispatch through its checked owner; this interface alone does
not enable Tick replay. Bar `on_opportunity` remains unchanged.

By default `context.observations` contains every visible Tick of the current trading
day. For dense inputs a strategy can declare `tick_history_limit = 32` (any positive
integer) to receive only the most recent 32 observations including the current one,
across all contracts. The host still calls the strategy on each Tick in order and
checks sequence and order identities. This bounds the observation tuple copied and
validated per callback. Full-window input admission, sequence tracking, orders and
fills still consume memory as the batch grows. The limit is fixed at construction
and must match when resuming.

A pure Tick clock helper is available for integration with a checked session
and a day-owning host. It invokes the host reconciliation before each Tick and
again after group activation, before the owner step. The helper creates no
account or data source; its caller must bind one admitted input identity to both
the queue and checked source, provide atomic accounting and rollback, and own
publication. The standard Batch Tick path supplies those bindings when all
required capabilities are present. Mixed clocks are not supported by this helper.

An in-memory Tick input can be prepared with a separately supplied expected
revision, source, schema, provider, day, coverage and availability label.
The adapter snapshots each row and validates its coverage cell and independently
resolved trading day before DAL admission,
then checks the admitted revision and freezes one event snapshot. It restores
source sequence within receipt groups, rejects gaps and incompatible group
visibility, and privately builds one complete host schedule before allowing its single
checked-session cursor to open. A scheduling, callback, day-boundary or finalization failure invalidates
both the schedule and cursor; callers cannot add Tick events to the queue. A caller supplies the payload encoder; the adapter does
not define an order-book encoding or fee model. This is an input component,
not a Tick Batch admission or a claim that account rollback is connected.
The standard runtime and replay entry points also reject an unbound Tick profile
before loading plugins, including configuration objects copied without validation.

A host integrating the pure Tick day driver opens each clock without reading
market data, reconciles before each observation, and collects decisions as
intents. It advances the checked session only after the complete Tick group,
reconciles again, submits each intent through the host and reconciles each
submission before the next intent or the single step. An
admitted day-end boundary with no Tick is processed without a strategy callback;
only the last day finishes the session. The driver requires a queue closed
through the boundary and does not itself enable Batch or provide accounting.

The host-port integration checks require the separately delivered day engine
and checked-session support. They exercise synthetic costs and a scripted
owner; they do not establish that an external owner or result publication is
ready for Tick Batch.

A checked Tick host may bind `FrozenTickCosts` to an independently published
revision and an inclusive run window. Every admitted contract/day needs a
`CostRecord` known by the window start, explicit zero proportional rates,
whole-cent fixed fees for each offset, and a positive multiplier; the fixed
terms for a contract cannot change within the window. `CheckedTickSessionFactory`
passes that same immutable object and the admitted source to the checked gateway
once. The standard host verifies account permissions, complete coverage, calendar
and source identity and selects the registered checked owner.
A host callback that catches an input error cannot resume the run: the driver
checks the shared input again after each callback, including the end boundary
and finalization.
The tick cost revision uses context-independent decimal canonicalization. A
fixed fee must be a whole number of cents, and a fee or multiplier that changes
when stored and read back as a decimal is rejected before the pin is accepted.
The factory exposes a read-only `gateway_id` so a host can compare it with its
admitted gateway before invoking the factory or opening the source.
Once the checked factory reserves an admitted source, only its private
single-use opener can open that source. A direct or competing open attempt
invalidates the source and its queue.

A multi-day memory window requires an explicit ordered list of trading days,
separate pins and non-overlapping admitted day boundaries. All days are validated
before one source and queue are published; a failed day invalidates the whole
window. Source sequence remains unchanged within each day, including when it
restarts the next day. Later days remain behind their watermarks until advanced.
The checked factory also requires the frozen cost coverage to equal the
admitted input's contract/day coverage and every admitted clock to lie within
the same frozen window before it can construct a gateway.

A published Tick window can be admitted through `admit_published_tick_window`
with an independently pinned revision and explicit `PublishedTickDay` plans.
The caller supplies the trusted provider class from the same registration used
by the strict-local request; the adapter checks that binding and the provider's
published Tick contract before one DAL admission and one event pass. The
original revision and pin paths are checked through DAL for independence; the
verified pin, revision path list and declarations are then snapshotted for
admission. The trusted provider must return the same coverage cell object in
both the outer event and the bound row, which the adapter checks before DAL
projects away the outer cell; providers using offline sessions are not yet
supported. The caller must trust the provider to derive that cell and row from
the verified revision bytes: the generic event interface cannot independently
establish that semantic binding. Every row is checked against its coverage cell, clock, calendar,
sequence and full window before a source or schedule is exposed. The standard
Batch Tick path uses this same published input adapter.

### Automatic offsets in checked Tick sessions

The opt-in `oms_auto` configuration requires the full six whole-lot limits for
the same account and physical contract. Modes are `normal`, `yesterday_first`
and `no_close_today`. The owner plans against reconciled position buckets,
active orders and actual opening fills. Mini checks the plan before dispatch
and then admits each explicit physical child through the checked owner.
A disabled or unsupported close-today fallback stays disabled. Automatic
offset mode refuses checkpoint capture and resume until its state is bound.

Checked Tick account projections expose separate optional exact `close_rate_exact`,
`close_fixed_per_lot_exact`, `close_fee_price_ceiling_exact` and corresponding
`close_today_*` fields. Research daily records may explicitly supply
`close_fee_price_ceiling` and `close_today_fee_price_ceiling`; each must be a
positive source-admitted bound for the corresponding fills, not a price inferred
from an opening fee or a market mark. Missing fields stay unknown. Fee evidence
and price-bound provenance remain host obligations; research availability is an
assumption, not evidence that a term was historically known.

When Tick automatic offsets are enabled, strategy order IDs must omit `#auto#`. The host uses that separator to link physical children to their parent intent and child index. Strategies may cancel a child with its full ID when it appears as cancellable in the current account view.

### Freezing supplied securities inputs

`joseph_mini.fixed_securities.freeze_securities_inputs(path, request, candidates)`
provides an explicit Python entry for the first fixed securities bundle. Each
`FixedCandidate` contains all four roles (`spot-bar`, `trading-calendar`,
`corporate-action`, and `security-status`), the DAL provider registrations, and
the provider settings for that complete combination. Each role is either the
existing `{root, pin, scope}` snapshot role or a successful DAL preflight receipt
manifest. Paths must be absolute. Snapshot provider settings must use the same
root and pin as the role. Receipt roles are converted by DAL, and the resulting
bundle is written with DAL's existing writer and external SHA-256 reference.

DAL rejects mixing a candidate manifest with existing revision or snapshot pins
before reading the candidate. The request supplies the full nonempty demand for each role, exactly one
provider ID per role, and timezone-aware cutoff contexts. The caller must supply
all candidate combinations in the explicitly approved source policy, and must
establish field, unit, mapping, event-completeness and business eligibility from
appropriate evidence. The entry does not discover candidates, produce missing
data, prove that an event list is complete, or infer a source preference. It
skips candidates whose declared fixed scopes cannot cover the demand; it rejects
invalid or unverifiable evidence, zero eligible combinations and multiple
eligible combinations. Each remaining combination goes through DAL strict-local
admission; an admission failure stops selection instead of silently trying a
replacement. The destination must not exist and is created exclusively. Reuse
the returned manifest path and digest, selected settings, and request sources for
subsequent runs rather than invoking selection again or following CURRENT.

A cutoff for selection is not proof that every field was visible at each earlier
decision time. The existing securities run still validates its per-session
status and action timing, uses the four-role manifest path, and computes adjusted
prices from raw prices and events once. Manifest configuration remains mutually
exclusive with legacy corporate-action configuration; legacy runs continue on
the existing path. A fixed bundle is not a claim of real-source coverage or
business acceptance.
