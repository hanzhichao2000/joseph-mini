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
  `gw-bar` plugin, and tick fills are the private tick kernel, a plugin of the same protocol.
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
[batch invocation and result contract](https://github.com/hanzhichao2000/joseph-docs-public/blob/main/packages/joseph-mini/contracts/batch-results.md).

To list registered capability names, provider IDs and schema versions without acquiring data
or running a batch, use `joseph batch --path-config config.yaml --list-capabilities`.
Unknown capability names are rejected with the closest registered name when available.

JSON and YAML accept the same fields. Provide an inclusive `start` and `end`, in the
configuration or on the command line, a `plugins` list of Python import names such as `batch_fixture`, and ordered `strategies`
entries with a registered `klass` and its `params`. Supply one `portfolio` with one
account (`initial_capital`, `kind`, and `commission` with `rate` and/or
`fixed_per_lot`) and `allocation: equal_notional`. The account capital is divided
equally among all configured instances; capital and commission do not belong in
strategy parameters. Under `dal.sources`, list
provider IDs in priority order for each requested capability. DAL checks and
fetches coverage for the preferred provider before considering a lower priority.
Only unsupported demands or insufficient coverage allow fallback. Operational
and data errors fail the run.

Calendar planning accepts a shorter leading history when the available calendar
is contiguous and supplies every requested warm-up session.

## Gateway setting

The `gateway` setting names an installed gateway plugin; it defaults to `gw-bar`, the bar gateway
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
uses `dal.cache_dir` when set, or `.joseph-batch-cache` by default. For explicit
offline replay, omit `cache_dir` and supply `dal.revisions` (capability to list of
revision directories) or `dal.replay_manifests` (capability to DAL manifest file)
for each capability with one selected provider each.

Each listed plugin module exports `STRATEGIES`, `DAL_PROVIDERS`, or both. Each
mapping gives stable IDs and their classes. A package can expose these mappings
from `__init__.py`. Importing only declares registrations. DAL handles provider
activation when acquisition is needed. A strategy implements
`joseph_mini.batch.Strategy`. A strategy that sizes its own targets may define
`bind_account(share)`: the batch calls it with the strategy's capital share (the account's
capital over the number of instances) before planning or data admission, and the strategy sizes
against that share. A weight strategy is never bound, and no strategy is handed the account or
the commission schedule. A strategy declares neither capital nor commission itself; both live in
`portfolio`. It declares DAL coverage cells and prepares day
plans from validated data. A strategy with `planning = "calendar"` and an integer
`warmup_sessions` has its sessions derived from an admitted `trading_calendar` before
its data demands. Mini owns date ordering, day replay, finalization and result
publication; a result records its run metadata and the orders, decisions and
allocations behind each fill. The `actions` trace table records risk cancellations with
`trading_date`, `timestamp`, `order_id`, `decision_id`, `action`, `reason`,
`required_margin`, and `available_margin`. The precomputed target path runs through the day
engine with fractional quantities; a weight strategy's `decision_timing` selects `same_close` or
`next_open` as described under Gateway setting. Use `joseph-mini runtime-check` for the existing runtime
diagnostic.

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
day. DAL evaluates each contract field at its own availability clock. A latest partially
known observation without the ranking metric excludes that contract until the metric is known;
this can produce a universe gap. Target building and the engine still advance by trading day, so a later trading day's
signal can be decided before the earlier day is built and settled. The day engine requires each
day's execution to follow the preceding settlement; overlapping execution bars are not supported.

For a weight strategy using a Universe selector, Mini resolves the daily selection before
requesting framework five-minute contract bars. A verified null selection leaves a flat
strategy out of that session's allocation and requires no framework bars. Carried positions
and unfinished orders still require their execution and settlement data. Strategy-declared
inputs remain subject to preflight. Missing catalog evidence or sessions without bars for a
selected contract produce a batch error.

Weight replay uses the latest positive settlement published for that contract and trading day
by the engine's settlement cutoff. If a required price is unavailable at that cutoff, replay
reports a settlement gap. Settlement also requires the contract multiplier and margin rate
visible at that cutoff. Intraday margin uses the rate already visible at the first replay
event of the session. Contracts the engine does not use need no settlement inputs.
# Building a bars replay manifest

`tools/build_input_manifest.py` builds a DAL strict replay manifest from retained
cache receipts. This is a preparation operation: it scans and verifies the cache,
checks overlapping candidates, and never acquires data. Time it separately from
replay. Each manifest keeps the original receipt record and absolute revision root;
those roots must remain available and unchanged for replay.

For a two-session IF/IC check, create a JSON array containing exactly four cells,
using the actual trading dates and the symbols expected by the provider. For
example, replace the dates and symbols here if the frozen window uses different ones:

```json
[
  {"capability_id": "contract-bars-5m", "day": "2025-01-02", "symbol": "IF"},
  {"capability_id": "contract-bars-5m", "day": "2025-01-02", "symbol": "IC"},
  {"capability_id": "contract-bars-5m", "day": "2025-01-03", "symbol": "IF"},
  {"capability_id": "contract-bars-5m", "day": "2025-01-03", "symbol": "IC"}
]
```

With the provider plugin installed in the replay environment and its offline
settings configured as for batch replay, run from the checkout:

```sh
venv-formal/bin/python tools/build_input_manifest.py --plugin PROVIDER_MODULE \
  --provider PROVIDER_ID --capability contract-bars-5m --cache-dir CACHE_DIR \
  --demand bars-demand.json --work-dir BUILD_WORK_DIR --output bars-input.json
```

In a replay configuration, set `dal.replay_manifests.contract-bars-5m` to the
manifest path and route that capability to the same single provider. Explicit
replay also requires pins or replay manifests for every other configured source,
and no `dal.cache_dir`. Run the two-day batch with the same strategy and inputs as
the automatic run. Each replay capability admits its full manifest demand once
across strategies; each consumer reads its requested cells.
Calendar planning and execution costs also use their requested date scopes; a cost
revision contributes only on dates assigned to it by the manifest. A selector's
catalog and observation inputs are restricted to its daily cells before
the existing verification and completeness checks. Manifest provenance is recorded
once per capability for each strategy instance. A request outside the manifest stops
with every missing capability, date and symbol.
Compare the bars and resulting
outputs, and measure admission, scanning, and acquisition separately. The fixture
tests do not establish equivalence for a real frozen window.

To explicitly prepare inputs while running a batch, use a configuration with an
automatic `dal.cache_dir`, then run:

```sh
joseph batch --path-config config.yaml --dir-output first-run --prepare
```

Preparation permits acquisition and writes strict replay manifests to
`first-run/inputs/` before publishing the successful batch result. `run.json`
records `input_mode: prepare` and the full input identities. To extend those
inputs for a different window or selector, use a new output directory:

```sh
joseph batch --path-config expanded.yaml --dir-output expanded-run --prepare \
  --base-inputs first-run/inputs
```

The base directory's `_index.json` binds the complete set of manifests, their
hashes, and each resolved provider. A priority list may select a provider during
initial preparation; later expansion uses that same provider and fails if it cannot
cover the new demand. Preparation first verifies every original pin, retains its
scopes in the new manifests, and requests only cells outside the old demand. Keep the old
directory and retained revision files to replay the earlier inputs. Missing or
changed base files and invalid pinned data stop preparation; they are not replaced
by acquisition. To replay, remove `dal.cache_dir` and set each configured source's
`dal.replay_manifests` entry to the corresponding capability JSON file in the
chosen `inputs/` directory. The generated `inputs/_routing.json` provides the
resolved single-provider `dal` routing and manifest paths to copy into the replay
configuration; it is not itself a replay manifest. Run without `--prepare`;
`run.json` records `input_mode: strict-replay` and all pinned input identities.
