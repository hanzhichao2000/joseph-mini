# joseph-mini

Trading core for the joseph-* family: runtime, portfolio, account, OMS, hard-risk, the day-bar
venue simulator and the venue-simulator contract. **One real account has one active JO execution
authority at a time**, and Runtime alone owns the account HALT latch.

Route A (dismantle-and-adopt), Project `joseph-build` #6:

- Receive mature modules from the dismantle line (#862), one unit at a time. Each handover names
  ownership, the exact commit, how existing entry points migrate, and what ran in isolation.
- A unit counts as adopted only when the clean-environment proof passes: install and start without
  the package, then install it and verify every supported entry point and must-run test.
- Strategy-specific replay and experimentation remain in the private sandbox; mini owns only
  reusable execution and venue-simulator contracts.

Boundaries:

- `joseph-api` supplies the shared data model; `joseph-dal` supplies pinned revisions;
  `joseph-alpha` supplies factor/strategy definitions and the pure-Python backend.
- The venue-simulator contract is public; its tick implementation is the private tick kernel.
- `joseph-live` wraps vn.py's EventEngine and gateways; it never owns JO orders.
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

## Gateway setting

The `gateway` setting names an installed gateway plugin. When omitted, it defaults to `gw-bar`.

Relative DAL paths resolve from the configuration directory. Automatic lookup
uses `dal.cache_dir` when set, or `.joseph-batch-cache` by default. For explicit
offline replay, omit `cache_dir` and supply `dal.revisions` (capability to list of
revision directories) or `dal.replay_manifests` (capability to DAL manifest file)
for each capability with one selected provider each.

Each listed plugin module exports `STRATEGIES`, `DAL_PROVIDERS`, or both. Each
mapping gives stable IDs and their classes. A package can expose these mappings
from `__init__.py`. Importing only declares registrations. DAL handles provider
activation when acquisition is needed. A strategy implements
`joseph_mini.batch.Strategy`. It declares DAL coverage cells and prepares day
plans from validated data. A strategy with `planning = "calendar"` and an integer
`warmup_sessions` has its sessions derived from an admitted `trading_calendar` before
its data demands. Mini owns date ordering, day replay, finalization and result
publication; a result records its run metadata and the orders, decisions and
allocations behind each fill. The `actions` trace table records risk cancellations with
`trading_date`, `timestamp`, `order_id`, `decision_id`, `action`, `reason`,
`required_margin`, and `available_margin`. This precomputed target path uses the day engine's
same-close timing and fractional quantities. Results mark same-close timing as
look-ahead-sensitive. Use `joseph-mini runtime-check` for the existing runtime
diagnostic.
