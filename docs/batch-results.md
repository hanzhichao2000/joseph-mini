# Batch result format v1

Read a result with `joseph_mini.batch_results.read_results(Path("output"))`.
The reader verifies the complete manifest and loads each instance's JSON summary and
four Parquet tables. The returned `PublishedBatch` includes `manifest` and
`instances`. Look up an instance by its ID and access its `summary` or `tables`
using the file stem, such as `instances["strategy-1"].tables["fills"]`.

`manifest.json` is published after the required files have been written. It reports
`format_version: "v1"`, `status: "complete"`, the configured inclusive `start`
and `end` dates, and an ordered `instances` list. Each entry records `instance_id`,
registered `klass`, `decision_timing`, `look_ahead_sensitive`, `provenance` and a
`files` mapping relative to the manifest. IDs follow configuration order. Two
instances of the same class have different IDs. A `same_close` decision uses the
same close for signal and execution and is marked look-ahead-sensitive.

Provenance records the actual DAL capability and provider used for each demand.
Each revision includes its source, revision ID, content digest and covered data
cells. Provenance identifies the selected data independently of cache location.

| File per instance | Fields |
| --- | --- |
| `summary.json` | `terminal_equity`, `total_fees`, `fill_count` over all replayed days |
| `daily.parquet` | `trading_date`, `equity`, `settlement_pnl`, `account_margin`, `fees`, `fill_count` at daily settlement |
| `fills.parquet` | `trading_date`, `timestamp`, `fill_id`, `order_id`, `symbol`, `side`, `offset`, `fill_price`, `fill_quantity`, `fee` |
| `positions.parquet` | `trading_date`, `symbol`, `direction`, `quantity`, `avg_price`, `margin` for positions after daily settlement |
| `ledger.parquet` | `trading_date`, `timestamp`, `entry_id`, `entry_type`, signed `amount`, `balance_after`, nullable `source_id` and `symbol` |

Parquet dates use `date32`. Timestamps are ISO 8601 strings preserving the input
UTC offset when present. An offset-free timestamp carries the engine's local
wall-clock time. Counts are integers. Quantities are fractional-capable lots.
Prices are in the contract's quote units. Monetary values use the account
currency and retain float64 precision. Equity is the engine's settled ledger
balance before deducting reserved margin. Fees are positive costs obtained
from commission ledger entries. The ledger contains each cumulative entry once,
on the replay day that generated it. Columns are non-nullable except where noted.
Empty tables retain the v1 schema.
An explicitly planned day with no signals and no open positions still has a
daily row. It records zero fills and carries forward equity.

Choose a new or empty directory for every run. A failed run can leave files in
the reserved directory. The reader requires a complete manifest and all files.
