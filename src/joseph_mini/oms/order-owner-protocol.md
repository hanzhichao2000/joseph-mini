# Order owner protocol

## Order levels

A `LogicalOrder` expresses decision intent and never reaches the gateway session. A
`PhysicalOrder` has its own deterministic `order_id`, an optional `logical_order_id`, and an
optional `deadline`. Its `as_command()` strips intent fields before gateway submission. A direct
physical order has `logical_order_id=None`.

## Owner and injected ports

One `OrderOwner` owns each run and is the sole caller of the checked session. Its surface is
`owner_id`, `features`, `admitted_gateways`, `submit_logical`, `submit_physical`, `cancel_order`,
`step`, `snapshot`, `logical_status`, `has_open_order`, `checkpoint`, and `restore`.

The injected `PlanningPort` exposes `algo_id`, `features`, `owner_needs`, and `plan`. Planning
receives only the `LogicalOrder`, `trigger`, `at`, scoped `PlanningState` (without account,
position, or margin), and optional `remainder`. The injected `CheckedSessionPort` exposes
`submit`, `cancel`, and `reports`.

## Quantities and margin

The six quantities are `current_long`, `estimated_long`, `current_short`, `estimated_short`,
`margin_current`, and `margin_max`. Missing values read as `float('nan')`. Current positions are
held positions; estimates include in-flight orders. Current margin covers held positions, while
maximum margin reserves for possible in-flight openings without relying on unfilled closes.

For 2 long and 1 short held at 144,000 per lot, with buy-open 3 and sell-open 2 in flight,
`current=(2, 1)` and `estimated=(5, 3)`. With larger-side margin, `margin_current=288,000` and
`margin_max=720,000`. An in-flight close of 1 keeps the maximum at 720,000; sell-open 1 needs
0 extra, while buy-open 1 needs 144,000 extra. With sum-both-sides margin for the original
orders, `margin_current=432,000` and `margin_max=1,152,000`.

## Admission and reports

Refuse unknown logical orders and repeated physical IDs. A batch exceeding its logical quantity
allowance is refused in full. Refuse an unfunded opening when margin plus opening fee exceeds
available funds. Available-to-close is eligible held quantity less in-flight closes; it never
borrows unfilled openings.

On a risk re-check, cancel the latest decision first, using reverse submission order to break
ties; hold the reservation until cancellation is confirmed. Apply each report exactly once:
duplicates are idempotent, while over-fill, fill-after-cancel, or unknown-order reports fail the day.

Compatibility requires exactly one of `single-physical` and `split`. `split` needs `stepping`;
`gap-fill` needs both `split` and `deadline-cancel`. Refuse `split` under `same_close` and
refuse foreign gateways.

## Stepping, deadlines, and remainders

Each step processes reports, marks, window/risk stops, deadlines, eligible remainders, then
scheduled slices. Window end takes precedence over risk, which takes precedence over deadline.
A deadline cancellation publishes an action with its own distinct reason. The first confirmed
deadline cancellation triggers `delta` at most once for the released remainder; fills before
confirmation reduce it. Any unreplaced or risk-refused remainder is abandoned once and never
reused. A pending wakeup keeps a logical order active even with no physical orders in flight.

## Run clock and event queue

In backtest one host-owned `RunClockQueue` advances the run clock from the scheduled event
stream. Events are processed one at a time, without coarsening ticks into bars, in key order
`(clock, category_rank, source_sequence)` with `tick=0`, `bar-known-at=1`, and `timer=2`.
`source_sequence` is a deterministic stream or timer-schedule ordinal; insertion, hash, dict,
and set order never decide the trace. The owner step at a clock runs after every event at that
clock. The clock is monotonically non-decreasing: an event at or before a consumed position or
the stepped clock raises `RunClockError` and the clock stays put. A report on a market event
must match an order placed before that event, so a new order never fills against a consumed
event. Algorithms hold no clock or timer and observe time only through owner calls.

The `run_schedule` vector operation queues `schedule` entries (`category`, `clock`,
`source_sequence`, `id`, optional `marks`; market events may carry `reports`, timers may carry
`submit_logical` or `submit_physical`) and drains them up to an optional inclusive
`period_end`, whose step has `window_end`. Records are `schedule_trace`, `owner_calls`,
`submitted_commands`, `reports`, and `fills`; `VectorResult.records` exposes them.

## Discovery and imports

Owners register in `joseph_oms.owners`; use `discover_order_owners()` to discover factories and
`open_order_owner(name, session=..., planner=...)` to open one. Among Joseph packages,
`joseph_mini.oms` imports only `joseph_api`, no other `joseph_mini` module, and no owner plugin. An owner plugin imports no
algorithm plugin (`joseph_exec_*`) and no gateway plugin (`joseph_trading_gw_*`).

## Admission vectors

The package includes `joseph_mini/oms/vectors/baseline.json` and
`joseph_mini/oms/vectors/extensions.json`. Each case digest is SHA-256 of the RFC 8785 canonical
JSON object containing exactly `kind`, `required_features`, `input`, and `expect`.

### Baseline

| Case | SHA-256 |
| --- | --- |
| `book_six_quantities_larger_side` | `36c783fe5d6b696e9cdc0c2c147f902095176af2b6e87418a14a618d1282229e` |
| `book_six_quantities_sum_both_sides` | `1df8c3b5b13f25c58c1a1aabd2f4ab04173251f763be20712d8f0f580197debb` |
| `available_to_close_guard` | `0d9980c128165c0d125c57f362ec32801b3b662ae9283421fb2ecfe804bc7ce3` |
| `reports_partial_fill_cancel_and_duplicate` | `1bd51119c6fed2eb25b05daa9a7e1cf527cd2980f139f9cad384aba29577c6d5` |
| `report_fill_beyond_remainder` | `31e9e67ae6381ecfcb3f4e8108ca65115bd2618bbcd829bff1f1a323dab71302` |
| `report_fill_after_cancel` | `636b61052129c8176e15356a22644bacdef9f406154ea84d51f82ba70a10f0a5` |
| `report_unknown_order` | `91903fa31fad82c8bfd7d649e64ec6080e7ffcc57bb9d8380988054e34a8b756` |
| `replay_day_checkpoint_and_restore` | `f0ec9743ad27215eef6a4fe94ff42bb6968766c44158fa6e785a586cd60dd8ba` |
| `risk_recheck_cancels_latest_decision_first` | `138134b4fddc56500a5a298f04087ce2763da037dd9d3b7e498cf821dff2d805` |
| `admission_refusals_and_allowance` | `2c0a1ee8eb893cdd83d928a75eff0a8e6a612973e6163ee19413de04fb3c3f02` |
| `logical_status_and_direct_physical` | `48064b9a9e020e8317d0dfbf409fa5feeabec0bbaf5fa9b7feea3b3b232f1e99` |
| `risk_recheck_same_timestamp_reverse_submission` | `dca49360e2bdfa1f388151051d526b273a3926562d83549056817a7160781a62` |
| `run_clock_same_clock_category_order` | `2c85f5ba99155fed1b56d64f95d0c697afa55364a60ca3ee21b4204f215eb920` |
| `run_clock_stable_source_ordinal_tie_break` | `a1f608b025c63c80f4b19f7d65235098ffc4c8536514261ca4255b38a7cdc6da` |
| `run_clock_timer_with_tick_no_retroactive_fill` | `7a22b0be2f7dd1df09ace948827e8fb34d2e3feb760fdfe71912b9763b863f88` |
| `run_clock_future_events_do_not_change_past` | `92a8ade6c158034a09df96f3f14d00fccad08030d6196bfd59edfd8aab91dd05` |
| `run_clock_period_end_at_last_tick` | `669766172ff3c7e52f1d08f7cff57e2ed4b8bc8b790752f22fec4ac3c8a93544` |

### Extensions

| Case | SHA-256 |
| --- | --- |
| `deadline_cancel_and_distinct_reasons` | `be20721057d35c60ce9a9095f91b551f42077a84dba68b07f441bc686eec8b19` |
| `deadline_delta_race_and_duplicate_confirm` | `89eaa4318543aa5a802904fdb55b212ec6bf7fabf50e47bac67127bbf47893f7` |
| `deadline_delta_refusals_and_abandonment` | `cdd782d7eadaa99a89428450141b49e08bcd00b23ef09dfa103149a620b74658` |
| `deadline_delta_empty` | `0ace9577acd698e2c8d69b293eda18b5e11aa64c1fb29ff14868cf6667677223` |
| `deadline_delta_risk_refusal` | `1023093221b9cbd41a60dff9e9b7f50457fa80413fe3c9d21e052a27b7d29ecb` |
| `deadline_no_gap_fill` | `2170d24842fce288ae127935496872a1e7ecda2658baf3658e5c0caa05d4f93d` |
| `deadline_window_overtakes` | `b225ba82e753ba9e3a634b8772938ee8036d6e6179695d644ee2c173e2551de7` |
| `stepping_wakeup_and_event_order` | `8f784281eed14bf4ebab4668e0915977bb42ed1974e2a57ec10e213e742eca5e` |
| `unsupported_owner_capabilities_refused` | `9daba3ba84c85a9b7528a565191004e550a0c8389550949cb3f55adac9eab5c7` |
| `invalid_algo_and_timing_combinations_refused` | `9024d3c437d6a5cf4830f533cf64cb907f522ffbed209003c42aa88d83e7c432` |
| `window_cancel_without_delta` | `864b862724a057900413ae01934ae11f98e0cbe7ba3c7fb712cfaa34f25ff2e6` |
