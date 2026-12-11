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
| `book_six_quantities_larger_side` | `346084e9f8e22ea11ddfe2c1ce550d2da04baeddc82573cbd1db2400bf745121` |
| `book_six_quantities_sum_both_sides` | `162c531238d9174b0988a3b80cb745c0232fae8f9f7949e4875caffbc0f680c9` |
| `available_to_close_guard` | `2fd170412d3c68e62d0ce6ee4d1468db8c01f9584b5f8195a62b8cb30e60ca49` |
| `reports_partial_fill_cancel_and_duplicate` | `bc2e0370cf3f89b1092ac7bf475965806a9b9b7789486d5c10e333aca68bd66f` |
| `report_fill_beyond_remainder` | `4d0e6de971a2104dda5c4d7201c34ace7e508da96b696640be61e6597829451a` |
| `report_fill_after_cancel` | `9837daf3089212beea226974b6363563f81c509c1c7defdb860fc72e64e2b8f5` |
| `report_unknown_order` | `2c99490170c23e11f34748b620889fd8505d9b6180c3da2482ea099cce4a3bae` |
| `replay_day_checkpoint_and_restore` | `0ad96a27d6db629e164baa29b420613bb820d6e403286024cbacee3c1939377c` |
| `risk_recheck_cancels_latest_decision_first` | `7fc334b70c235a68557c58cf858bd0d7962dc99432b7f3417717d68138643fcb` |
| `admission_refusals_and_allowance` | `49bd6ca8a1d6b3523cb67356aa1c0d6cbd921d659c6aaa8ba7a72fe70b922375` |
| `logical_status_and_direct_physical` | `9e672333eb9f1d4a08979b36004cf930a7bc17e158385dff354a746196a1177c` |
| `risk_recheck_same_timestamp_reverse_submission` | `ae934b62aad944863fbda41f72c86de148e156e66eb3f737f20f48cfb93d4c64` |

### Extensions

| Case | SHA-256 |
| --- | --- |
| `deadline_cancel_and_distinct_reasons` | `48acd4c8fe6e4ee660365f100b619547f026694525e8e0865f317e1eeaf464b2` |
| `deadline_delta_race_and_duplicate_confirm` | `1c938ee68639b85930e9068d51525d291e15580efac62513e93d764cbcb308bb` |
| `deadline_delta_refusals_and_abandonment` | `4d03ec4d4dc74a5bc735dda8680ac10d81d03a661ec2fca67d47e8ee9d1fdeed` |
| `deadline_delta_empty` | `016f6b548e6b5d1eb7ba5b2198cf83e7dac1890f61d233d97f214c54c271da6a` |
| `deadline_delta_risk_refusal` | `5004c945405c451bd3869f533853ea94c3a6ef97d71c492fc9fbf736e5bf38d1` |
| `deadline_no_gap_fill` | `952700cdbdfd081535b9dd3d5b04f71f2989f19160c38be0a1d2f5c3e8db25d8` |
| `deadline_window_overtakes` | `1d52830915651cdf491c6211063c0728ad14cc4860bea3615abe6482ceb58a34` |
| `stepping_wakeup_and_event_order` | `84f3219dbc2e3dcefcaa04686af054411726549029b7a4e8ba93942a867a9333` |
| `unsupported_owner_capabilities_refused` | `9daba3ba84c85a9b7528a565191004e550a0c8389550949cb3f55adac9eab5c7` |
| `invalid_algo_and_timing_combinations_refused` | `9024d3c437d6a5cf4830f533cf64cb907f522ffbed209003c42aa88d83e7c432` |
| `window_cancel_without_delta` | `f103680b416c851bb23470f582eb7561cef5365afa63b7f7ae90e173f159047f` |
