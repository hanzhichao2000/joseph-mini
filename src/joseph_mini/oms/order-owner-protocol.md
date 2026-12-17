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
| `reports_partial_fill_cancel_and_duplicate` | `e0ab54bbe8fa59a2297a4a0c347469cda81a33d724640fbd711355c1b1011f0a` |
| `report_fill_beyond_remainder` | `c14552f6ef95aaa59de61416644b21750ec593d4da9440bddbfd737556b8b139` |
| `report_fill_after_cancel` | `7ce7d798c46377d187dd61455e22b7bdbffe8c34ea76f2e604ae56c9be391478` |
| `report_unknown_order` | `91903fa31fad82c8bfd7d649e64ec6080e7ffcc57bb9d8380988054e34a8b756` |
| `replay_day_checkpoint_and_restore` | `c209a651ffaf8336e5db55d891ab7848f5777f3547ead0e8a0011168e2c06740` |
| `risk_recheck_cancels_latest_decision_first` | `921c09fd4f56df83352fd47d1901fbacf05c4860978eb3ceed70a66710b5b788` |
| `admission_refusals_and_allowance` | `49bd6ca8a1d6b3523cb67356aa1c0d6cbd921d659c6aaa8ba7a72fe70b922375` |
| `logical_status_and_direct_physical` | `7d7c6de2cc27343aa51096ce0bcbcb0d320f18c837f7fefdab0789014c6eeca8` |
| `risk_recheck_same_timestamp_reverse_submission` | `9542699aad18d440d952d8771f29613f91672a7dabcaf88aaa6aca5f48b384d7` |

### Extensions

| Case | SHA-256 |
| --- | --- |
| `deadline_cancel_and_distinct_reasons` | `48acd4c8fe6e4ee660365f100b619547f026694525e8e0865f317e1eeaf464b2` |
| `deadline_delta_race_and_duplicate_confirm` | `ff83a1ccbe2f47b53edd2d4b517fe75ff3b1a1fdcc44e053a8512be5290d80e7` |
| `deadline_delta_refusals_and_abandonment` | `1b8d2d144304669de5b05b16b1379fea3a0b7167ccf760516aec023aa9694223` |
| `deadline_delta_empty` | `3c4596e7e9f755e5f0733b50b0636775872cba6fdda82cba9eab9dc26e0062eb` |
| `deadline_delta_risk_refusal` | `a01cf2bea334eda11986e78db42a310dfe7eca8574698aca10952545fe8edf6c` |
| `deadline_no_gap_fill` | `6e289665cf3c8bd0bcb92c0a54467950b278c787ea42a0b97b7df7c37c917725` |
| `deadline_window_overtakes` | `ac9bc480a4c8d75a32fa9f8c1ee67c4c77739c7491e33ab57a196c89815d0682` |
| `stepping_wakeup_and_event_order` | `4d77a8ffd431603cc4508437ecd53c146845263fb2191044d88c675d1cced1f7` |
| `unsupported_owner_capabilities_refused` | `9daba3ba84c85a9b7528a565191004e550a0c8389550949cb3f55adac9eab5c7` |
| `invalid_algo_and_timing_combinations_refused` | `9024d3c437d6a5cf4830f533cf64cb907f522ffbed209003c42aa88d83e7c432` |
| `window_cancel_without_delta` | `3d872e600c6f5748e272cf0f19ac282b5e23df08f19db4e6b2ca0cb391c95163` |
