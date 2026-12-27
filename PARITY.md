# Research and Batch trace comparison

`joseph_mini.experimental.research_parity.compare_traces` compares caller-captured
research and actual Batch records in this order: `inputs`, `selection`, `clock`,
`values_state`, `signal`, and `intent`. Each layer contains ordered records; mappings
use string keys. The returned report identifies the layers checked and, if they differ,
the first layer, record path, research value, and Batch value. Values compare exactly;
normalize units, identities, and representation before comparing. Missing keys or
records are reported as differences. Both sides must provide nonempty records for each
selected layer. A partial comparison must name an ordered `layers` subset, and the
report exposes that limited coverage; matching a subset does not establish full parity.

This is a trace comparator, not a Batch runner or a replacement for admission. Capture
both traces from the same declared inputs, contract mapping, observation clock, factor
configuration and state. Do not copy one side's values into the other. Weight and fill
checks belong to the actual Batch result and are outside the six compared layers.

The synthetic in-memory test runs the existing composed Batch with admitted daily
inputs and Alpha Momentum, compares independently computed observations, signal and
intent against its captured decision trace, then checks Batch weights and fill count.
This proves that fixture and clock; it does not establish parity for every plugin,
contract mapping, missing-input scenario, or production dataset.

`run_batch_parity(config, base_dir=..., research_trace=..., adapt_batch=...)` runs
Batch in-process and captures composed-decision inputs, eligible assets, clock and
existing decision traces with context-local, opt-in instrumentation. The adapter
normalizes captured records into the six comparable layers; it must select the same
review and preserve actual Batch evidence. It returns the comparison, capture, published
Batch result and separate decision-weight and fill-count evidence. The helper requires a published result and fails when no supported trace was produced. Capture
is disabled outside its call and reset even if Batch fails. Construct the independent
clock from the declared schedule, not from the captured Batch clock.

A review stopped for missing inputs is captured with `missing_review`, factor values
and reasons, and no signal or snapshot. Futures selection capture records the admitted
selector-to-physical-contract mapping: composite hosts capture the resolved members,
while published single-strategy runs contribute their recorded universe receipts. A
file-backed fixture may pass `output` for local Batch publication and readback. A
selection-only comparison explicitly reports that limited coverage; it does not imply
full six-layer futures parity.
