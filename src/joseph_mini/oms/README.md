# joseph_mini.oms

`joseph_mini.oms` provides the order owner contract, discovery in the `joseph_oms.owners` entry-point group, and baseline and extension admission vectors. Among Joseph packages it depends only on `joseph-api`; it also depends on `rfc8785` for canonicalization. The module imports no owner plugin, other Joseph package, or other joseph_mini module; owner plugins import neither algorithm nor gateway plugins.

The host-owned `RunClockQueue` orders backtest tick, bar-known-at and timer events by `(clock, category_rank, source_sequence)`, steps the owner after each clock and never moves the run clock backwards; the baseline vectors include its scheduling traces.

Inspect installed owners and verify the packaged vectors. The compatibility example uses a minimal owner descriptor, so it does not require an installed plugin.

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

Verify both suites directly:

```sh
python -c 'from joseph_mini.oms import load_vector_suite, verify_vector_digests; [verify_vector_digests(load_vector_suite(s)) for s in ("baseline", "extensions")]; print("vector digests verified")'
```

See [order-owner-protocol.md](order-owner-protocol.md). Its public publication home is `contracts/order-owner-protocol.md` in the public documentation repository.
