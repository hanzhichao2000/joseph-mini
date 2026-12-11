# joseph-oms

`joseph-oms` provides the separately installable `joseph_oms` order owner contract, discovery in the `joseph_oms.owners` entry-point group, and baseline and extension admission vectors. Among Joseph packages it depends only on `joseph-api`; it also depends on `rfc8785` for canonicalization. The package imports no owner plugin or other Joseph package; owner plugins import neither algorithm nor gateway plugins.

Inspect installed owners and verify the packaged vectors. The compatibility example uses a minimal owner descriptor, so it does not require an installed plugin.

```python
from types import SimpleNamespace
from joseph_oms import (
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
python -c 'from joseph_oms import load_vector_suite, verify_vector_digests; [verify_vector_digests(load_vector_suite(s)) for s in ("baseline", "extensions")]; print("vector digests verified")'
```

See [contracts/order-owner-protocol.md](contracts/order-owner-protocol.md). Its public publication home is `contracts/order-owner-protocol.md` in [joseph-docs-public](https://github.com/hanzhichao2000/joseph-docs-public).
