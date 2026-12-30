# Offline execution metadata

`joseph_mini.execution_metadata.observe_preflight` adapts an explicitly selected gateway,
its version, timing, declared and required capabilities and optional session hooks into a
protocol 1.0 source document. It calls the existing execution preflight; it does not submit
an order. A pass does not establish a fill, account acceptance, or settlement feedback.
Settlement feedback remains `unknown`. A rejection is an observation of those inputs, not a
general gateway support declaration. No capability directory is copied. Capability IDs in
the extension are raw caller inputs; they are not references to validated registry records.

The `mini` extension has version `1.0` and exactly these data fields: `bar_class` (daily or
minute), `fill_timing` (same_close, next_open, next_close), `gateway` and `gateway_version`
(nonempty strings), `preflight` (pass or fail), `linked_open_required` and
`opening_fee_required` (booleans), `settlement_feedback` (unknown), and sorted unique lists
of nonempty strings `declared_capabilities` and `required_capabilities`. Unknown keys and
versions must be rejected. `validate_extension` enforces the data fields.

The adapter cannot bind arbitrary gateway or session implementations to source identities,
so it emits no evidence or evidence references. Its pass or fail is an unverified observation,
not a verifiable claim; its record status remains `unknown`. Different implementations may
produce the same observation. Verification requires separately bound source, dependency,
exact inputs and session provenance; callers must not promote this observation to evidence.
The caller must verify the supplied source repository, full commit, version and input hashes
against a pinned snapshot. The adapter does not claim that a supplied commit contains
uncommitted changes. Only approved public input values may be exported.

Run `pytest -q tests/test_execution_metadata.py` to exercise the installed bar gateway, daily
next-open hooks, minute next-close rejection and different hook implementations. To emit both
observations in one source document with distinct record IDs, supply a separately verified
source identity:

```sh
python tools/execution_metadata_sample.py --repository "$REPOSITORY" --commit "$COMMIT" --version "$VERSION"
```

The sample session hooks are synthetic. The command does not verify its identity arguments;
verify the source and locked dependencies before using the output as provenance.
