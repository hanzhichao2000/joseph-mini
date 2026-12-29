import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from joseph_mini.result_ownership import bind_source_tables, validate_source_tables


def test_eight_accounts_roundtrip_and_substitution(tmp_path):
    results = {}
    for i in range(8):
        # Identical order IDs across accounts are legitimate.
        tables = {
            name: pa.table({"order_id": ["same-order"]}) for name in ("orders", "fills", "ledger")
        }
        tables = bind_source_tables(
            tables, run_id="run-8", account=f"account-{i}", instance_id=f"strategy-{i}"
        )
        results[i] = {}
        for name, table in tables.items():
            path = tmp_path / f"{i}-{name}.parquet"
            pq.write_table(table, path)
            results[i][name] = pq.read_table(path)
        validate_source_tables(
            results[i], run_id="run-8", account=f"account-{i}", instance_id=f"strategy-{i}"
        )
    with pytest.raises(ValueError, match="mismatched"):
        validate_source_tables(
            results[1], run_id="run-8", account="account-0", instance_id="strategy-0"
        )
    mixed = {**results[0], "fills": results[1]["fills"]}
    with pytest.raises(ValueError, match="mismatched"):
        validate_source_tables(mixed, run_id="run-8", account="account-0", instance_id="strategy-0")
    with pytest.raises(ValueError, match="mismatched"):
        validate_source_tables(
            results[0], run_id="another-run", account="account-0", instance_id="strategy-0"
        )
    missing = {**results[0], "ledger": results[0]["ledger"].replace_schema_metadata(None)}
    with pytest.raises(ValueError, match="missing"):
        validate_source_tables(
            missing, run_id="run-8", account="account-0", instance_id="strategy-0"
        )
    with pytest.raises(ValueError, match="requires"):
        validate_source_tables(
            {"orders": results[0]["orders"]},
            run_id="run-8",
            account="account-0",
            instance_id="strategy-0",
        )


def test_no_relabel_of_already_bound_source():
    tables = {name: pa.table({"x": []}) for name in ("orders", "fills", "ledger")}
    bound = bind_source_tables(tables, run_id="run", account="a", instance_id="s")
    with pytest.raises(ValueError, match="already attached"):
        bind_source_tables(bound, run_id="run", account="b", instance_id="s")


def test_eight_account_replay_publication_and_audit(tmp_path, configured, monkeypatch):
    import json
    from dataclasses import replace

    from joseph_mini import batch as batch_module
    from joseph_mini.batch_config import validate_batch_config
    from joseph_mini.batch_results import audit_results, read_results

    configured["accounts"] = [{"id": f"account-{i}", "initial_capital": 600_000} for i in range(8)]
    base = configured["strategies"][0]
    configured["strategies"] = [
        dict(base, id=f"strategy-{i}", accounts=[f"account-{i}"]) for i in range(8)
    ]
    config = validate_batch_config(configured)
    owners = {f"strategy-{i}": f"account-{i}" for i in range(8)}
    out = tmp_path / "eight"
    receipts = []
    batch_module.run_batch(
        config,
        base_dir=tmp_path,
        output=out,
        ownership_audit=True,
        ownership_receipt=receipts.append,
    )
    assert len(receipts) == 1
    run_id = receipts[0]
    result = read_results(out)
    assert result.run["result_ownership"]["run_id"] == run_id
    audited = audit_results(out, run_id=run_id, owners=owners)
    ids = [
        set(value.tables["orders"]["order_id"].to_pylist()) for value in audited.instances.values()
    ]
    assert all(ids) and set.intersection(*ids)
    assert len(audited.instances) == 8
    with pytest.raises(ValueError, match="mismatched"):
        audit_results(out, run_id=run_id, owners={**owners, "strategy-0": "account-1"})

    original_write = batch_module.write_results

    def swap_before_write(path, start, end, instances, **kwargs):
        changed = list(instances)
        changed[0] = replace(changed[0], days=changed[1].days)
        return original_write(path, start, end, changed, **kwargs)

    monkeypatch.setattr(batch_module, "write_results", swap_before_write)
    with pytest.raises(ValueError, match="replay source"):
        batch_module.run_batch(
            config, base_dir=tmp_path, output=tmp_path / "bad", ownership_audit=True
        )

    def remove_sources(path, start, end, instances, **kwargs):
        changed = [replace(item, source=None) for item in instances]
        return original_write(path, start, end, changed, **kwargs)

    monkeypatch.setattr(batch_module, "write_results", remove_sources)
    with pytest.raises(ValueError, match="source evidence required"):
        batch_module.run_batch(
            config, base_dir=tmp_path, output=tmp_path / "missing-source", ownership_audit=True
        )

    def mutate_nested_before_write(path, start, end, instances, **kwargs):
        nested = instances[0].days[0][1].physical_logical_ids
        nested["unexpected"] = "changed"
        return original_write(path, start, end, instances, **kwargs)

    monkeypatch.setattr(batch_module, "write_results", mutate_nested_before_write)
    with pytest.raises(ValueError, match="replay source"):
        batch_module.run_batch(
            config, base_dir=tmp_path, output=tmp_path / "nested", ownership_audit=True
        )
    monkeypatch.setattr(batch_module, "write_results", original_write)

    second = tmp_path / "second"
    second_receipts = []
    batch_module.run_batch(
        config,
        base_dir=tmp_path,
        output=second,
        ownership_audit=True,
        ownership_receipt=second_receipts.append,
    )
    assert second_receipts[0] != run_id
    audit_results(second, run_id=second_receipts[0], owners=owners)
    with pytest.raises(ValueError, match="run or instance"):
        audit_results(second, run_id=run_id, owners=owners)
    for name in ("orders", "fills", "ledger"):
        target = out / "strategy-0" / f"{name}.parquet"
        target.write_bytes((second / "strategy-0" / f"{name}.parquet").read_bytes())
    with pytest.raises(ValueError, match="mismatched"):
        audit_results(out, run_id=run_id, owners=owners)
    # Recreate the first run's original files in a later independent test below.
    for name, table in result.instances["strategy-0"].tables.items():
        pq.write_table(table, out / "strategy-0" / f"{name}.parquet")

    paths = [
        out / f"strategy-{i}" / f"{name}.parquet"
        for i in (0, 1)
        for name in ("orders", "fills", "ledger")
    ]
    data = [p.read_bytes() for p in paths]
    for i in range(3):
        paths[i].write_bytes(data[i + 3])
        paths[i + 3].write_bytes(data[i])
    with pytest.raises(ValueError, match="mismatched"):
        audit_results(out, run_id=run_id, owners=owners)
    for path, content in zip(paths, data, strict=True):
        path.write_bytes(content)
    path = paths[2]
    table = pq.read_table(path)
    pq.write_table(table.replace_schema_metadata(None), path)
    with pytest.raises(ValueError, match="missing"):
        audit_results(out, run_id=run_id, owners=owners)
    path.write_bytes(data[2])
    run_path = out / "run.json"
    run = json.loads(run_path.read_text())
    del run["result_ownership"]
    run_path.write_text(json.dumps(run))
    assert len(read_results(out).instances) == 8
    with pytest.raises(ValueError, match="requires replay source"):
        audit_results(out, run_id=run_id, owners=owners)
    run["result_ownership"] = {"version": 1, "run_id": run_id}
    run_path.write_text(json.dumps(run))
    audit_results(out, run_id=run_id, owners=owners)


pytest_plugins = ("test_named_accounts",)


def test_default_replay_is_stable_and_not_auditable(tmp_path, configured, monkeypatch):
    from joseph_mini import batch as batch_module
    from joseph_mini.batch_config import validate_batch_config
    from joseph_mini.batch_results import audit_results, read_results

    monkeypatch.setattr(batch_module, "uuid4", lambda: pytest.fail("default generated random ID"))
    config = validate_batch_config(configured)
    first, second = tmp_path / "default-one", tmp_path / "default-two"
    batch_module.run_batch(config, base_dir=tmp_path, output=first)
    batch_module.run_batch(config, base_dir=tmp_path, output=second)
    for path in first.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (second / path.relative_to(first)).read_bytes()
    assert "result_ownership" not in read_results(first).run
    with pytest.raises(ValueError, match="requires replay source"):
        audit_results(first, run_id="old", owners={"long": "a"})


@pytest.mark.parametrize("mode", ["direct", "rows", "swap", "values"])
def test_cross_owner_projection_rejected_before_publication(
    tmp_path, configured, monkeypatch, mode
):
    from joseph_mini import batch, batch_results
    from joseph_mini.batch_config import validate_batch_config

    configured["accounts"].append({"id": "b", "initial_capital": 600000})
    configured["strategies"].append(
        dict(configured["strategies"][0], id="second", accounts=["b"], params={"quantity": 2})
    )
    config = validate_batch_config(configured)
    original = batch._replay if mode == "direct" else batch_results._instance_rows
    seen = []

    def substitute(*args, **kwargs):
        current = original(*args, **kwargs)
        seen.append(current)
        if mode == "direct":
            return seen[0]
        if len(seen) == 2:
            assert current["orders"][0]["quantity"] == 2 and seen[0]["orders"][0]["quantity"] == 1
            if mode == "swap":
                return seen[0]
            if mode == "values":
                current["orders"][0]["quantity"] = 1
            else:
                current["orders"] = seen[0]["orders"]
        return current

    if mode == "direct":
        monkeypatch.setattr(batch, "_replay", substitute)
    else:
        monkeypatch.setattr(batch_results, "_instance_rows", substitute)
    out = tmp_path / "swapped"
    receipts = []
    with pytest.raises(ValueError, match="replay source"):
        batch.run_batch(
            config,
            base_dir=tmp_path,
            output=out,
            ownership_audit=True,
            ownership_receipt=receipts.append,
        )
    assert len(seen) == 2 and not receipts and not (out / "manifest.json").exists()


@pytest.mark.parametrize("mode", ["engine", "table", "all"])
def test_source_before_arrow_binding(tmp_path, configured, monkeypatch, mode):
    from joseph_mini import batch, batch_results
    from joseph_mini.batch_config import validate_batch_config

    configured["accounts"].append({"id": "b", "initial_capital": 600000})
    configured["strategies"].append(
        dict(configured["strategies"][0], id="second", accounts=["b"], params={"quantity": 2})
    )
    config = validate_batch_config(configured)
    seen = []
    if mode == "engine":
        replay = batch._run_direct_days

        def exchange(*args, **kwargs):
            seen.append(replay(*args, **kwargs))
            return seen[0]

        monkeypatch.setattr(batch, "_run_direct_days", exchange)
    else:
        bind = batch_results.bind_source_tables

        def swap(tables, **kwargs):
            seen.append(tables)
            if len(seen) == 2:
                if mode == "table":
                    tables["orders"] = seen[0]["orders"]
                else:
                    tables = seen[0]
            return bind(tables, **kwargs)

        monkeypatch.setattr(batch_results, "bind_source_tables", swap)
    receipts = []
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="replay source"):
        batch.run_batch(
            config,
            base_dir=tmp_path,
            output=out,
            ownership_audit=True,
            ownership_receipt=receipts.append,
        )
    assert len(seen) == 2 and not receipts and not (out / "manifest.json").exists()
