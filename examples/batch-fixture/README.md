# Installed Batch example

Install Mini and its DAL dependency in the environment running the command. Make
the `batch_fixture` module importable by installing this fixture directory with
`python -m pip install path/to/batch-fixture` or by adding its absolute path to
`PYTHONPATH`. Both use `plugins: [batch_fixture]`. Run the installed command
from a temporary directory, outside the checkouts.

```sh
cp /path/to/batch-fixture/{config.yaml,rows.json} .
export JOSEPH_BATCH_FIXTURE_DATA="$PWD/rows.json"
export XDG_CONFIG_HOME="$PWD/example-config"
mkdir -p "$XDG_CONFIG_HOME/joseph"
(umask 077 && printf 'JOSEPH_FIXTURE_MARKER=local-sample\n' > "$XDG_CONFIG_HOME/joseph/.env")
JOSEPH_BATCH_FIXTURE_CALLS="$PWD/cold.calls" joseph batch --path-config config.yaml --dir-output cold/ --start 2025-01-02 --end 2025-01-03
JOSEPH_BATCH_FIXTURE_CALLS="$PWD/warm.calls" joseph batch --path-config config.yaml --dir-output warm/ --start 2025-01-02 --end 2025-01-03
```

Each strategy explicitly binds `accounts: [main]`. To check a rejected
binding without reading data, create a copy with an unknown account and run it
with a fresh output directory:

```sh
python -c 'import yaml; p=yaml.safe_load(open("config.yaml")); p["strategies"][0]["accounts"]=["missing"]; open("invalid.yaml", "w").write(yaml.safe_dump(p))'
JOSEPH_BATCH_FIXTURE_CALLS="$PWD/invalid.calls" joseph batch --path-config invalid.yaml --dir-output invalid/ --start 2025-01-02 --end 2025-01-03
```

The second command exits nonzero, without creating `invalid/` or `invalid.calls`.
The old singular `account` field and an omitted strategy account binding are rejected;
replace either with `accounts: [main]`. Multiple valid account IDs in one
strategy are not implemented. Separate account IDs isolate independent runs;
strategies sharing an account use that account's budget. The cash adapter's
averaging of separate strategies is distinct from a composite strategy producing
one combined target; the fixture does not validate composite order netting.

`cold.calls` contains one construction, authentication, and data read. The warm
run leaves `warm.calls` absent. The credential is a fixture marker. Both
commands use the same date-free configuration, the same command-line dates and the DAL cache;
the example strategy opts into calendar planning, so its sessions come from the fixture calendar. To count credential file
opens on Linux, prefix each command with `strace -e trace=openat -o cold.opens`
or the corresponding warm log, and count opens of `.env`.

Use the reader to verify equality, provenance, and the two distinct instances.

```python
from pathlib import Path
from joseph_mini.batch_results import read_results

cold = read_results(Path("cold"))
warm = read_results(Path("warm"))
assert cold == warm
assert list(cold.instances) == ["strategy-1", "strategy-2"]
assert all(entry.summary["fill_count"] > 0 for entry in cold.instances.values())
```

## Intraday callback

With the same environment and fixture data as above, run the single-strategy
configuration in a fresh directory for a cold start.

```sh
cp /path/to/batch-fixture/intraday.yaml .
joseph batch --path-config intraday.yaml --dir-output first --start 2025-01-02 --end 2025-01-03
joseph batch --path-config intraday.yaml --dir-output repeat --start 2025-01-02 --end 2025-01-03
```

At 06:55 UTC on January 2 the strategy requests one contract. The next bar
fills that order. At 07:00 UTC the callback sees the fill and the long position
and reduces its target to 0.5. The reduction fills on the first bar of January 3.
The strategy records the observed fill IDs and long quantity in each decision.

```python
import json
from pathlib import Path
from joseph_mini.batch_results import read_results

first = read_results(Path("first"))
assert first == read_results(Path("repeat"))
tables = first.instances["strategy-1"].tables
decisions = tables["decisions"].to_pylist()
fills = tables["fills"].to_pylist()
assert [row["target_quantity"] for row in decisions] == [1, 0.5, 0.5, 0.5]
assert json.loads(decisions[0]["payload"])["observed_fill_ids"] == []
assert json.loads(decisions[1]["payload"]) == {
    "long": 1, "observed_fill_ids": [fills[0]["fill_id"]]
}
```
