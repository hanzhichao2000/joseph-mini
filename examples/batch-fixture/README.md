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
JOSEPH_BATCH_FIXTURE_CALLS="$PWD/cold.calls" joseph batch --path-config config.yaml --dir-output cold/
JOSEPH_BATCH_FIXTURE_CALLS="$PWD/warm.calls" joseph batch --path-config config.yaml --dir-output warm/
```

`cold.calls` contains one construction, authentication, and data read. The warm
run leaves `warm.calls` absent. The credential is a fixture marker. Both
commands use the same configuration and DAL cache. To count credential file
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
