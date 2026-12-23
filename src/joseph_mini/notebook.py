"""Small notebook facade over the installed Batch command and result contract."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import traceback
from collections import Counter
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from time import monotonic
from typing import Any

import yaml
from joseph_dal import parse_selector

from joseph_mini.batch_config import read_config
from joseph_mini.batch_progress import progress_text
from joseph_mini.batch_results import PublishedBatch, _ledger_owners
from joseph_mini.batch_results import read_results as _read_results
from joseph_mini.capabilities import SPOT_BAR

_SAFE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_PARAMS = {"lookback", "k", "threshold", "gross", "rebalance_interval", "unit"}


class _SafeTraceback:
    def _render_traceback_(self) -> list[str]:
        return [str(self)]


class NotebookConfigError(_SafeTraceback, ValueError):
    """A configuration error safe to display in a notebook."""


class NotebookRunError(_SafeTraceback, RuntimeError):
    """A run or result error safe to display in a notebook."""


@dataclass(frozen=True)
class Config:
    data: dict[str, Any]
    source: Path


@dataclass(frozen=True)
class Run:
    """A finished batch: its files under ``output``, or ``published`` in memory with no paths."""

    config: Config
    output: Path | None
    work: Path | None
    published: PublishedBatch | None = None


def load(path: str | Path, *, revisions_root: str | Path | None = None) -> Config:
    try:
        source = Path(path).resolve(strict=True)
        data = read_config(source)
        if not isinstance(data, dict) or not isinstance(data.get("dal"), dict):
            raise TypeError("invalid configuration")
        if revisions_root is not None:
            dal = dict(data["dal"])
            sources = dal.get("sources")
            if not isinstance(sources, dict) or not sources:
                raise ValueError("missing sources")
            if any(
                dal.get(key)
                for key in ("revisions", "expected_records", "replay_manifests", "cache_dir")
            ):
                raise ValueError("input bindings already exist")
            root = Path(revisions_root).expanduser().resolve(strict=True)
            revisions, expected = {}, {}
            for name in sources:
                if not isinstance(name, str) or not _SAFE.fullmatch(name) or name in {".", ".."}:
                    raise ValueError("invalid capability")
                revision = (root / name).resolve(strict=True)
                records = (root / "expected" / f"{name}.json").resolve(strict=True)
                if not revision.is_relative_to(root) or not records.is_relative_to(root):
                    raise ValueError("invalid revision path")
                if not revision.is_dir() or not records.is_file():
                    raise ValueError("missing revision data")
                revisions[name], expected[name] = [str(revision)], str(records)
            dal.update(revisions=revisions, expected_records=expected)
            data = {**data, "dal": dal}
        return Config(data, source)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        raise NotebookConfigError("Cannot load configuration or frozen inputs.") from None


def _public_name(value: Any) -> str:
    if not isinstance(value, str) or not _SAFE.fullmatch(value):
        raise ValueError("Invalid configuration identity.")
    return value


def _public_symbol(value: Any) -> str:
    if isinstance(value, str):
        try:
            product, _, _ = parse_selector(value)
        except ValueError:
            pass
        else:
            _public_name(product)
            return value
    return _public_name(value)


def show_config(config: Config) -> None:
    """Show grouped declarations without paths or unapproved parameters."""
    from datetime import date
    from math import isfinite
    from textwrap import wrap

    data = config.data
    groups: dict[str, list[str]] = {}
    try:
        dates = [date.fromisoformat(str(data[key])).isoformat() for key in ("start", "end")]
    except (KeyError, ValueError, TypeError):
        raise ValueError("Configuration requires valid start and end dates.") from None
    mode = _public_name(data.get("mode", "event"))
    groups["Run"] = [f"{dates[0]} to {dates[1]} · {mode}"]
    universe = data.get("universe", [])
    symbols = universe.get("symbols") if isinstance(universe, dict) else universe
    if isinstance(symbols, list) and symbols:
        groups["Universe"] = [", ".join(_public_symbol(item["symbol"]) for item in symbols)]
    dal = data.get("dal", {})
    actions = dal.get("corporate_actions") if isinstance(dal, dict) else None
    daily_actions = actions == {"source": SPOT_BAR}
    if isinstance(dal, dict) and isinstance(dal.get("sources"), dict):
        groups["Data sources"] = [
            f"{_public_name(name)}: {', '.join(_public_name(item) for item in providers)}"
            for name, providers in dal["sources"].items()
        ]
        if daily_actions and isinstance(actions, dict):
            groups["Data sources"].append(f"Corporate actions: {actions['source']}")
    if (
        data.get("decision_path") == "composed"
        and isinstance(universe, list)
        and isinstance(dal, dict)
        and daily_actions
        and data.get("execution", "immediate") == "immediate"
        and all(
            item.get("schedule", {}).get("at") == "trading_day_close"
            for item in data.get("strategies", [])
        )
    ):
        groups["Prices"] = ["Execution and valuation: raw close"]
        if data.get("factors") and all(f.get("inputs") == ["adj_close"] for f in data["factors"]):
            groups["Prices"].insert(
                0, "adj_close: raw close adjusted for distributions and share conversions"
            )
    gateway = data.get("trading_gateway", {})
    if isinstance(gateway, dict) and gateway.get("klass"):
        line = _public_name(gateway["klass"])
        params = gateway.get("params", {})
        if isinstance(params, dict):
            fee = params.get("commission_bp")
            if isinstance(fee, (int, float)) and not isinstance(fee, bool) and isfinite(fee):
                line += f" · commission_bp={fee}"
        groups["Trading gateway"] = [line]
    factor_ids = {_public_name(item["id"]) for item in data.get("factors", [])}
    for role in ("factors", "signal_generators", "strategies", "portfolios"):
        entries = data.get(role, [])
        if not isinstance(entries, list) or not entries:
            continue
        implementations: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        clocks: dict[str, list[str]] = {}
        mappings: list[str] = []
        for item in entries:
            name, klass = _public_name(item["id"]), _public_name(item["klass"])
            params = item.get("params", {})
            shown = []
            if isinstance(params, dict):
                for key in sorted(_PARAMS):
                    value = params.get(key)
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and isfinite(value)
                    ) or (key == "unit" and value in ("ratio", "percent")):
                        shown.append(f"{key}={value}")
                factor = params.get("factor")
                if isinstance(factor, str) and factor in factor_ids:
                    shown.append(f"factor={factor}")
            implementations.setdefault((klass, tuple(shown)), []).append(name)
            refs = []
            for key in ("portfolio", "signals", "factors", "instruments", "inputs"):
                value = item.get(key)
                if isinstance(value, str):
                    refs.append(f"{key}={_public_name(value)}")
                elif isinstance(value, list) and value:
                    refs.append(f"{key}={','.join(_public_name(v) for v in value)}")
            if role == "factors" and item.get("sampling") is not None:
                refs.append(f"sampling={_public_name(item['sampling'])}")
            auxiliary = item.get("auxiliary_signals")
            if auxiliary is not None:
                if not isinstance(auxiliary, dict):
                    raise ValueError("Invalid auxiliary signals.")
                for signal, columns in auxiliary.items():
                    if not isinstance(columns, list) or not columns:
                        raise ValueError("Invalid auxiliary signals.")
                    refs.append(
                        f"auxiliary_signals (read-only): {_public_name(signal)}="
                        + ",".join(_public_name(column) for column in columns)
                    )
            accounts = item.get("accounts")
            if isinstance(accounts, list) and accounts and accounts != [name]:
                refs.append(f"accounts={','.join(_public_name(v) for v in accounts)}")
            if refs:
                mappings.append(f"{name}: {'; '.join(refs)}")
            schedule = item.get("schedule")
            if isinstance(schedule, dict):
                at = _public_name(schedule.get("at"))
                every, once = (
                    schedule.get("every_trading_days"),
                    schedule.get("once_when_ready", False),
                )
                if type(once) is not bool:
                    raise ValueError("Invalid strategy schedule.")
                if at == "month_last_close" and every is None:
                    label = at
                elif at == "trading_day_close" and type(every) is int and every > 0:
                    label = f"{at}, every {every} trading days"
                else:
                    raise ValueError("Invalid strategy schedule.")
                if once:
                    label += ", once when ready"
                clocks.setdefault(label, []).append(name)
        lines = []
        for (klass, params), names in implementations.items():
            label = klass + (" (" + ", ".join(params) + ")" if params else "")
            lines.extend(
                wrap(
                    label + ": " + ", ".join(names),
                    width=105,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
        lines.extend(mappings)
        for clock, names in clocks.items():
            lines.append("Clock: " + clock)
            lines.extend(
                wrap(", ".join(names), width=100, break_long_words=False, break_on_hyphens=False)
            )
        groups[role] = lines
    try:
        from rich.console import Console
        from rich.tree import Tree
    except ImportError:
        print("Configuration")
        for group, lines in groups.items():
            print(group + ":")
            for line in lines:
                print("  " + line)
    else:
        tree = Tree("Configuration")
        for group, lines in groups.items():
            branch = tree.add(group)
            for line in lines:
                branch.add(line)
        Console(width=120).print(tree, markup=False, highlight=False)


def _display(progress: bool | None) -> Any:
    """One updatable notebook display for progress; None when the run cannot show it."""
    if progress is False or os.name != "posix" or os.environ.get("CI"):
        return None
    try:
        shell = import_module("IPython").get_ipython()
        if progress or getattr(shell, "kernel", None) is not None:
            return import_module("IPython.display").display("Batch: starting", display_id=True)
    except ImportError:
        pass
    return None


def run(config: Config, *, progress: bool | None = None) -> Run:
    dal = config.data.get("dal")
    if isinstance(dal, dict) and (
        config.data.get("plugins") or "providers" in dal or "memory" in dal
    ):
        from joseph_mini.batch import BatchError, _load_plugins, batch_sources, runtime_context
        from joseph_mini.batch_config import ConfigError, validate_batch_config

        try:
            validated = validate_batch_config(config.data)
            modules, _ = _load_plugins(
                validated.plugins, composed=validated.decision_path is not None
            )
            _, uncached = batch_sources(validated, modules, dict(runtime_context(validated).values))
        except (BatchError, ConfigError) as exc:
            raise NotebookRunError(f"Batch failed: {exc}") from None
        except ValueError:
            raise NotebookRunError("Batch failed: invalid provider configuration") from None
        if uncached:
            return _run_in_memory(config, progress)
    work = Path(tempfile.mkdtemp(prefix="joseph-batch-"))
    work.chmod(0o700)
    try:
        command = shutil.which("joseph")
        expected = Path(sys.executable).with_name("joseph")
        import joseph_mini

        origin = Path(str(joseph_mini.__file__)).resolve()
        site = Path(sysconfig.get_path("purelib")).resolve()
        if (
            command is None
            or Path(command).resolve() != expected.resolve()
            or not origin.is_relative_to(site)
        ):
            raise RuntimeError("installed command and kernel do not match")
        config_path = work / "batch.yaml"
        config_path.write_text(yaml.safe_dump(config.data, sort_keys=False), encoding="utf-8")
        config_path.chmod(0o600)
        env = {key: val for key, val in os.environ.items() if key != "PYTHONPATH"}
        started = monotonic()
        display_handle = _display(progress)
        progress = display_handle is not None
        read_fd, write_fd = os.pipe() if progress else (-1, -1)
        command_args = [
            command,
            "batch",
            "--path-config",
            str(config_path),
            "--dir-output",
            str(work / "output"),
        ]
        if progress:
            command_args.extend(["--progress-fd", str(write_fd)])
        else:
            command_args.append("--no-progress")
        try:
            with (
                (work / "stdout.log").open("w", encoding="utf-8") as stdout,
                (work / "stderr.log").open("w", encoding="utf-8") as stderr,
            ):
                process = subprocess.Popen(
                    command_args,
                    cwd=work,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    pass_fds=(write_fd,) if progress else (),
                )
                if progress:
                    os.close(write_fd)
                    write_fd = -1
                    with os.fdopen(read_fd, encoding="utf-8") as events:
                        read_fd = -1
                        for line in events:
                            match = re.fullmatch(
                                r"(validation|planning|admission|replay|publication) (\d+) (\d+)\n",
                                line,
                            )
                            if match and display_handle is not None:
                                phase, done, total = match.groups()
                                display_handle.update(progress_text(phase, int(done), int(total)))
                status = process.wait()
        finally:
            if read_fd >= 0:
                os.close(read_fd)
            if write_fd >= 0:
                os.close(write_fd)
        if status:
            if display_handle is not None:
                display_handle.update("Batch failed")
            raise RuntimeError(f"batch exited with status {status}")
        if display_handle is not None:
            display_handle.update(f"Batch complete · {monotonic() - started:.1f} s")
        return Run(config, work / "output", work)
    except (OSError, RuntimeError, yaml.YAMLError):
        (work / "diagnostic.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise NotebookRunError(f"Batch failed; inspect protected run {work.name}.") from None


def _run_in_memory(config: Config, progress: bool | None) -> Run:
    """Run a batch whose providers serve rows in memory; no file, log or directory is kept."""
    from joseph_mini.batch import BatchError, run_batch, runtime_context
    from joseph_mini.batch_config import ConfigError, validate_batch_config

    started = monotonic()
    display_handle = _display(progress)

    def update(phase: str, completed: int, total: int) -> None:
        display_handle.update(progress_text(phase, completed, total))

    try:
        validated = validate_batch_config(config.data)
        published = run_batch(
            validated,
            base_dir=config.source.parent,
            runtime=runtime_context(validated),
            progress=update if display_handle is not None else None,
        )
    except (BatchError, ConfigError) as exc:
        if display_handle is not None:
            display_handle.update("Batch failed")
        raise NotebookRunError(f"Batch failed: {exc}") from None
    except Exception as exc:  # noqa: BLE001
        if display_handle is not None:
            display_handle.update("Batch failed")
        raise NotebookRunError(
            f"Batch failed ({type(exc).__name__}); the in-memory run kept no files."
        ) from None
    if display_handle is not None:
        display_handle.update(f"Batch complete · {monotonic() - started:.1f} s")
    return Run(config, None, None, published)


def _action_summary(records: list[dict[str, Any]], result: PublishedBatch) -> list[str]:
    # One shared input revision, but an event can affect several funded accounts.
    sources = [item["identity"]["source_actions"] for item in records]
    counts = sources[0]
    keys = ("distributions", "conversions", "halts")
    if any(source != counts for source in sources) or any(
        type(counts[k]) is not int or counts[k] < 0 for k in keys
    ):
        raise ValueError("inconsistent daily action coverage")
    effects: Counter[str] = Counter()
    for instance in result.instances.values():
        for raw in instance.tables["daily"]["corporate_actions"].to_pylist():
            actions = json.loads(raw)
            if not isinstance(actions, list):
                raise TypeError("invalid corporate actions")
            effects.update(a["action"] for a in actions)
    return [
        "Source revision: " + ", ".join(f"{counts[k]} {k}" for k in keys),
        (
            f"Across accounts: {effects['dividend_accrued']} accruals, "
            f"{effects['dividend_paid']} payments, {effects['conversion']} conversions"
        ),
    ]


def read_results(run: Run, *, calendar: str) -> PublishedBatch:
    try:
        import exchange_calendars as xc  # type: ignore

        settings = run.config.data
        start, end = str(settings["start"]), str(settings["end"])
        sessions = [day.date() for day in xc.get_calendar(calendar, start=start, end=end).sessions]
        if not sessions:
            raise ValueError("empty calendar")
        if run.published is not None:
            result = run.published
        elif run.output is not None:
            result = _read_results(run.output)
        else:
            raise ValueError("run has no results")
        if result.manifest.get("status") != "complete" or result.run is None:
            raise ValueError("incomplete run")
        owners = {row["id"]: row["accounts"][0] for row in settings["strategies"]}
        if len(owners) != len(settings["strategies"]):
            raise ValueError("invalid ownership")
        records = result.run.get("strategies", [])
        owners = _ledger_owners(settings, owners, records)
        if len(set(owners.values())) != len(owners):
            raise ValueError("invalid ownership")
        if (
            len(records) != len(owners)
            or {row["instance_id"]: row["account"] for row in records} != owners
        ):
            raise ValueError("invalid strategy ownership")
        if set(result.instances) != set(owners):
            raise ValueError("incomplete instances")
        account_dates: dict[str, list[str]] = {}
        for row in result.run.get("account_daily", []):
            account_dates.setdefault(row["account"], []).append(row["trading_date"])
        if set(account_dates) != set(owners.values()):
            raise ValueError("incomplete accounts")
        expected = [day.isoformat() for day in sessions]
        for name, instance in result.instances.items():
            if (
                account_dates[owners[name]] != expected
                or instance.tables["daily"].column("trading_date").to_pylist() != sessions
            ):
                raise ValueError("incomplete calendar")
        summary = (
            _action_summary(records, result)
            if settings.get("dal", {}).get("corporate_actions")
            else []
        )
        account_word = "account" if len(owners) == 1 else "accounts"
        print(
            f"Results: {len(owners)} {account_word}, {len(sessions)} sessions; "
            f"run {run.work.name if run.work is not None else 'in memory'}"
        )
        for line in summary:
            print(line)
        return result
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        if run.work is None:
            raise NotebookRunError(
                "Batch results failed validation; the in-memory run kept no files."
            ) from None
        (run.work / "diagnostic.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise NotebookRunError(
            f"Batch results failed validation; inspect protected run {run.work.name}."
        ) from None


__all__ = [
    "Config",
    "Run",
    "load",
    "read_results",
    "run",
    "show_config",
]
