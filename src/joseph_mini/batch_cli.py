"""Installed command for batch replay."""

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml
from joseph_dal import ProviderDiscoveryError

from joseph_mini.batch import BatchError, run_batch, runtime_context
from joseph_mini.batch_config import ConfigError, read_config, validate_batch_config
from joseph_mini.batch_progress import progress_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="joseph")
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser("batch", help="replay strategies from a JSON or YAML configuration")
    batch.add_argument("--path-config", required=True, type=Path)
    batch.add_argument("--dir-output", required=True, type=Path)
    batch.add_argument("--start")
    batch.add_argument("--end")
    batch.add_argument("--no-progress", action="store_true")
    batch.add_argument("--progress-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    log = logging.getLogger("joseph_mini")
    handler = None if log.hasHandlers() else logging.StreamHandler()
    if handler:
        log.addHandler(handler)
    level = log.level
    log.setLevel(logging.INFO)
    try:
        return _run(args)
    finally:
        log.setLevel(level)
        if handler:
            log.removeHandler(handler)
            handler.close()


def _run(args: argparse.Namespace) -> int:
    try:
        raw = read_config(args.path_config, start=args.start, end=args.end)
        config = validate_batch_config(raw)
    except NotImplementedError as exc:
        print(f"joseph batch: NotImplemented: {exc}", file=sys.stderr)
        return 1
    except ConfigError as exc:
        print(f"joseph batch: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, yaml.YAMLError, KeyboardInterrupt):
        print("joseph batch: cannot read or validate the configuration", file=sys.stderr)
        return 1

    try:
        if config.dal.memory is not None:
            raise BatchError("dal.memory providers cannot publish to an output directory")
        context = runtime_context(config)
    except (BatchError, ConfigError) as exc:
        print(f"joseph batch: {exc}", file=sys.stderr)
        return 1
    except (ValueError, KeyboardInterrupt):
        print("joseph batch: runtime configuration failed", file=sys.stderr)
        return 1

    enabled = not args.no_progress and not os.environ.get("CI")
    stream = (
        os.fdopen(os.dup(args.progress_fd), "w", buffering=1)
        if enabled and args.progress_fd is not None
        else None
    )
    display = None
    if enabled and stream is None and sys.stderr.isatty():
        try:
            from rich.console import Console
            from rich.live import Live

            display = Live(console=Console(stderr=True), transient=True)
            display.start()
        except ImportError:
            pass

    def update(phase: str, completed: int, total: int) -> None:
        if stream is not None:
            print(f"{phase} {completed} {total}", file=stream, flush=True)
        if display is not None:
            display.update(progress_text(phase, completed, total), refresh=True)

    succeeded = False
    try:
        run_batch(
            config,
            base_dir=args.path_config.absolute().parent,
            output=args.dir_output,
            date_source="cli" if args.start is not None else "config",
            runtime=context,
            progress=update if stream is not None or display is not None else None,
        )
        succeeded = True
    except (BatchError, ConfigError) as exc:
        print(f"joseph batch: {exc}", file=sys.stderr)
        return 1
    except ProviderDiscoveryError:
        print(
            "joseph batch: missing or invalid plugin registration, or duplicate ID", file=sys.stderr
        )
        return 1
    except (Exception, KeyboardInterrupt):  # noqa: BLE001
        print("joseph batch: execution or output publication failed", file=sys.stderr)
        return 1
    finally:
        if stream is not None:
            stream.close()
        if display is not None:
            display.stop()
            if succeeded:
                display.console.print("Batch complete")
    return 0
