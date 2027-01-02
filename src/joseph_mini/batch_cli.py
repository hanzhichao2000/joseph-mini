"""Installed command for batch replay."""

import argparse
import json
import logging
import os
import sys
from contextlib import redirect_stdout
from datetime import date
from importlib.metadata import entry_points
from pathlib import Path

import yaml
from joseph_dal import ProviderDiscoveryError

from joseph_mini.batch import BatchError, run_batch, runtime_context
from joseph_mini.batch_config import ConfigError, read_config, validate_batch_config
from joseph_mini.batch_progress import progress_text
from joseph_mini.batch_tick_checkpoint import TickCheckpoint


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "ray":
        return _ray_main(argv[1:])
    parser = argparse.ArgumentParser(prog="joseph")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ray", help="run the optional Ray extension")
    batch = commands.add_parser("batch", help="replay strategies from a JSON or YAML configuration")
    batch.add_argument("--path-config", required=True, type=Path)
    batch.add_argument("--dir-output", type=Path)
    batch.add_argument("--prepare-only", action="store_true")
    cut = batch.add_mutually_exclusive_group()
    cut.add_argument("--checkpoint-after", type=date.fromisoformat, metavar="YYYY-MM-DD")
    cut.add_argument("--checkpoint-after-ticks", type=int, metavar="N")
    batch.add_argument("--checkpoint-file", type=Path)
    batch.add_argument("--resume-from", type=Path)
    batch.add_argument("--start")
    batch.add_argument("--end")
    batch.add_argument("--no-progress", action="store_true")
    batch.add_argument("--progress-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.checkpoint_after_ticks is not None and args.checkpoint_after_ticks <= 0:
        batch.error("--checkpoint-after-ticks must be positive")
    if (args.checkpoint_file is None) != (
        args.checkpoint_after is None and args.checkpoint_after_ticks is None
    ):
        batch.error("supply --checkpoint-file with one checkpoint boundary")
    if args.checkpoint_file and (args.resume_from or args.dir_output or args.prepare_only):
        batch.error("checkpoint capture cannot be combined with resume, output or preparation")
    if args.resume_from and args.prepare_only:
        batch.error("resume cannot be combined with preparation")
    if args.prepare_only and args.dir_output is not None:
        batch.error("--dir-output cannot be combined with --prepare-only")
    if not args.prepare_only and not args.checkpoint_file and args.dir_output is None:
        batch.error("--dir-output is required unless --prepare-only is set")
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


def _ray_main(argv: list[str]) -> int:
    try:
        plugins = list(entry_points(group="joseph.ray", name="cli"))
        if not plugins:
            print(
                "joseph ray: install the optional Ray extension to use this command",
                file=sys.stderr,
            )
            return 1
        if len(plugins) != 1:
            print("joseph ray: multiple CLI extensions are installed", file=sys.stderr)
            return 1
        main = plugins[0].load()
        if not callable(main):
            raise TypeError("extension entry point is not callable")
        result = main(argv)
        if type(result) is not int:
            raise TypeError("extension must return an integer")
        return result
    except Exception:  # noqa: BLE001
        print("joseph ray: extension failed to load or run", file=sys.stderr)
        return 1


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
        context = runtime_context(config)
    except (BatchError, ConfigError) as exc:
        print(f"joseph batch: {exc}", file=sys.stderr)
        return 1
    except (ValueError, KeyboardInterrupt):
        print("joseph batch: runtime configuration failed", file=sys.stderr)
        return 1

    enabled = not args.no_progress and not args.prepare_only and not os.environ.get("CI")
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
        if args.prepare_only:
            with redirect_stdout(sys.stderr):
                report = run_batch(
                    config,
                    base_dir=args.path_config.absolute().parent,
                    output=None,
                    date_source="cli" if args.start is not None else "config",
                    runtime=context,
                    progress=None,
                    prepare_only=True,
                )
            stages = report.get("stages", []) if isinstance(report, dict) else []
            ok = (
                isinstance(report, dict)
                and report.get("status") == "prepared"
                and all(
                    stage.get("status") in {"completed", "deferred", "skipped"} for stage in stages
                )
            )
            payload = report if isinstance(report, dict) else {"status": "failed"}
            print(json.dumps(payload, sort_keys=True))
            lake = payload.get("lake", {})
            if lake.get("reported_gap_cells"):
                gaps = lake["reported_gap_cells"]
                cell = gaps[0]
                capability = cell["capability_id"]
                print(
                    f"{lake['status']}. Missing cells: {len(gaps)}. "
                    f"First gap: provider={lake['gap_providers'][capability]} "
                    f"capability={capability} day={cell['day']} symbol={cell['symbol']} "
                    f"interval={cell.get('interval', 'unspecified')}. "
                    "Review lake.gap_requests and run joseph-dal-lake backfill-plan "
                    "with the verified request and library. No automatic Lake acquisition.",
                    file=sys.stderr,
                )
            dispatches = payload.get("source_counters", {}).get("dispatches", 0)
            if dispatches:
                print(
                    f"WARNING: Preflight DAL acquisition dispatches: {dispatches}", file=sys.stderr
                )
            if payload.get("error"):
                print(f"joseph batch: {payload['error']}", file=sys.stderr)
            succeeded = ok
            return 0 if ok else 1
        checkpoint = None
        if args.checkpoint_file:
            checkpoint = TickCheckpoint(
                args.checkpoint_file,
                after=args.checkpoint_after,
                after_ticks=args.checkpoint_after_ticks,
            )
        elif args.resume_from:
            checkpoint = TickCheckpoint(args.resume_from)
        run_batch(
            config,
            tick_checkpoint=checkpoint,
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
                display.console.print(
                    "Checkpoint saved" if args.checkpoint_file else "Batch complete"
                )
    return 0
