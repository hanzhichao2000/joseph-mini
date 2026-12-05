"""Installed command for batch replay."""

import argparse
import sys
from pathlib import Path

import yaml
from joseph_dal import ProviderDiscoveryError

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="joseph")
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser("batch", help="replay strategies from a JSON or YAML configuration")
    batch.add_argument("--path-config", required=True, type=Path)
    batch.add_argument("--dir-output", required=True, type=Path)
    batch.add_argument("--start")
    batch.add_argument("--end")
    args = parser.parse_args(argv)
    try:
        if (args.start is None) != (args.end is None):
            raise ValueError("start and end must be supplied together")
        config = load_config(args.path_config, start=args.start, end=args.end)
    except ConfigError as exc:
        print(f"joseph batch: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, yaml.YAMLError, KeyboardInterrupt):
        print("joseph batch: cannot read or validate the configuration", file=sys.stderr)
        return 1

    try:
        run_batch(
            config,
            base_dir=args.path_config.absolute().parent,
            output=args.dir_output,
            date_source="cli" if args.start is not None else "config",
        )
    except BatchError as exc:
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
    return 0
