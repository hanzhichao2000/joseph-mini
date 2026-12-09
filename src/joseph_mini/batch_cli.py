"""Installed command for batch replay."""

import argparse
import sys
from pathlib import Path

import yaml
from joseph_dal import ProviderDiscoveryError, discover_batch_providers

from joseph_mini.batch import BatchError, _load_plugins, run_batch
from joseph_mini.batch_config import ConfigError, load_config
from joseph_mini.runtime import bootstrap_context


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="joseph")
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser("batch", help="replay strategies from a JSON or YAML configuration")
    batch.add_argument("--path-config", required=True, type=Path)
    batch.add_argument("--dir-output", type=Path)
    batch.add_argument("--list-capabilities", action="store_true")
    batch.add_argument("--start")
    batch.add_argument("--end")
    batch.add_argument(
        "--prepare",
        action="store_true",
        help="allow input acquisition and publish replay manifests",
    )
    batch.add_argument(
        "--base-inputs", type=Path, help="extend previously prepared input manifests"
    )
    args = parser.parse_args(argv)
    if not args.list_capabilities and args.dir_output is None:
        parser.error("batch requires --dir-output unless --list-capabilities is set")
    try:
        if (args.start is None) != (args.end is None):
            raise ValueError("start and end must be supplied together")
        if args.base_inputs is not None and not args.prepare:
            raise ConfigError("--base-inputs requires --prepare")
        config = load_config(args.path_config, start=args.start, end=args.end)
    except ConfigError as exc:
        print(f"joseph batch: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, yaml.YAMLError, KeyboardInterrupt):
        print("joseph batch: cannot read or validate the configuration", file=sys.stderr)
        return 1

    try:
        modules, _ = _load_plugins(config.plugins)
        declarations = []
        reservations = set()
        for module in modules:
            for provider in getattr(module, "DAL_PROVIDERS", {}).values():
                for declaration in getattr(provider, "offline_declarations", ()):
                    declarations.append(declaration)
                    reservations.add((declaration.owner, f"JOSEPH_{declaration.owner.upper()}_"))
        context = bootstrap_context(declarations=declarations, reservations=sorted(reservations))
    except BatchError as exc:
        print(f"joseph batch: {exc}", file=sys.stderr)
        return 1
    except (ValueError, KeyboardInterrupt):
        print("joseph batch: runtime configuration failed", file=sys.stderr)
        return 1

    try:
        if args.list_capabilities:
            providers = discover_batch_providers(modules, offline_config=dict(context.values))
            for provider_id, provider in sorted(providers.items()):
                for capability, declaration in sorted(provider.capabilities.items()):
                    print(f"{capability}\t{provider_id}\t{declaration.schema_version}")
            return 0
        if args.prepare:
            print("joseph batch: preparing inputs; acquisition is allowed", file=sys.stderr)
        run_batch(
            config,
            base_dir=args.path_config.absolute().parent,
            output=args.dir_output,
            date_source="cli" if args.start is not None else "config",
            runtime=context,
            prepare=args.prepare,
            base_inputs=args.base_inputs,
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
