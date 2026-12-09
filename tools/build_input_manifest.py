"""Build a strict replay manifest from a JSON array of exact coverage cells."""

import argparse
import importlib
import json
from datetime import date
from pathlib import Path

from joseph_dal import CoverageCell
from joseph_dal.batch import discover_batch_providers

from joseph_mini.input_manifest import build_input_manifest
from joseph_mini.runtime import bootstrap_context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", action="append", required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--capability", required=True)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--demand", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    modules = [importlib.import_module(name) for name in args.plugin]
    declarations = [
        item
        for module in modules
        for provider in getattr(module, "DAL_PROVIDERS", {}).values()
        for item in getattr(provider, "offline_declarations", ())
    ]
    reservations = sorted({(d.owner, f"JOSEPH_{d.owner.upper()}_") for d in declarations})
    context = bootstrap_context(declarations=declarations, reservations=reservations)
    providers = discover_batch_providers(modules, offline_config=dict(context.values))
    rows = json.loads(args.demand.read_text(encoding="utf-8"))
    cells = [
        CoverageCell(row["capability_id"], date.fromisoformat(row["day"]), row["symbol"])
        for row in rows
    ]
    manifest = build_input_manifest(
        args.cache_dir,
        args.provider,
        args.capability,
        cells,
        work_dir=args.work_dir,
        providers=providers,
    )
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
