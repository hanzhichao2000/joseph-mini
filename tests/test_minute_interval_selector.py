"""Selector, window and pinned admission demand the clock's minute interval."""

import json
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml
from joseph_dal.coverage import CoverageCell
from joseph_dal.verify import admit_receipt_file
from test_batch_weights import default_sources, env_builder, rows, run
from weight_stub import ZONE, WeightStub


def patch_minute_clock(monkeypatch, interval):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples" / "batch-fixture")
    )
    import batch_fixture

    def cell(capability, row):
        minute = capability in {"spot-bar-minute", "future-bar-minute"}
        return CoverageCell(
            capability,
            date.fromisoformat(row["day"]),
            row["subject"],
            row.get("interval", 5) if minute else None,
        )

    def demands(self, start, end):
        return [
            CoverageCell("future-bar-minute", day, product, interval)
            for day in self.sessions
            for product in self.products
        ]

    def decide(self, as_of, view):
        rows_seen = [
            row
            for row in view.rows("future-bar-minute")
            if row["symbol"] == "CFFEX.IF2502" and datetime.fromisoformat(row["timestamp"]) == as_of
        ]
        calls = self._clock_calls.get(as_of, 0)
        self._clock_calls[as_of] = calls + 1
        if calls >= len(rows_seen):
            return []
        day = date.fromisoformat(rows_seen[calls]["day"])
        index = sum(record["trading_date"] == day for record in self.decisions)
        self.decisions.append(
            {
                "decision_id": f"{day.isoformat()}#{index}",
                "trading_date": day,
                "timestamp": as_of.astimezone(ZONE).replace(tzinfo=None),
                "symbol": rows_seen[calls]["subject"],
                "weight": self.weight,
                "inputs": {},
            }
        )
        return [(rows_seen[calls]["subject"], self.weight)]

    monkeypatch.setattr(batch_fixture.FixtureProvider, "supported_intervals", (1, 5))
    monkeypatch.setattr(batch_fixture, "_cell", cell)
    monkeypatch.setattr(WeightStub, "clock", "future-bar-minute")
    monkeypatch.setattr(WeightStub, "demands", demands)
    monkeypatch.setattr(WeightStub, "decide", decide)

    def data():
        rows_out = rows()
        for row in rows_out["future-bar-minute"]:
            row["interval"] = interval
        for row in rows_out["future-contract-catalog"]:
            row["field_known_at"].setdefault("symbol", row["known_at"])
        return rows_out

    return data


def demanded_intervals(result):
    return {
        cell["interval"]
        for entry in result.manifest["instances"][0]["provenance"]
        if entry["capability"] == "future-bar-minute"
        for revision in entry["revisions"]
        for cell in revision["scope"]
    }


def _window_manifests(tmp_path: Path, seed_result, cache: Path) -> dict[str, str]:
    rev_records = {}
    for path in cache.rglob("receipt.json"):
        record = admit_receipt_file(path.parent, path.name).record
        rev_records[record.revision_id] = (path.parent, record)
    scopes: dict[str, dict] = {}
    for inst in seed_result.manifest["instances"]:
        for entry in inst.get("provenance", []):
            for rev in entry["revisions"]:
                cell_map = scopes.setdefault(rev["revision_id"], {})
                for cell in rev["scope"]:
                    key = (cell["day"], cell.get("symbol") or "", cell.get("interval"))
                    cell_map[key] = cell
    paths = {}
    by_cap: dict[str, list[str]] = {}
    for rev_id, (_, record) in rev_records.items():
        by_cap.setdefault(record.capability_id, []).append(rev_id)
    for cap, rev_ids in by_cap.items():
        revisions = []
        demand: dict = {}
        for rev_id in rev_ids:
            root, record = rev_records[rev_id]
            scope = list(scopes.get(rev_id, {}).values())
            revisions.append(
                {
                    "root": str(root),
                    "record": json.loads(record.to_json()),
                    "scope": scope,
                }
            )
            for cell in scope:
                key = (cell["day"], cell.get("symbol") or "", cell.get("interval"))
                demand[key] = cell
        manifest = {
            "status": "success",
            "source": revisions[0]["record"]["source"],
            "schema_version": revisions[0]["record"]["schema_version"],
            "capability_id": cap,
            "revisions": revisions,
            "demand": list(demand.values()),
        }
        dest = tmp_path / f"{cap}.manifest.json"
        dest.write_text(json.dumps(manifest), encoding="utf-8")
        paths[cap] = str(dest)
    return paths


@pytest.mark.parametrize("interval", [1, 5])
@pytest.mark.parametrize("mode", ["selector", "window", "pinned"])
def test_selector_paths_admit_and_replay_the_clock_interval(tmp_path, monkeypatch, mode, interval):
    data = patch_minute_clock(monkeypatch, interval)
    build = env_builder(tmp_path, monkeypatch)
    if mode == "selector":
        from test_prepare_only_selector_deferred import install_v2_bundle

        bundle_plugin, sources = install_v2_bundle(monkeypatch)
        path = build(data(), sources=sources, universe=None)
        config = yaml.safe_load(path.read_text())
        config["plugins"].insert(0, bundle_plugin)
        config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
        config["universe"] = {"plugins": ["futures"], "filters": {}}
        path.write_text(yaml.safe_dump(config))
        result = run(tmp_path, path, "target")
    else:
        path = build(data(), sources=default_sources(), universe=None)
        seed = run(tmp_path, path, "seed")
        cache = tmp_path / "seed-work" / "cache"
        roots = {}
        for receipt in cache.rglob("receipt.json"):
            record = admit_receipt_file(receipt.parent, receipt.name).record
            roots.setdefault(record.capability_id, []).append(str(receipt.parent))
        config = yaml.safe_load(path.read_text())
        config["dal"]["sources"] = {c: s for c, s in config["dal"]["sources"].items() if c in roots}
        config["dal"].pop("cache_dir", None)
        if mode == "pinned":
            config["dal"]["revisions"] = roots
        else:
            config["dal"]["replay_manifests"] = _window_manifests(tmp_path, seed, cache)
        path.write_text(yaml.safe_dump(config))
        result = run(tmp_path, path, "target")
    assert demanded_intervals(result) == {interval}
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0
