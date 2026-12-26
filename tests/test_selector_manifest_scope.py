import copy
from datetime import date

import yaml
from joseph_dal.daily_selection import DailyBars
from joseph_dal.futures_universe import FuturesUniverseFilter
from joseph_dal.streaming import open_stream
from test_batch_weights import env_builder, rows, run
from test_prepare_only_selector_deferred import install_v2_bundle


def test_catalog_and_observations_expose_only_current_scope(tmp_path, monkeypatch):
    bundle_plugin, sources = install_v2_bundle(monkeypatch)
    build = env_builder(tmp_path, monkeypatch)
    data = rows()
    config = build(data, sources=sources, universe=None)
    raw = yaml.safe_load(config.read_text())
    raw["plugins"].insert(0, bundle_plugin)
    raw["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    second = copy.deepcopy(raw["strategies"][0])
    second["id"] = "strategy-2"
    second["params"]["primary_instrument"] = "CFFEX.IF%2"
    raw["strategies"].append(second)
    raw["universe"] = {"plugins": ["futures"], "filters": {}}
    config.write_text(yaml.safe_dump(raw))

    original_demand = FuturesUniverseFilter.observation_demand
    original_resolve = FuturesUniverseFilter.resolve
    observed = []

    import joseph_dal

    original_admit = joseph_dal.admit_capabilities
    admitted = []

    def track_admit(request):
        admitted.extend(request.demands)
        return original_admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", track_admit)

    def check(result, expected):
        assert {row["day"] for row in result.manifest["demand"]} == {expected.isoformat()}
        assert all(cell.day == expected for rev in result.revisions for cell in rev.scope)
        stream = open_stream(result.revisions, result.manifest["capability_id"])
        try:
            rows_seen = []
            while stream.peek() is not None:
                rows_seen.append(stream.next())
        finally:
            stream.close()
        assert rows_seen and all(row["day"] == expected for row in rows_seen)

    def check_bars(bars, expected):
        assert isinstance(bars, DailyBars)
        assert bars._product.day == expected
        assert {cell.day for cell in bars._roster} == {expected}
        assert all(fact.row["day"] == expected for fact in bars._facts.values())

    def demand(self, day, previous, catalog, cutoff, selector, *args, **kwargs):
        check(catalog, previous)
        observed.append(("demand", day, previous, selector))
        return original_demand(self, day, previous, catalog, cutoff, selector, *args, **kwargs)

    def resolve(self, day, previous, inputs, selector, instance, options):
        check(inputs["catalog"], previous)
        check_bars(inputs["daily_bars"], previous)
        observed.append(("resolve", day, previous, selector))
        return original_resolve(self, day, previous, inputs, selector, instance, options)

    monkeypatch.setattr(FuturesUniverseFilter, "observation_demand", demand)
    monkeypatch.setattr(FuturesUniverseFilter, "resolve", resolve)
    output = run(tmp_path, config, "scoped")
    assert {(kind, day, selector) for kind, day, _, selector in observed} == {
        (kind, day, selector)
        for kind in ("demand", "resolve")
        for day in (date(2025, 1, 2), date(2025, 1, 3))
        for selector in ("CFFEX.IF%1", "CFFEX.IF%2")
    }
    assert admitted.count("future-contract-catalog") >= 1
    assert "contract-observation" not in admitted
    assert "future-bar" in admitted
    records = [
        p
        for p in output.manifest["instances"][0]["provenance"]
        if p.get("capability") == "future-contract-catalog"
    ]
    assert records
    days = {
        cell["day"] for record in records for rev in record["revisions"] for cell in rev["scope"]
    }
    assert {"2024-12-31", "2025-01-02"} <= days
