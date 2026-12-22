from datetime import date

from joseph_dal.futures_universe import FuturesUniverseFilter
from joseph_dal.streaming import open_stream
from test_batch_weights import run
from test_replay_manifest_multiselector import manifest_case


def test_catalog_and_observations_expose_only_current_scope(tmp_path, monkeypatch):
    config, _ = manifest_case(tmp_path, monkeypatch)
    original_demand = FuturesUniverseFilter.observation_demand
    original_resolve = FuturesUniverseFilter.resolve
    observed = []

    import joseph_dal

    original_admit = joseph_dal.admit_capabilities
    admitted = []

    def track_admit(request):
        admitted.extend(
            capability
            for capability in request.demands
            if capability in ("future-contract-catalog", "contract-observation")
        )
        return original_admit(request)

    monkeypatch.setattr(joseph_dal, "admit_capabilities", track_admit)

    def check(result, expected):
        assert {row["day"] for row in result.manifest["demand"]} == {expected.isoformat()}
        assert all(cell.day == expected for rev in result.revisions for cell in rev.scope)
        stream = open_stream(result.revisions, result.manifest["capability_id"])
        try:
            rows = []
            while stream.peek() is not None:
                rows.append(stream.next())
        finally:
            stream.close()
        assert rows and all(row["day"] == expected.isoformat() for row in rows)
        assert all(
            row["day"] == expected.isoformat()
            for rev in result.manifest["revisions"]
            for row in rev["scope"]
        )

    def demand(self, day, previous, catalog, cutoff, selector):
        check(catalog, previous)
        observed.append(("demand", day, previous, selector))
        return original_demand(self, day, previous, catalog, cutoff, selector)

    def resolve(self, day, previous, inputs, selector, instance, options):
        check(inputs["catalog"], previous)
        check(inputs["observations"], previous)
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
    assert admitted.count("future-contract-catalog") == 1
    assert admitted.count("contract-observation") == 1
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
