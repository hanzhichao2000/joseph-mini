"""Compare daily picks using independently admitted inputs and prior state.

The frozen-window adapter must provide these same inputs; it is not included here.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import CapabilityDeclaration, discover_batch_providers
from joseph_dal.coverage import CatalogCompleteness, Coverage, CoverageCell
from joseph_dal.preflight import PreflightResult, SourceSpec, preflight
from joseph_dal.universe import BundleBuilder, RolloverState, Rule, UniverseDeclaration, resolve
from joseph_dal.universe_filter import Resolved, admitted_catalog, admitted_observations
from joseph_dal_universe_futures import FuturesUniverseFilter

from joseph_mini.as_of import _trading_day
from joseph_mini.batch import _admit_cached, _calendar_days, _load_plugins, _merged_events


@dataclass(frozen=True)
class DailyInputs:
    catalog: PreflightResult
    observations: PreflightResult
    cutoff: datetime


@dataclass(frozen=True)
class PriorEvidence:
    states: tuple[RolloverState, ...]
    source_revision: str
    source_path: str
    as_of: date


def validate_prior(evidence: PriorEvidence, first_day: date, legacy_products: Mapping[str, str]):
    if evidence.as_of >= first_day:
        raise ValueError("prior state must predate the first replay session")
    states = evidence.states
    if len(states) != len(legacy_products) or {s.product for s in states} != set(
        legacy_products.values()
    ):
        raise ValueError("duplicate or missing prior states")
    if not re.fullmatch(r"[0-9a-f]{40}", evidence.source_revision) or not evidence.source_path:
        raise ValueError("independent prior state source required")
    if any(not s.current or any(day > evidence.as_of for day, _ in s.history) for s in states):
        raise ValueError("missing or future-dated prior state")


def fulla_prior(config, previous_session: date) -> PriorEvidence:
    """Independent legacy seed; this versioned config is not a data receipt.

    The historical DX config names IF and IC and oi v1 but contains no dates.
    The adapter independently validates the requested dates and admitted calendar.
    """
    if config.start != date(2020, 1, 1) or config.end != date(2026, 11, 30):
        raise ValueError("legacy fullA seed is scoped to the specified 2020 replay")
    if previous_session >= config.start:
        raise ValueError("seed must precede the configured replay")
    return PriorEvidence(
        (RolloverState("IF", "CFFEX.IF2001", ()), RolloverState("IC", "CFFEX.IC2001", ())),
        "37556826b3d5562879cddeefe22238305640b823",
        "strategies/session_breakout/batch.2020-if-ic.yaml",
        previous_session,
    )


def _clock(value):
    result = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(result, datetime) or result.utcoffset() is None:
        raise ValueError("missing or naive field clock")
    return result.astimezone(UTC)


def trace_daily_inputs(day, preceding, product, legacy_product, item, rows, filters):
    """Diagnose field and coordinate mismatch before classifying a selector result."""
    catalog, _ = admitted_catalog(
        item.catalog, CoverageCell("contract-catalog", preceding, product), item.cutoff
    )
    legacy = {}
    for row in rows:
        if str(row["day"])[:10] != preceding.isoformat() or row["product"] != legacy_product:
            continue
        symbol = row["symbol"]
        if symbol in legacy:
            raise ValueError(f"input mismatch {day} {product}: duplicate legacy row {symbol}")
        legacy[symbol] = row
    seen = set()
    fields = {"open_interest"}
    if "min_volume" in filters:
        fields.add("volume")
    cells = frozenset(
        CoverageCell("contract-observation", preceding, row["symbol"])
        for row in catalog
        if row["listing_date"] <= preceding and row["maturity_date"] >= day
    )
    observations, _ = admitted_observations(item.observations, cells) if cells else ([], ())
    obs = {row["symbol"]: row for row in observations}
    if len(obs) != len(observations):
        raise ValueError(f"input mismatch {day} {product}: duplicate observation")
    for row in catalog:
        symbol = row["symbol"]
        if symbol in seen or symbol not in legacy:
            raise ValueError(f"input mismatch {day} {product}: catalog coordinate {symbol}")
        seen.add(symbol)
        old = legacy[symbol]
        availability = old.get("availability") or {}
        for field in ("listing_date", "maturity_date"):
            expected = date.fromisoformat(str(old[field])[:10])
            modern = (row[field], _clock(row["field_known_at"][field]))
            prior = (expected, _clock(availability.get(field, old.get("known_at"))))
            if modern != prior:
                raise ValueError(
                    f"input mismatch {day} {product} {symbol}: {field} plugin={modern} legacy={prior}"
                )
        if symbol in obs:
            for field in fields:
                entry = obs[symbol][field]
                modern = (entry["value"], _clock(entry["known_at"]))
                prior = (old.get(field), _clock(availability.get(field, old.get("known_at"))))
                if modern != prior:
                    raise ValueError(
                        f"input mismatch {day} {product} {symbol}: {field} plugin={modern} legacy={prior}"
                    )
    if seen != set(legacy):
        raise ValueError(
            f"input mismatch {day} {product}: legacy-only {sorted(set(legacy) - seen)}"
        )


def reconcile_offline(
    config,
    *,
    calendar_start: date,
    legacy_products: Mapping[str, str],
    prior: PriorEvidence,
    pinned_inputs: Mapping[str, tuple[Path, ...]],
    manifests: Mapping[str, Mapping[str, Any]],
    expected_window: str,
    expected_authority: str,
    offline_config: Mapping[str, str],
    work_dir: Path,
    trusted_local_providers=None,
):
    """Run the %1 comparison from explicitly retained revisions or replay manifests.

    The caller supplies exact pins after the measurement owner releases the window.
    This uses strict-local admission only; the production *1 rule is not comparable.
    """
    start, end = config.start, config.end
    if start is None or end is None or calendar_start >= start:
        raise ValueError("explicit replay dates and earlier calendar prefix required")
    modules, _ = _load_plugins(config.plugins)
    providers = discover_batch_providers(
        modules, offline_config=offline_config, trusted_local_providers=trusted_local_providers
    )
    capabilities = {
        "trading_calendar",
        "index-bars-5m",
        "contract-day",
        "contract-catalog",
        "contract-observation",
    }
    if set(pinned_inputs) | set(manifests) != capabilities or set(pinned_inputs) & set(manifests):
        raise ValueError("one retained pin or manifest required for every input capability")
    if (
        any(not roots for roots in pinned_inputs.values())
        or not expected_window
        or not expected_authority
    ):
        raise ValueError("nonempty retained pins and common source identities required")
    admission_cache = {}
    identities = set()

    def admit_cells(capability, cells):
        _, result = _admit_cached(
            config,
            capability,
            cells,
            providers,
            admission_cache,
            work_dir=work_dir / capability,
            cache_dir=None,
            manifests=manifests,
            revisions=pinned_inputs.get(capability, ()),
            allow_manifest_subset=True,
        )
        for scoped in result.revisions:
            record = scoped.revision.record
            identities.add((capability, record.source, record.revision_id, record.content_digest))
        if capability in {"contract-day", "contract-catalog", "contract-observation"}:
            for scoped in result.revisions:
                payload = json.loads(scoped.revision.read_bytes(f"{capability}.json"))
                if (payload.get("window_revision"), payload.get("authority_sha256")) != (
                    expected_window,
                    expected_authority,
                ):
                    raise ValueError(f"input lineage mismatch: {capability}")
        return result

    calendar_cells = {
        CoverageCell("trading_calendar", calendar_start + timedelta(days=n), None)
        for n in range((end - calendar_start).days + 1)
    }
    calendar_admission = admit_cells("trading_calendar", calendar_cells)
    calendar = tuple(
        sorted(
            _calendar_days(
                row
                for _, row in _merged_events("trading_calendar", calendar_admission, calendar_cells)
            )
        )
    )
    days = tuple(day for day in calendar if start <= day <= end)
    if not days or not any(day < days[0] for day in calendar):
        raise ValueError("calendar missing replay sessions or prior session")
    validate_prior(prior, days[0], legacy_products)
    if prior.as_of > calendar[calendar.index(days[0]) - 1]:
        raise ValueError("prior evidence postdates the previous admitted session")
    if (
        start == date(2020, 1, 1)
        and end == date(2026, 11, 30)
        and (
            legacy_products != {"CFFEX.IF": "IF", "CFFEX.IC": "IC"}
            or prior != fulla_prior(config, calendar[calendar.index(days[0]) - 1])
        )
    ):
        raise ValueError("fullA requires the pinned independent DX prior state")
    filters = config.universe.filters.get("futures", {}) if config.universe else {}
    plugin = FuturesUniverseFilter()
    inputs, contract_rows = {}, []
    for day in days:
        preceding = calendar[calendar.index(day) - 1]
        for product, legacy_product in legacy_products.items():
            clock_cell = CoverageCell("index-bars-5m", day, legacy_product)
            clock_result = admit_cells("index-bars-5m", {clock_cell})
            events = _merged_events("index-bars-5m", clock_result, {clock_cell})
            try:
                first = next(
                    (
                        (stamp, row)
                        for stamp, row in events
                        if _trading_day(row.get("day"), "index-bars-5m") == day
                    ),
                    None,
                )
            finally:
                events.close()
            if first is None or first[0].utcoffset() is None:
                raise ValueError(f"backend clock gap {day} {product}")
            cutoff = first[0]
            contract_cell = CoverageCell("contract-day", preceding, legacy_product)
            contract_result = admit_cells("contract-day", {contract_cell})
            day_rows = [
                row for _, row in _merged_events("contract-day", contract_result, {contract_cell})
            ]
            if not day_rows:
                raise ValueError(f"backend contract-day gap {day} {product}")
            contract_rows.extend(day_rows)
            catalog_cell = CoverageCell("contract-catalog", preceding, product)
            catalog = admit_cells("contract-catalog", {catalog_cell})
            demand = plugin.observation_demand(day, preceding, catalog, cutoff, f"{product}%1")
            if not demand.items:
                raise ValueError(f"backend observation gap {day} {product}: no candidates")
            observations = admit_cells("contract-observation", demand.items)
            item = DailyInputs(catalog, observations, cutoff)
            trace_daily_inputs(day, preceding, product, legacy_product, item, day_rows, filters)
            inputs[day, product] = item
    compare_daily_picks(
        calendar=calendar,
        days=days,
        products=tuple(legacy_products),
        inputs=inputs,
        contract_rows=contract_rows,
        prior_state=prior.states,
        filters=filters,
        legacy_products=legacy_products,
    )
    return {
        "window_revision": expected_window,
        "authority_sha256": expected_authority,
        "revisions": tuple(sorted(identities)),
        "prior": prior,
        "cutoffs": {key: value.cutoff for key, value in inputs.items()},
    }


def compare_daily_picks(
    *,
    calendar: Sequence[date],
    days: Sequence[date],
    products: Sequence[str],
    inputs: Mapping[tuple[date, str], DailyInputs],
    contract_rows: Sequence[Mapping],
    prior_state: Sequence[RolloverState],
    filters: Mapping,
    legacy_products: Mapping[str, str] | None = None,
) -> None:
    """Assert %1 against the legacy decision for every requested coordinate.

    Calendar, rows and prior state come from the caller's admitted, pinned inputs;
    the cutoff is the actual daily visibility boundary, not an inferred timestamp.
    """
    calendar = tuple(calendar)
    if not days or not products or tuple(sorted(set(calendar))) != calendar:
        raise ValueError("nonempty coordinates and ordered unique calendar required")
    if tuple(days) != tuple(sorted(set(days))) or len(set(products)) != len(products):
        raise ValueError("ordered unique days and unique products required")
    if tuple(days) != calendar[calendar.index(days[0]) : calendar.index(days[-1]) + 1]:
        raise ValueError("replay days must include every intervening trading session")
    if set(inputs) != {(day, product) for day in days for product in products}:
        raise ValueError("daily admitted inputs must cover exactly the requested coordinates")
    legacy_products = legacy_products or {product: product for product in products}
    if set(legacy_products) != set(products) or len(set(legacy_products.values())) != len(products):
        raise ValueError("one distinct legacy product per selector required")
    if len(prior_state) != len(products) or {state.product for state in prior_state} != set(
        legacy_products.values()
    ):
        raise ValueError("independent prior state required for every product")
    if set(filters) - {"min_volume", "min_open_interest", "min_days_before_expiry"}:
        raise ValueError("unsupported filter")
    rule = Rule(
        name="oi",
        version="1",
        metric="open_interest",
        ratio=None,
        min_volume=filters.get("min_volume"),
        min_open_interest=filters.get("min_open_interest"),
        min_days_before_expiry=filters.get("min_days_before_expiry"),
    )
    plugin = FuturesUniverseFilter()
    previous = {product: None for product in products}
    differences = []
    builder = BundleBuilder(calendar, prior_state)
    ordered_rows = sorted(contract_rows, key=lambda row: str(row["day"])[:10])
    row_offset = 0
    for day in days:
        index = calendar.index(day)
        if index == 0:
            raise ValueError(f"missing preceding session for {day}")
        preceding = calendar[index - 1]
        end = row_offset
        while (
            end < len(ordered_rows)
            and date.fromisoformat(str(ordered_rows[end]["day"])[:10]) <= preceding
        ):
            end += 1
        builder.add_rows(ordered_rows[row_offset:end])
        row_offset = end
        for product in products:
            item = inputs[day, product]
            if not isinstance(item.catalog, PreflightResult) or not isinstance(
                item.observations, PreflightResult
            ):
                raise TypeError(f"admitted inputs required for {day} {product}")
            if item.cutoff.utcoffset() is None:
                raise ValueError(f"naive cutoff for {day} {product}")
            result = plugin.resolve(
                day,
                preceding,
                {"catalog": item.catalog, "observations": item.observations, "cutoff": item.cutoff},
                f"{product}%1",
                "reconciliation",
                dict(filters),
            )
            bundle = builder.bundle(cutoff=item.cutoff, identity="reconciliation")
            resolution = resolve(
                UniverseDeclaration(products=[legacy_products[product]], rule=rule),
                bundle,
                cutoff=item.cutoff,
                previous=previous[product],
                trading_day=preceding,
            )
            previous[product] = resolution
            decision = resolution.decisions[0]
            if not isinstance(result, Resolved) or decision.gaps or result.contract != decision.new:
                differences.append(
                    f"{day} {product}: plugin={result!r}; bundle new={decision.new!r} gaps={decision.gaps!r}"
                )
    assert not differences, "daily reconciliation differences:\n" + "\n".join(differences)


class FixtureProvider:
    provider_id = "fixture"
    transports = ("file",)
    capabilities = tuple(
        CapabilityDeclaration(
            capability_id=name, schema_version="1", source="fixture", history_mode="by_date"
        )
        for name in (
            "trading_calendar",
            "index-bars-5m",
            "contract-day",
            "contract-catalog",
            "contract-observation",
        )
    )
    source = "fixture"
    schema_version = "1"
    read_policy = "strict_local"

    @staticmethod
    def compatible(revision):
        return revision.record.schema_version == "1"

    @staticmethod
    def coverage(revision):
        data = json.loads(revision.read_bytes(f"{revision.record.capability_id}.json"))
        cells = frozenset(
            CoverageCell(data["capability"], date.fromisoformat(r["day"]), r["subject"])
            for r in data["rows"]
        )
        evidence = tuple(
            CatalogCompleteness(
                cell,
                revision.record.revision_id,
                revision.record.content_digest,
                datetime.fromisoformat(data["known_at"]),
            )
            for cell in cells
            if data["capability"] == "contract-catalog"
        )
        return Coverage(
            "fixture", "1", cells, True, complete=bool(evidence), catalog_completeness=evidence
        )

    @staticmethod
    def iter_events(revision, capability):
        data = json.loads(revision.read_bytes(f"{revision.record.capability_id}.json"))
        for row in data["rows"]:
            cell = CoverageCell(capability, date.fromisoformat(row["day"]), row["subject"])
            if capability == "contract-catalog":
                for field in ("listing_date", "maturity_date"):
                    row[field] = date.fromisoformat(row[field])
                row["known_at"] = datetime.fromisoformat(row["known_at"])
                row["field_known_at"] = {
                    k: datetime.fromisoformat(v) for k, v in row["field_known_at"].items()
                }
            elif capability == "contract-observation":
                for field in ("open_interest", "volume"):
                    row[field]["known_at"] = datetime.fromisoformat(row[field]["known_at"])
            yield cell, datetime.fromisoformat(row.get("timestamp", data["known_at"])), row


def admit(tmp_path, capability, rows, known_at):
    tmp_path.mkdir()
    data = json.dumps(
        {
            "capability": capability,
            "rows": rows,
            "known_at": known_at,
            "window_revision": "test-window",
            "authority_sha256": "test-authority",
        }
    ).encode()
    name = f"{capability}.json"
    (tmp_path / name).write_bytes(data)
    files = (RevisionFile(path=name, size=len(data), digest=hashlib.sha256(data).hexdigest()),)
    record = RevisionRecord(
        capability_id=capability,
        schema_version="1",
        source="fixture",
        revision_id=tmp_path.name,
        content_digest=RevisionRecord.compute_content_digest(capability, "1", "fixture", files),
        files=files,
    )
    (tmp_path / "receipt.json").write_text(record.to_json())
    cells = {
        CoverageCell(capability, date.fromisoformat(row["day"]), row["subject"]) for row in rows
    }
    return preflight(cells, SourceSpec(FixtureProvider(), revisions=(tmp_path,)))


def synthetic_inputs(tmp_path, *, mismatch=False, expired=False):
    calendar = tuple(date.fromisoformat(day) for day in ("2025-01-01", "2025-01-02", "2025-01-03"))
    product = "CFFEX.IF"
    rows = []
    inputs = {}
    for index, day in enumerate(calendar[1:]):
        prior = calendar[index]
        known = datetime(prior.year, prior.month, prior.day, 15, tzinfo=UTC).isoformat()
        catalog, observations = [], []
        for symbol, oi in (("CFFEX.IF2502", 200), ("CFFEX.IF2503", 100 if index == 0 else 300)):
            maturity = "2025-01-02" if expired and symbol.endswith("2503") else "2025-03-20"
            catalog.append(
                {
                    "day": prior.isoformat(),
                    "subject": product,
                    "symbol": symbol,
                    "product": product,
                    "listing_date": "2024-01-01",
                    "maturity_date": maturity,
                    "known_at": known,
                    "field_known_at": {
                        key: known for key in ("symbol", "product", "listing_date", "maturity_date")
                    },
                }
            )
            observations.append(
                {
                    "day": prior.isoformat(),
                    "subject": symbol,
                    "symbol": symbol,
                    "trading_date": prior.isoformat(),
                    "open_interest": {
                        "value": 1 if mismatch and index == 1 and oi == 300 else oi,
                        "known_at": known,
                    },
                    "volume": {"value": 50, "known_at": known},
                }
            )
            rows.append(
                {
                    "day": prior.isoformat(),
                    "symbol": symbol,
                    "product": product,
                    "listing_date": "2024-01-01",
                    "maturity_date": maturity,
                    "known_at": known,
                    "open_interest": oi,
                    "volume": 50,
                }
            )
        inputs[day, product] = DailyInputs(
            admit(tmp_path / f"cat{index}", "contract-catalog", catalog, known),
            admit(tmp_path / f"obs{index}", "contract-observation", observations, known),
            datetime(day.year, day.month, day.day, 1, tzinfo=UTC),
        )
    return {
        "calendar": calendar,
        "days": calendar[1:],
        "products": (product,),
        "inputs": inputs,
        "contract_rows": rows,
        "prior_state": (RolloverState(product, "CFFEX.IF2503", ()),),
        "filters": {"min_volume": 10},
    }


def test_reconciliation_uses_admitted_two_day_inputs(tmp_path):
    compare_daily_picks(**synthetic_inputs(tmp_path))


def test_reconciliation_reports_day_and_product(tmp_path):
    with pytest.raises(AssertionError, match="2025-01-03 CFFEX.IF"):
        compare_daily_picks(**synthetic_inputs(tmp_path, mismatch=True))


def test_expired_contract_semantics_are_reported(tmp_path):
    # %1 excludes an expired contract; the legacy rule without an expiry filter does not.
    with pytest.raises(AssertionError, match="2025-01-03 CFFEX.IF") as error:
        compare_daily_picks(**synthetic_inputs(tmp_path, expired=True))
    assert "CFFEX.IF2502" in str(error.value)
    assert "CFFEX.IF2503" in str(error.value)


def test_offline_adapter_admits_and_reconciles(tmp_path, monkeypatch):
    source = synthetic_inputs(tmp_path)
    known = "2024-12-31T00:00:00+00:00"
    calendar_rows = [
        {"day": day.isoformat(), "subject": None, "is_trading": True} for day in source["calendar"]
    ]
    admit(tmp_path / "calendar", "trading_calendar", calendar_rows, known)
    bars = [
        {"day": day.isoformat(), "subject": "IF", "timestamp": f"{day}T01:00:00+00:00"}
        for day in source["days"]
    ]
    admit(tmp_path / "clock", "index-bars-5m", bars, known)
    legacy_rows = [dict(row, product="IF", subject="IF") for row in source["contract_rows"]]
    admit(tmp_path / "legacy", "contract-day", legacy_rows, known)
    module = ModuleType("fixture_module")
    module.DAL_PROVIDERS = {"fixture": FixtureProvider}
    monkeypatch.setattr("joseph_mini.batch.import_module", lambda _: module)
    caps = (
        "trading_calendar",
        "index-bars-5m",
        "contract-day",
        "contract-catalog",
        "contract-observation",
    )
    config = SimpleNamespace(
        start=source["days"][0],
        end=source["days"][-1],
        plugins=["fixture_module"],
        universe=SimpleNamespace(filters={"futures": source["filters"]}),
        dal=SimpleNamespace(sources={cap: ["fixture"] for cap in caps}),
    )
    pins = {
        "trading_calendar": (tmp_path / "calendar",),
        "index-bars-5m": (tmp_path / "clock",),
        "contract-day": (tmp_path / "legacy",),
        "contract-catalog": (tmp_path / "cat0", tmp_path / "cat1"),
        "contract-observation": (tmp_path / "obs0", tmp_path / "obs1"),
    }
    prior = PriorEvidence(
        (RolloverState("IF", "CFFEX.IF2503", ()),),
        "a" * 40,
        "fixture-config",
        date(2024, 12, 31),
    )
    report = reconcile_offline(
        config,
        calendar_start=source["calendar"][0],
        legacy_products={"CFFEX.IF": "IF"},
        prior=prior,
        pinned_inputs=pins,
        manifests={},
        expected_window="test-window",
        expected_authority="test-authority",
        offline_config={},
        work_dir=tmp_path / "work",
        trusted_local_providers={"fixture": FixtureProvider},
    )
    assert len(report["revisions"]) == 7
    assert report["cutoffs"][source["days"][0], "CFFEX.IF"] == datetime(2025, 1, 2, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="input lineage mismatch: contract-day"):
        reconcile_offline(
            config,
            calendar_start=source["calendar"][0],
            legacy_products={"CFFEX.IF": "IF"},
            prior=prior,
            pinned_inputs=pins,
            manifests={},
            expected_window="test-window",
            expected_authority="different-authority",
            offline_config={},
            work_dir=tmp_path / "other-work",
            trusted_local_providers={"fixture": FixtureProvider},
        )


def test_prior_evidence_requires_unique_pre_window_states():
    state = RolloverState("IF", "CFFEX.IF2501", ())
    for evidence in (
        PriorEvidence((state, state), "a" * 40, "config", date(2024, 12, 31)),
        PriorEvidence((state,), "a" * 40, "config", date(2025, 1, 2)),
        PriorEvidence((state,), "", "config", date(2024, 12, 31)),
    ):
        with pytest.raises(ValueError):
            validate_prior(evidence, date(2025, 1, 2), {"CFFEX.IF": "IF"})


def test_input_trace_classifies_unequal_fields(tmp_path):
    source = synthetic_inputs(tmp_path, mismatch=True)
    day = source["days"][1]
    with pytest.raises(ValueError, match="input mismatch 2025-01-03 CFFEX.IF.*open_interest"):
        trace_daily_inputs(
            day,
            source["calendar"][1],
            "CFFEX.IF",
            "CFFEX.IF",
            source["inputs"][day, "CFFEX.IF"],
            source["contract_rows"],
            source["filters"],
        )


def test_input_trace_rejects_different_field_clocks(tmp_path):
    source = synthetic_inputs(tmp_path)
    day = source["days"][1]
    source["contract_rows"][-1]["availability"] = {"open_interest": "2025-01-02T16:00:00+00:00"}
    with pytest.raises(ValueError, match="input mismatch 2025-01-03 CFFEX.IF.*open_interest"):
        trace_daily_inputs(
            day,
            source["calendar"][1],
            "CFFEX.IF",
            "CFFEX.IF",
            source["inputs"][day, "CFFEX.IF"],
            source["contract_rows"],
            source["filters"],
        )


def test_fulla_seed_is_pinned_and_scoped():
    config = SimpleNamespace(start=date(2020, 1, 1), end=date(2026, 11, 30))
    seed = fulla_prior(config, date(2019, 12, 31))
    assert seed.source_revision == "37556826b3d5562879cddeefe22238305640b823"
    assert {state.product: state.current for state in seed.states} == {
        "IF": "CFFEX.IF2001",
        "IC": "CFFEX.IC2001",
    }
    with pytest.raises(ValueError, match="scoped"):
        fulla_prior(SimpleNamespace(start=date(2021, 1, 1), end=config.end), date(2019, 12, 31))
