"""Compare daily picks from strictly admitted inputs and an explicit replay seed."""

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Literal

import pytest
import yaml
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal import CapabilityDeclaration, discover_batch_providers
from joseph_dal.coverage import CatalogCompleteness, Coverage, CoverageCell
from joseph_dal.preflight import PreflightResult, SourceSpec, preflight
from joseph_dal.streaming import ScopedRevision
from joseph_dal.universe import BundleBuilder, RolloverState, Rule, UniverseDeclaration, resolve
from joseph_dal.universe_filter import Resolved, admitted_catalog, admitted_observations
from joseph_dal_universe_futures import FuturesUniverseFilter

from joseph_mini.as_of import _trading_day
from joseph_mini.batch import (
    BatchError,
    _admit_cached,
    _calendar_days,
    _load_plugins,
    _merged_events,
)


@dataclass(frozen=True)
class CoordinateResult:
    day: date
    product: str
    category: Literal["match", "source", "clock", "coverage", "algorithm", "state"]
    detail: str
    cutoff: datetime | None = None
    plugin: str | None = None
    legacy: str | None = None


class LineageError(ValueError):
    """A global pinned source identity differs from the requested window."""


class FieldClockError(ValueError):
    """A required field clock is missing or differs between input paths."""


def jsonl_sink(path: Path) -> Callable[[CoordinateResult], None]:
    """Persist each completed coordinate; an interrupted run leaves a valid prefix."""
    with path.open("x", encoding="utf-8"):
        pass

    def emit(item):
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(asdict(item), default=str, sort_keys=True) + "\n")
            stream.flush()

    return emit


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
    source_sha256: str = ""
    basis: str = "configured replay seed assumption"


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


FULLA_SEED_SHA256 = "0505a88e5ea5cee9fdcd41bec1549bf1d5e84d8bf72f819af0c4b505c0d8d4d6"


def fulla_prior(config, previous_session: date, seed_config: bytes) -> PriorEvidence:
    """Verify the DX configuration and apply its seed as an explicit assumption.

    The historical DX config names IF and IC and oi v1 but contains no dates.
    The adapter independently validates the requested dates and admitted calendar.
    """
    if config.start != date(2020, 1, 1) or config.end != date(2026, 11, 30):
        raise ValueError("legacy fullA seed is scoped to the specified 2020 replay")
    if previous_session >= config.start:
        raise ValueError("seed must precede the configured replay")
    if hashlib.sha256(seed_config).hexdigest() != FULLA_SEED_SHA256:
        raise ValueError("legacy seed configuration hash mismatch")
    data = yaml.safe_load(seed_config)
    if (
        data["universe"]["initial"] != {"IF": "CFFEX.IF2001", "IC": "CFFEX.IC2001"}
        or data["universe"]["rule"] != {"metric": "open_interest", "name": "oi", "version": "1"}
        or {entry["params"]["product"] for entry in data["strategies"]} != {"IF", "IC"}
    ):
        raise ValueError("legacy seed configuration contents mismatch")
    return PriorEvidence(
        (RolloverState("IF", "CFFEX.IF2001", ()), RolloverState("IC", "CFFEX.IC2001", ())),
        "37556826b3d5562879cddeefe22238305640b823",
        "strategies/session_breakout/batch.2020-if-ic.yaml",
        previous_session,
        FULLA_SEED_SHA256,
    )


def _clock(value):
    result = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(result, datetime) or result.utcoffset() is None:
        raise FieldClockError("missing or naive field clock")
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
        legacy.setdefault(symbol, []).append(row)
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

        def latest(field, symbol=symbol):
            source_rows = legacy[symbol]
            if field in {"open_interest", "volume"}:
                visible = []
                for old in source_rows:
                    fields = ("open_interest", "volume", "settle", "multiplier", "margin_rate")
                    available = {
                        name
                        for name in fields
                        if old.get(name) is not None
                        and (
                            clock := (old.get("availability") or {}).get(name, old.get("known_at"))
                        )
                        is not None
                        and _clock(clock) <= item.cutoff
                    }
                    observed = old.get("observed_at")
                    instant = _clock(observed) if observed is not None else None
                    if available and not (
                        instant
                        and instant > item.cutoff
                        and available <= {"multiplier", "margin_rate"}
                    ):
                        visible.append((instant, old))
                if visible:
                    newest = max(
                        (instant is not None, instant or datetime.min.replace(tzinfo=UTC))
                        for instant, _ in visible
                    )
                    source_rows = [
                        old
                        for instant, old in visible
                        if (instant is not None, instant or datetime.min.replace(tzinfo=UTC))
                        == newest
                    ]
            candidates = []
            for old in source_rows:
                value = old.get(field)
                clock = (old.get("availability") or {}).get(field, old.get("known_at"))
                if value is not None and clock is not None and _clock(clock) <= item.cutoff:
                    candidates.append((_clock(clock), value))
            if not candidates:
                raise ValueError(f"input mismatch {day} {product} {symbol}: missing {field}")
            stamp = max(clock for clock, _ in candidates)
            values = {value for clock, value in candidates if clock == stamp}
            if len(values) != 1:
                raise ValueError(f"input mismatch {day} {product} {symbol}: conflicting {field}")
            return values.pop(), stamp

        for field in ("listing_date", "maturity_date"):
            value, stamp = latest(field)
            expected = date.fromisoformat(str(value)[:10])
            modern = (row[field], _clock(row["field_known_at"][field]))
            prior = (expected, stamp)
            if modern[0] != prior[0]:
                raise ValueError(
                    f"input mismatch {day} {product} {symbol}: {field} plugin={modern} legacy={prior}"
                )
            if modern[1] != prior[1]:
                raise FieldClockError(
                    f"input clock mismatch {day} {product} {symbol}: {field} plugin={modern} legacy={prior}"
                )
        if symbol in obs:
            for field in fields:
                entry = obs[symbol][field]
                modern = (entry["value"], _clock(entry["known_at"]))
                prior = latest(field)
                if modern[0] != prior[0]:
                    raise ValueError(
                        f"input mismatch {day} {product} {symbol}: {field} plugin={modern} legacy={prior}"
                    )
                if modern[1] != prior[1]:
                    raise FieldClockError(
                        f"input clock mismatch {day} {product} {symbol}: {field} plugin={modern} legacy={prior}"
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
    seed_config: bytes | None = None,
    on_result: Callable[[CoordinateResult], None] | None = None,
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
    for key, expected in (
        ("JOSEPH_TSL_WINDOW_REVISION", expected_window),
        ("JOSEPH_TSL_CONTRACT_AUTHORITY_SHA256", expected_authority),
    ):
        if key in offline_config and offline_config[key] != expected:
            raise LineageError(f"offline configuration mismatch: {key}")
    admission_cache = {}
    identities = set()
    checked_lineage = set()
    scoped_indexes = {}

    def admit_cells(capability, cells):
        if capability in scoped_indexes:
            index = scoped_indexes[capability]
            missing = set(cells) - index.keys()
            if missing:
                raise ValueError(f"coverage missing {capability}: {sorted(map(str, missing))}")
            grouped = {}
            for cell in cells:
                for scoped in index[cell]:
                    key = id(scoped)
                    if key not in grouped:
                        grouped[key] = (scoped, set())
                    grouped[key][1].add(cell)
            return PreflightResult(
                tuple(
                    ScopedRevision(row.revision, frozenset(scope), row.provider)
                    for row, scope in grouped.values()
                ),
                [],
                {},
            )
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
                key = (capability, scoped.revision.record.content_digest)
                if key in checked_lineage:
                    continue
                payload = json.loads(scoped.revision.read_bytes(f"{capability}.json"))
                if (payload.get("window_revision"), payload.get("authority_sha256")) != (
                    expected_window,
                    expected_authority,
                ):
                    raise LineageError(f"input lineage mismatch: {capability}")
                checked_lineage.add(key)
        return result

    # Validate each entire manifest once, then scope admitted revisions by cell.
    # Global identity or demand failures stop the run before any coordinate claim.
    for capability, manifest in manifests.items():
        cells = {
            CoverageCell(row["capability_id"], date.fromisoformat(row["day"]), row["symbol"])
            for row in manifest["demand"]
        }
        result = admit_cells(capability, cells)
        index = {}
        for scoped in result.revisions:
            for cell in scoped.scope:
                index.setdefault(cell, []).append(scoped)
        scoped_indexes[capability] = index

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
            or seed_config is None
            or prior != fulla_prior(config, calendar[calendar.index(days[0]) - 1], seed_config)
        )
    ):
        raise ValueError("fullA requires the verified DX configured seed assumption")
    filters = config.universe.filters.get("futures", {}) if config.universe else {}
    plugin = FuturesUniverseFilter()
    rule = Rule(
        name="oi",
        version="1",
        metric="open_interest",
        ratio=None,
        min_volume=filters.get("min_volume"),
        min_open_interest=filters.get("min_open_interest"),
        min_days_before_expiry=filters.get("min_days_before_expiry"),
    )
    builder = BundleBuilder(calendar, prior.states)
    previous = {product: None for product in legacy_products}
    blocked = set()
    inventory = []
    cutoffs = {}

    def record(item):
        inventory.append(item)
        if on_result is not None:
            on_result(item)

    positions = {day: index for index, day in enumerate(calendar)}
    for day in days:
        preceding = calendar[positions[day] - 1]
        for product, legacy_product in legacy_products.items():
            cutoff = None
            phase = "coverage"
            try:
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
                phase = "clock"
                if first is None or first[0].utcoffset() is None:
                    raise ValueError("first admitted clock missing or naive")
                cutoff = first[0]
                cutoffs[day, product] = cutoff
                phase = "coverage"
                contract_cell = CoverageCell("contract-day", preceding, legacy_product)
                contract_result = admit_cells("contract-day", {contract_cell})
                day_rows = [
                    row
                    for _, row in _merged_events("contract-day", contract_result, {contract_cell})
                ]
                if not day_rows:
                    raise ValueError("no admitted contract-day rows")
                catalog_cell = CoverageCell("contract-catalog", preceding, product)
                catalog = admit_cells("contract-catalog", {catalog_cell})
                phase = "source"
                demand = plugin.observation_demand(day, preceding, catalog, cutoff, f"{product}%1")
                phase = "coverage"
                if not demand.items:
                    raise ValueError("no admitted observation candidates")
                observations = admit_cells("contract-observation", demand.items)
                item = DailyInputs(catalog, observations, cutoff)
                phase = "source"
                trace_daily_inputs(day, preceding, product, legacy_product, item, day_rows, filters)
            except LineageError:
                raise
            except FieldClockError as error:
                blocked.add(product)
                record(CoordinateResult(day, product, "clock", str(error), cutoff))
                continue
            except (ValueError, KeyError, TypeError, BatchError) as error:
                blocked.add(product)
                record(CoordinateResult(day, product, phase, str(error), cutoff))
                continue
            builder.add_rows(day_rows)
            if product in blocked:
                record(
                    CoordinateResult(
                        day, product, "state", "previous legacy state is unestablished", cutoff
                    )
                )
                continue
            resolved = plugin.resolve(
                day,
                preceding,
                {"catalog": catalog, "observations": observations, "cutoff": cutoff},
                f"{product}%1",
                "reconciliation",
                dict(filters),
            )
            if not isinstance(resolved, Resolved):
                blocked.add(product)
                record(
                    CoordinateResult(day, product, "source", f"plugin result {resolved!r}", cutoff)
                )
                continue
            resolution = resolve(
                UniverseDeclaration(products=[legacy_product], rule=rule),
                builder.bundle(cutoff=cutoff, identity="reconciliation"),
                cutoff=cutoff,
                previous=previous[product],
                trading_day=preceding,
            )
            decision = resolution.decisions[0]
            if decision.gaps:
                blocked.add(product)
                record(
                    CoordinateResult(
                        day,
                        product,
                        "state",
                        f"legacy gap {decision.gaps!r}",
                        cutoff,
                        resolved.contract,
                    )
                )
                continue
            previous[product] = resolution
            category = "match" if resolved.contract == decision.new else "algorithm"
            record(
                CoordinateResult(
                    day,
                    product,
                    category,
                    "configured replay seed assumption applies",
                    cutoff,
                    resolved.contract,
                    decision.new,
                )
            )
    return {
        "window_revision": expected_window,
        "authority_sha256": expected_authority,
        "revisions": tuple(sorted(identities)),
        "prior": prior,
        "cutoffs": cutoffs,
        "inventory": tuple(inventory),
        "expected_coordinates": len(days) * len(legacy_products),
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
    assert [item.category for item in report["inventory"]] == ["match", "match"]
    manifests = {}
    for capability, roots in pins.items():
        revisions, demand = [], set()
        for root in roots:
            record = json.loads((root / "receipt.json").read_text())
            data = json.loads((root / f"{capability}.json").read_text())
            scope = {(capability, row["day"], row["subject"]) for row in data["rows"]}
            demand.update(scope)
            revisions.append(
                {
                    "root": str(root),
                    "record": record,
                    "scope": [
                        {"capability_id": c, "day": d, "symbol": s}
                        for c, d, s in sorted(scope, key=str)
                    ],
                }
            )
        manifests[capability] = {
            "status": "success",
            "source": "fixture",
            "schema_version": "1",
            "capability_id": capability,
            "demand": [
                {"capability_id": c, "day": d, "symbol": s} for c, d, s in sorted(demand, key=str)
            ],
            "revisions": revisions,
        }
    indexed = reconcile_offline(
        config,
        calendar_start=source["calendar"][0],
        legacy_products={"CFFEX.IF": "IF"},
        prior=prior,
        pinned_inputs={},
        manifests=manifests,
        expected_window="test-window",
        expected_authority="test-authority",
        offline_config={},
        work_dir=tmp_path / "manifest-work",
        trusted_local_providers={"fixture": FixtureProvider},
    )
    assert indexed["inventory"] == report["inventory"]
    original_trace = trace_daily_inputs

    def with_gap(day, *args):
        if day == source["days"][0]:
            raise ValueError("field clock mismatch")
        return original_trace(day, *args)

    monkeypatch.setitem(reconcile_offline.__globals__, "trace_daily_inputs", with_gap)
    inventory_path = tmp_path / "inventory.jsonl"
    partial = reconcile_offline(
        config,
        calendar_start=source["calendar"][0],
        legacy_products={"CFFEX.IF": "IF"},
        prior=prior,
        pinned_inputs=pins,
        manifests={},
        expected_window="test-window",
        expected_authority="test-authority",
        offline_config={},
        work_dir=tmp_path / "partial-work",
        trusted_local_providers={"fixture": FixtureProvider},
        on_result=jsonl_sink(inventory_path),
    )
    assert [entry.category for entry in partial["inventory"]] == ["source", "state"]
    assert [json.loads(line)["category"] for line in inventory_path.read_text().splitlines()] == [
        "source",
        "state",
    ]
    assert partial["inventory"][1].legacy is None
    interrupted_path = tmp_path / "interrupted.jsonl"
    sink = jsonl_sink(interrupted_path)

    def interrupt_after_first(item):
        sink(item)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        reconcile_offline(
            config,
            calendar_start=source["calendar"][0],
            legacy_products={"CFFEX.IF": "IF"},
            prior=prior,
            pinned_inputs=pins,
            manifests={},
            expected_window="test-window",
            expected_authority="test-authority",
            offline_config={},
            work_dir=tmp_path / "interrupted-work",
            trusted_local_providers={"fixture": FixtureProvider},
            on_result=interrupt_after_first,
        )
    assert len(interrupted_path.read_text().splitlines()) == 1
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


def test_other_product_continues_after_input_gap(tmp_path, monkeypatch):
    source = synthetic_inputs(tmp_path)
    known = "2024-12-31T00:00:00+00:00"
    admit(
        tmp_path / "calendar",
        "trading_calendar",
        [{"day": str(day), "subject": None, "is_trading": True} for day in source["calendar"]],
        known,
    )
    admit(
        tmp_path / "clock",
        "index-bars-5m",
        [
            {"day": str(day), "subject": product, "timestamp": f"{day}T01:00:00+00:00"}
            for day in source["days"]
            for product in ("IF", "IC")
        ],
        known,
    )
    legacy = [dict(row, product="IF", subject="IF") for row in source["contract_rows"]]
    legacy += [json.loads(json.dumps(row).replace("IF", "IC")) for row in legacy]
    admit(tmp_path / "legacy", "contract-day", legacy, known)
    for index in range(2):
        for capability, prefix in (("contract-catalog", "cat"), ("contract-observation", "obs")):
            data = json.loads((tmp_path / f"{prefix}{index}" / f"{capability}.json").read_text())
            rows = json.loads(json.dumps(data["rows"]).replace("IF", "IC"))
            admit(tmp_path / f"{prefix}-ic{index}", capability, rows, data["known_at"])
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
        "contract-catalog": tuple(
            tmp_path / name for name in ("cat0", "cat1", "cat-ic0", "cat-ic1")
        ),
        "contract-observation": tuple(
            tmp_path / name for name in ("obs0", "obs1", "obs-ic0", "obs-ic1")
        ),
    }
    prior = PriorEvidence(
        (RolloverState("IF", "CFFEX.IF2503", ()), RolloverState("IC", "CFFEX.IC2503", ())),
        "a" * 40,
        "fixture",
        date(2024, 12, 31),
    )
    original = trace_daily_inputs

    def gap(day, preceding, product, *args):
        if day == source["days"][0] and product == "CFFEX.IF":
            raise ValueError("input mismatch")
        return original(day, preceding, product, *args)

    monkeypatch.setitem(reconcile_offline.__globals__, "trace_daily_inputs", gap)
    report = reconcile_offline(
        config,
        calendar_start=source["calendar"][0],
        legacy_products={"CFFEX.IF": "IF", "CFFEX.IC": "IC"},
        prior=prior,
        pinned_inputs=pins,
        manifests={},
        expected_window="test-window",
        expected_authority="test-authority",
        offline_config={},
        work_dir=tmp_path / "work",
        trusted_local_providers={"fixture": FixtureProvider},
    )
    assert [item.category for item in report["inventory"]] == ["source", "match", "state", "match"]
    assert report["inventory"][2].legacy is None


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
    with pytest.raises(
        FieldClockError, match="input clock mismatch 2025-01-03 CFFEX.IF.*open_interest"
    ):
        trace_daily_inputs(
            day,
            source["calendar"][1],
            "CFFEX.IF",
            "CFFEX.IF",
            source["inputs"][day, "CFFEX.IF"],
            source["contract_rows"],
            source["filters"],
        )


def test_input_trace_accepts_earlier_intraday_legacy_snapshot(tmp_path):
    source = synthetic_inputs(tmp_path)
    day = source["days"][1]
    later = source["contract_rows"][-1]
    earlier = dict(later, open_interest=1, volume=1, known_at="2025-01-02T01:00:00+00:00")
    earlier["availability"] = {
        "listing_date": later["known_at"],
        "maturity_date": later["known_at"],
    }
    source["contract_rows"].append(earlier)
    trace_daily_inputs(
        day,
        source["calendar"][1],
        "CFFEX.IF",
        "CFFEX.IF",
        source["inputs"][day, "CFFEX.IF"],
        source["contract_rows"],
        source["filters"],
    )


def test_two_realistic_snapshot_clocks_and_equal_clock_conflict(tmp_path):
    day, previous, product, symbol = (
        date(2020, 1, 2),
        date(2019, 12, 31),
        "CFFEX.IF",
        "CFFEX.IF2001",
    )
    first, last = "2019-12-31T01:35:00+00:00", "2019-12-31T10:00:00+00:00"
    metadata = {"listing_date": first, "maturity_date": first, "symbol": last, "product": last}
    catalog = [
        {
            "day": str(previous),
            "subject": product,
            "symbol": symbol,
            "product": product,
            "listing_date": "2019-11-18",
            "maturity_date": "2020-01-17",
            "known_at": last,
            "field_known_at": metadata,
        }
    ]
    observations = [
        {
            "day": str(previous),
            "subject": symbol,
            "symbol": symbol,
            "trading_date": str(previous),
            "open_interest": {"value": 73026, "known_at": last},
            "volume": {"value": 63615.0, "known_at": last},
        }
    ]
    rows = []
    for clock, oi, volume in ((first, 79949, 3177.0), (last, 73026, 63615.0)):
        rows.append(
            {
                "day": str(previous),
                "product": "IF",
                "symbol": symbol,
                "listing_date": "2019-11-18",
                "maturity_date": "2020-01-17",
                "open_interest": oi,
                "volume": volume,
                "availability": {
                    "listing_date": first,
                    "maturity_date": first,
                    "open_interest": clock,
                    "volume": clock,
                },
            }
        )
    item = DailyInputs(
        admit(tmp_path / "cat", "contract-catalog", catalog, last),
        admit(tmp_path / "obs", "contract-observation", observations, last),
        datetime(2020, 1, 2, 1, 35, tzinfo=UTC),
    )
    trace_daily_inputs(day, previous, product, "IF", item, rows, {"min_volume": 0})
    rows.append(dict(rows[-1], open_interest=73027))
    with pytest.raises(ValueError, match="conflicting open_interest"):
        trace_daily_inputs(day, previous, product, "IF", item, rows, {"min_volume": 0})


def test_fulla_seed_is_pinned_and_scoped(monkeypatch):
    config = SimpleNamespace(start=date(2020, 1, 1), end=date(2026, 11, 30))
    data = b"""universe:
  initial: {IF: CFFEX.IF2001, IC: CFFEX.IC2001}
  rule: {metric: open_interest, name: oi, version: '1'}
strategies:
  - params: {product: IF}
  - params: {product: IC}
"""
    monkeypatch.setitem(
        fulla_prior.__globals__, "FULLA_SEED_SHA256", hashlib.sha256(data).hexdigest()
    )
    seed = fulla_prior(config, date(2019, 12, 31), data)
    assert seed.source_revision == "37556826b3d5562879cddeefe22238305640b823"
    assert {state.product: state.current for state in seed.states} == {
        "IF": "CFFEX.IF2001",
        "IC": "CFFEX.IC2001",
    }
    with pytest.raises(ValueError, match="scoped"):
        fulla_prior(
            SimpleNamespace(start=date(2021, 1, 1), end=config.end), date(2019, 12, 31), data
        )
    with pytest.raises(ValueError, match="hash mismatch"):
        fulla_prior(config, date(2019, 12, 31), data + b" ")
