"""Compare daily picks using independently admitted inputs and prior state.

The frozen-window adapter must provide these same inputs; it is not included here.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime

import pytest
from joseph_api import RevisionFile, RevisionRecord
from joseph_dal.coverage import CatalogCompleteness, Coverage, CoverageCell
from joseph_dal.preflight import PreflightResult, SourceSpec, preflight
from joseph_dal.universe import RolloverState, Rule, UniverseDeclaration, build_bundle, resolve
from joseph_dal.universe_filter import Resolved
from joseph_dal_universe_futures import FuturesUniverseFilter


@dataclass(frozen=True)
class DailyInputs:
    catalog: PreflightResult
    observations: PreflightResult
    cutoff: datetime


def compare_daily_picks(
    *,
    calendar: Sequence[date],
    days: Sequence[date],
    products: Sequence[str],
    inputs: Mapping[tuple[date, str], DailyInputs],
    contract_rows: Sequence[Mapping],
    prior_state: Sequence[RolloverState],
    filters: Mapping,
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
    if {state.product for state in prior_state} != set(products):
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
    for day in days:
        index = calendar.index(day)
        if index == 0:
            raise ValueError(f"missing preceding session for {day}")
        preceding = calendar[index - 1]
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
            rows = [
                row
                for row in contract_rows
                if date.fromisoformat(str(row["day"])[:10]) <= preceding
            ]
            bundle = build_bundle(
                rows, calendar, prior_state, cutoff=item.cutoff, identity="reconciliation"
            )
            resolution = resolve(
                UniverseDeclaration(products=[product], rule=rule),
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
    source = "fixture"
    schema_version = "1"
    read_policy = "strict_local"

    @staticmethod
    def coverage(revision):
        data = json.loads(revision.read_bytes("data.json"))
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
        data = json.loads(revision.read_bytes("data.json"))
        for row in data["rows"]:
            cell = CoverageCell(capability, date.fromisoformat(row["day"]), row["subject"])
            if capability == "contract-catalog":
                for field in ("listing_date", "maturity_date"):
                    row[field] = date.fromisoformat(row[field])
                row["known_at"] = datetime.fromisoformat(row["known_at"])
                row["field_known_at"] = {
                    k: datetime.fromisoformat(v) for k, v in row["field_known_at"].items()
                }
            else:
                for field in ("open_interest", "volume"):
                    row[field]["known_at"] = datetime.fromisoformat(row[field]["known_at"])
            yield cell, datetime.fromisoformat(data["known_at"]), row


def admit(tmp_path, capability, rows, known_at):
    tmp_path.mkdir()
    data = json.dumps({"capability": capability, "rows": rows, "known_at": known_at}).encode()
    (tmp_path / "data.json").write_bytes(data)
    files = (
        RevisionFile(path="data.json", size=len(data), digest=hashlib.sha256(data).hexdigest()),
    )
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
