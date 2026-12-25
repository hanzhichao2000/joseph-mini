"""Local fixture plugin. The data file and credential are only for the example."""

import hashlib
import json
import os
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from joseph_api import AuthDeclaration, RevisionFile, RevisionRecord, RevisionWindow
from joseph_dal import (
    CapabilityDeclaration,
    CoverageCell,
    Window,
    current_contract_binding,
    publish_revision,
)
from joseph_dal.coverage import Coverage
from joseph_dal.row_provider import RowProviderSpec
from joseph_dal.schemas import default_registry

from joseph_mini.batch import ReplayDay
from joseph_mini.trading.models import Bar


def _count(event):
    if log := os.environ.get("JOSEPH_BATCH_FIXTURE_CALLS"):
        with Path(log).open("a", encoding="utf-8") as stream:
            stream.write(event + "\n")


def _fixture_dataset(capability):
    path = Path(os.environ["JOSEPH_BATCH_FIXTURE_DATA"])
    return json.loads(path.read_text(encoding="utf-8")).get(capability, [])


def _row_cell(capability, row):
    day = date.fromisoformat(row["day"])
    subject = row["product"] if capability == "future-contract-catalog" else None
    return CoverageCell(capability, day, subject)


def _terms_or_catalog_fetch(capability):
    def fetch(cells):
        _count("source")
        rows = [row for row in _fixture_dataset(capability) if _row_cell(capability, row) in cells]
        return sorted(rows, key=lambda row: row["day"])

    return fetch


def _row_spec(provider_id, capability):
    schema = default_registry().for_capability(capability)
    return RowProviderSpec(
        provider_id=provider_id,
        capability_id=capability,
        fields=schema.fields,
        pit_fields=schema.pit_fields,
        cell_key=lambda row, cap=capability: _row_cell(cap, row),
        fetch=_terms_or_catalog_fetch(capability),
    )


_CATALOG_SPEC = _row_spec("fixture-catalog", "future-contract-catalog")
_TERMS_SPEC = _row_spec("fixture-terms", "execution-terms")


def _cell(capability, row):
    return CoverageCell(
        capability,
        date.fromisoformat(row["day"]),
        row["subject"],
        5 if capability in {"spot-bar-minute", "future-bar-minute"} else None,
    )


class FixtureProvider:
    provider_id = "fixture"
    transports = ("live",)
    supported_intervals = (5,)
    auth = AuthDeclaration("fixture", ("marker",))
    capabilities = tuple(
        CapabilityDeclaration(
            capability_id=name, schema_version="1", source="fixture", history_mode="by_date"
        )
        for name in (
            "example-bars",
            "spot-bar-minute",
            "future-bar-minute",
            "future-bar",
            "trading-calendar",
            "execution-costs",
        )
    )

    def __init__(self, *, credentials):
        _count("construct")
        _count("authenticate")
        if credentials.field("marker") != "local-sample":
            raise ValueError("fixture authentication failed")

    @staticmethod
    def closed_week_before():
        return date(2026, 1, 5)

    @staticmethod
    def compatible(revision):
        return revision.record.schema_version == "1"

    @staticmethod
    def coverage(revision):
        with revision.open_verified(
            "coverage.json" if revision.record.capability_id == "execution-costs" else "rows.json"
        ) as stream:
            rows = json.load(stream)
        capability = revision.record.capability_id
        return Coverage("fixture", "1", frozenset(_cell(capability, row) for row in rows), True)

    @staticmethod
    def iter_events(revision, capability):
        with revision.open_verified(
            "coverage.json" if revision.record.capability_id == "execution-costs" else "rows.json"
        ) as stream:
            rows = json.load(stream)
        for row in rows:
            yield _cell(capability, row), datetime.fromisoformat(row["timestamp"]), row

    def acquire(self, cells, *, target_dir):
        _count("source")
        capability = next(iter(cells)).capability_id
        dataset = Path(os.environ["JOSEPH_BATCH_FIXTURE_DATA"]).read_text(encoding="utf-8")
        rows = [
            row
            for row in json.loads(dataset).get(capability, [])
            if _cell(capability, row) in cells
        ]
        if not rows:
            return ()
        rows.sort(key=lambda row: (datetime.fromisoformat(row["timestamp"]), row["subject"]))
        if capability == "execution-costs":
            # A binding-aware cost source fetches only the bound contracts of each day.
            binding = current_contract_binding()
            if binding is not None and binding.by_day:
                rows = [
                    row
                    for row in rows
                    if row["symbol"] in (binding.for_day(date.fromisoformat(row["day"])) or ())
                ]
            destinations = []
            for day in sorted({row["day"] for row in rows}):
                batch = _Rows(
                    [row for row in rows if row["day"] == day],
                    ("day", "subject", "timestamp"),
                )
                destination = target_dir / f"{capability}-{day}-{batch.digest}"
                publish_revision(
                    batch,
                    capability,
                    Window(start=date.fromisoformat(day), end=date.fromisoformat(day)),
                    destination,
                    receipt_name="receipt.json",
                )
                destinations.append(destination)
            return tuple(destinations)
        covered_days = [_cell(capability, row).day for row in rows]
        window = Window(start=min(covered_days), end=max(covered_days))
        batch = _Rows(rows)
        destination = target_dir / f"{capability}-{batch.digest}"
        publish_revision(batch, capability, window, destination, receipt_name="receipt.json")
        return (destination,)


class _Rows:
    def __init__(self, rows, strip_fields=()):
        self.coverage_data = json.dumps(rows, sort_keys=True).encode() if strip_fields else None
        content = [
            {key: value for key, value in row.items() if key not in strip_fields} for row in rows
        ]
        self.data = json.dumps(content, sort_keys=True).encode()
        self.digest = hashlib.sha256(self.data).hexdigest()

    def export(self, capability, window, out_dir):
        data_file = "execution-costs.json" if self.coverage_data is not None else "rows.json"
        (out_dir / data_file).write_bytes(self.data)
        files = [RevisionFile(path=data_file, size=len(self.data), digest=self.digest)]
        if self.coverage_data is not None:
            (out_dir / "coverage.json").write_bytes(self.coverage_data)
            files.append(
                RevisionFile(
                    path="coverage.json",
                    size=len(self.coverage_data),
                    digest=hashlib.sha256(self.coverage_data).hexdigest(),
                )
            )
        digest = RevisionRecord.compute_content_digest(capability, "1", "fixture", tuple(files))
        return RevisionRecord(
            revision_id=digest,
            capability_id=capability,
            schema_version="1",
            source="fixture",
            content_digest=digest,
            window=RevisionWindow(start=window.start, end=window.end),
            files=tuple(files),
        )


class FixtureStrategy:
    session_admission = False
    decision_timing = "same_close"
    planning = "calendar"
    warmup_sessions = 2
    primary_instrument = "CFFEX.IF2501"
    timezone = "Asia/Shanghai"

    def __init__(self, *, quantity):
        if type(quantity) is not int or quantity <= 0:
            raise ValueError("quantity must be a positive integer")
        self.quantity = quantity

    def execution_cutoff(self, day: date) -> datetime:
        return datetime.combine(day, time(14, 55), tzinfo=ZoneInfo(self.timezone))

    def demands(self, start, end):
        return [
            CoverageCell("example-bars", start + timedelta(days=offset), "example")
            for offset in range((end - start).days + 1)
        ]

    def prepare(self, start, end, events):
        bars = defaultdict(list)
        for row in events["example-bars"]:
            stamp = datetime.fromisoformat(row["timestamp"])
            day = date.fromisoformat(row["day"])
            bars[day].append(
                Bar(
                    symbol=row["symbol"],
                    timestamp=stamp,
                    open_time=stamp - timedelta(minutes=5),
                    trading_date=day,
                    open=row["close"],
                    high=row["close"],
                    low=row["close"],
                    close=row["close"],
                    volume=100,
                )
            )
        return {day: self._plan(values) for day, values in bars.items()}

    def _plan(self, bars):
        last = bars[-1]
        symbol = last.symbol
        plan = ReplayDay(
            opportunities=[(symbol, self.quantity, {symbol}, {symbol: bar}) for bar in bars],
            settlement_price={symbol: last.close},
            margin_rates={symbol: 0.1},
            multiplier={symbol: 10},
            settlement_timestamp=last.timestamp,
        )
        return lambda positions: plan


class IntradayStrategy(FixtureStrategy):
    """Request a half-size target once the first order has filled."""

    decision_timing = "next_open"

    def __init__(self, *, quantity):
        super().__init__(quantity=quantity)
        self.decisions = []

    def on_opportunity(self, context):
        quantity = context.planned_quantity
        if context.fills:
            quantity /= 2
        self.decisions.append(
            {
                "trading_date": context.trading_date,
                "timestamp": context.as_of,
                "decision_id": f"{context.trading_date}#{context.opportunity_index}",
                "symbol": context.symbol,
                "target_quantity": quantity,
                "inputs": {
                    "observed_fill_ids": [f.fill_id for f in context.fills],
                    "long": context.current_long,
                },
            }
        )
        return quantity


DAL_PROVIDERS = {
    "fixture": FixtureProvider,
    _CATALOG_SPEC.provider_id: _CATALOG_SPEC,
    _TERMS_SPEC.provider_id: _TERMS_SPEC,
}
STRATEGIES = {"FixtureStrategy": FixtureStrategy, "IntradayStrategy": IntradayStrategy}
