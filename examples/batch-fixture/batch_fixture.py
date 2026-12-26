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
from joseph_dal.row_provider import RowFetchResult, RowProviderSpec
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
    day = date.fromisoformat(str(row["day"])[:10])
    if capability == "future-contract-catalog":
        symbol = row["product"]
    elif capability in ("execution-terms", "future-bar"):
        symbol = row.get("subject")
    else:
        symbol = row["symbol"]
    return CoverageCell(capability, day, symbol)


def _dt(value):
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _d(value):
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return date.fromisoformat(str(value)[:10])


def _typed(row, *, cat=False):
    out = dict(row)
    for key in ("day", "listing_date", "maturity_date", "effective_from", "effective_to"):
        if key in out and out[key] is not None:
            out[key] = _d(out[key])
    for key in ("timestamp", "known_at"):
        if key in out:
            out[key] = _dt(out[key])
    if "field_known_at" in out and isinstance(out["field_known_at"], dict):
        out["field_known_at"] = {k: _dt(v) for k, v in out["field_known_at"].items()}
        if cat:
            out["field_known_at"].setdefault("symbol", out["known_at"])
    if "availability" in out and isinstance(out["availability"], dict):
        out["availability"] = {k: _dt(v) for k, v in out["availability"].items()}
    return out


def _spec_fetch(capability):
    def fetch(cells):
        _count("source")
        dataset = _fixture_dataset(capability)
        if capability == "execution-terms":
            rows = []
            seen = set()
            for cell in sorted(cells, key=lambda item: (item.day, str(item.symbol))):
                binding = current_contract_binding()
                bound = binding.for_cell(cell) if binding is not None else None
                for row in dataset:
                    row_day = date.fromisoformat(str(row["day"])[:10])
                    if row_day != cell.day:
                        continue
                    if bound is not None and row["symbol"] not in bound:
                        continue
                    key = (cell, row["symbol"])
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(_typed({**row, "day": row_day, "subject": cell.symbol}))
            return rows
        if capability == "future-bar":
            rows = []
            bar_fields = (
                "product",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "open_interest",
                "settle",
                "amount",
                "amount_basis",
            )
            seen = set()
            for cell in sorted(cells, key=lambda item: (item.day, str(item.symbol))):
                for row in dataset:
                    day = date.fromisoformat(str(row["day"])[:10])
                    if day != cell.day or cell.day is None:
                        continue
                    raw_product = str(row.get("product", "IF"))
                    product = raw_product if "." in raw_product else f"CFFEX.{raw_product}"
                    symbol = str(row["symbol"])
                    target = cell.symbol
                    matches = (
                        symbol == target
                        or raw_product == target
                        or product == target
                        or (target and symbol.startswith(target))
                        or (
                            target
                            and "." not in target
                            and symbol.split(".", 1)[-1].startswith(target)
                        )
                    )
                    if not matches or (cell, symbol) in seen:
                        continue
                    seen.add((cell, symbol))
                    known_raw = row.get("known_at")
                    known = known_raw or row.get("timestamp")
                    avail = row.get("availability") or {}
                    fka = {
                        name: avail.get(name, known)
                        for name in bar_fields
                        if avail.get(name, known) is not None
                    }
                    stamp_candidates = [
                        value
                        for value in (row.get("timestamp"), known, *fka.values())
                        if isinstance(value, str)
                    ]
                    ts = max(stamp_candidates, key=lambda value: datetime.fromisoformat(value))
                    extra_fields = {
                        k: v
                        for k, v in row.items()
                        if k not in bar_fields
                        and k
                        not in (
                            "day",
                            "symbol",
                            "subject",
                            "timestamp",
                            "known_at",
                            "field_known_at",
                            "availability",
                            "listing_date",
                            "maturity_date",
                            "multiplier",
                            "margin_rate",
                            "margin_rate_long",
                            "margin_rate_short",
                            "hedge_margin_rate_long",
                            "hedge_margin_rate_short",
                            "trading_date",
                        )
                    }
                    visible_extra = {}
                    for k, value in extra_fields.items():
                        clk = avail.get(k) if isinstance(avail, dict) else None
                        if clk is not None and clk <= ts:
                            fka[k] = clk
                            visible_extra[k] = value
                    converted = {name: row[name] for name in bar_fields if name in row}
                    converted.update(visible_extra)
                    base_price = converted.get("settle", 3000.0)
                    for price_key in ("open", "high", "low", "close"):
                        converted.setdefault(price_key, base_price)
                        fka.setdefault(price_key, known or ts)
                    converted.setdefault("amount", 90000000.0)
                    converted.setdefault("amount_basis", "vendor_reported")
                    fka.setdefault("amount", known or ts)
                    fka.setdefault("amount_basis", known or ts)
                    fka = {
                        name: clock
                        for name, clock in fka.items()
                        if clock is not None and clock <= ts
                    }
                    converted["availability"] = dict(fka)
                    converted.update(
                        day=day,
                        symbol=symbol,
                        subject=cell.symbol,
                        product=(cell.symbol if cell.symbol in ("IF", "CFFEX.IF") else product),
                        timestamp=ts,
                        known_at=known_raw,
                        field_known_at=fka,
                    )
                    if "missing" in row:
                        converted["missing"] = row["missing"]
                    rows.append(_typed(converted))
        else:
            rows = [_typed(row, cat=True) for row in dataset if _row_cell(capability, row) in cells]
        rows.sort(key=lambda row: (str(row["day"]), str(row.get("symbol"))))
        if capability == "future-contract-catalog":
            clocks = {}
            for row in rows:
                cell = _row_cell(capability, row)
                stamp = datetime.fromisoformat(str(row["known_at"]))
                clocks[cell] = max(clocks.get(cell, stamp), stamp)
            return RowFetchResult(rows, completeness=clocks)
        return rows

    return fetch


def _row_spec(provider_id, capability):
    schema = default_registry().for_capability(capability)
    fields = tuple(
        name
        for name in schema.fields
        if name not in schema.conditional_fields or name == "amount_basis"
    )
    return RowProviderSpec(
        provider_id=provider_id,
        capability_id=capability,
        fields=fields,
        pit_fields=tuple(name for name in schema.pit_fields if name in fields),
        cell_key=lambda row, cap=capability: _row_cell(cap, row),
        fetch=_spec_fetch(capability),
    )


_CATALOG_SPEC = _row_spec("fixture-catalog", "future-contract-catalog")
_TERMS_SPEC = _row_spec("fixture-terms", "execution-terms")
_BAR_SPEC = _row_spec("fixture-future-bar", "future-bar")


def _cell(capability, row):
    return CoverageCell(
        capability,
        date.fromisoformat(row["day"]),
        row["subject"],
        row.get("interval", 5) if capability in {"spot-bar-minute", "future-bar-minute"} else None,
    )


def _row_cells(capability, row):
    base = _cell(capability, row)
    cells = {base}
    physical = row.get("symbol")
    if (
        capability == "future-bar-minute"
        and isinstance(physical, str)
        and physical != base.symbol
        and physical.split(".", 1)[0] in ("CFFEX", "SHFE", "DCE", "CZCE", "INE", "GFEX")
    ):
        cells.add(CoverageCell(capability, base.day, physical, base.interval))
    return cells


class FixtureProvider:
    provider_id = "fixture"
    transports = ("live",)
    supported_intervals = (1, 5)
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
        return Coverage(
            "fixture", "1", frozenset(c for row in rows for c in _row_cells(capability, row)), True
        )

    @staticmethod
    def iter_events(revision, capability):
        with revision.open_verified(
            "coverage.json" if revision.record.capability_id == "execution-costs" else "rows.json"
        ) as stream:
            rows = json.load(stream)
        for row in rows:
            stamp = datetime.fromisoformat(row["timestamp"])
            for cell in sorted(_row_cells(capability, row), key=lambda item: str(item.symbol)):
                yield cell, stamp, row

    def acquire(self, cells, *, target_dir):
        _count("source")
        capability = next(iter(cells)).capability_id
        dataset = Path(os.environ["JOSEPH_BATCH_FIXTURE_DATA"]).read_text(encoding="utf-8")
        rows = [
            row
            for row in json.loads(dataset).get(capability, [])
            if _row_cells(capability, row) & cells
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
    _BAR_SPEC.provider_id: _BAR_SPEC,
}
STRATEGIES = {"FixtureStrategy": FixtureStrategy, "IntradayStrategy": IntradayStrategy}
