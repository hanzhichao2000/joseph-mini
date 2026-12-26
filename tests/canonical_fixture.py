"""Offline JSON fixture provider with canonical product cells and catalog completeness."""

import hashlib
import json
import os
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from joseph_api import AuthDeclaration, Bar, RevisionFile, RevisionRecord, RevisionWindow
from joseph_dal import (
    CapabilityDeclaration,
    CoverageCell,
    Window,
    current_contract_binding,
    publish_revision,
)
from joseph_dal.coverage import CatalogCompleteness, Coverage
from joseph_dal.row_provider import RowFetchResult, RowProviderSpec
from joseph_dal.schemas import default_registry
from weight_stub import WeightStub

SOURCE = "canonicalfixture"
DATA_ENV = "JOSEPH_CANONICAL_DATA"
CALLS_ENV = "JOSEPH_CANONICAL_CALLS"
CREDENTIAL_KEY = f"JOSEPH_{SOURCE.upper()}_MARKER"
CREDENTIAL_VALUE = "local-sample"

PRODUCT = "CFFEX.IF"
PRIMARY = "CFFEX.IF2502"
OTHER = "CFFEX.IF2503"
DAY1 = date(2025, 1, 2)
DAY2 = date(2025, 1, 3)

ZONE = ZoneInfo("Asia/Shanghai")
MINUTE_INTERVAL = 5
CATALOG_CAPABILITY = "future-contract-catalog"
OBSERVATION_CAPABILITY = "contract-observation"
DAILY_SIGNAL_CAPABILITY = "daily-signal"
FUTURES_OPEN_CAPABILITY = "futures_open"
CAPABILITIES = (
    "trading-calendar",
    "example-bars",
    "future-bar-minute",
    "future-bar",
    "execution-costs",
    CATALOG_CAPABILITY,
    OBSERVATION_CAPABILITY,
)
BASIC_CAPABILITIES = (
    "trading-calendar",
    "example-bars",
    "future-bar-minute",
    "future-bar",
    "execution-costs",
)


def shanghai(day: date, clock: str) -> str:
    return datetime.combine(day, time.fromisoformat(clock), tzinfo=ZONE).astimezone(UTC).isoformat()


def cell_key(capability: str, row: dict) -> CoverageCell:
    interval = MINUTE_INTERVAL if capability == "future-bar-minute" else None
    return CoverageCell(capability, date.fromisoformat(row["day"]), row.get("subject"), interval)


def is_session(day: date) -> bool:
    return day.weekday() < 5 and not (day.month == 1 and day.day == 1)


def make_data(
    first: date = date(2024, 12, 10), last: date = date(2025, 1, 6)
) -> dict[str, list[dict]]:
    calendar: list[dict] = []
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        calendar.append(
            {
                "day": day.isoformat(),
                "subject": None,
                "timestamp": shanghai(day, "00:00"),
                "known_at": shanghai(day, "00:00"),
                "is_trading": is_session(day),
            }
        )
    trading = [
        day
        for day in (first + timedelta(days=n) for n in range((last - first).days + 1))
        if is_session(day)
    ]
    contract_day: list[dict] = []
    minute_bars: list[dict] = []
    signal_bars: list[dict] = []
    costs: list[dict] = []
    catalog: list[dict] = []
    observations: list[dict] = []
    daily_signal: list[dict] = []
    futures_open: list[dict] = []
    for day in trading:
        stamp = shanghai(day, "15:00")
        cost_stamp = shanghai(day - timedelta(days=1), "15:00")
        for symbol in (PRIMARY, OTHER):
            daily_signal.append(
                {
                    "day": day.isoformat(),
                    "subject": symbol,
                    "symbol": symbol,
                    "timestamp": stamp,
                    "start": shanghai(day, "09:30"),
                    "close": 3000.0,
                    "known_at": shanghai(day, "09:30"),
                }
            )
            futures_open.append(
                {
                    "day": day.isoformat(),
                    "subject": symbol,
                    "symbol": symbol,
                    "timestamp": shanghai(day, "09:30"),
                    "session_open": shanghai(day, "09:30"),
                    "known_at": shanghai(day, "09:30"),
                    "tradable": True,
                    "capacity": 1,
                    "price": 3000,
                }
            )
            contract_day.append(
                {
                    "day": day.isoformat(),
                    "subject": PRODUCT,
                    "product": PRODUCT,
                    "symbol": symbol,
                    "timestamp": stamp,
                    "known_at": stamp,
                    "open": 3000.0,
                    "high": 3001.0,
                    "low": 2999.0,
                    "close": 3000.0,
                    "volume": 100.0,
                    "open_interest": 2000.0,
                    "settle": 3000.0,
                    "multiplier": 300.0,
                    "margin_rate": 0.1,
                    "margin_rate_long": 0.1,
                    "margin_rate_short": 0.1,
                    "hedge_margin_rate_long": 0.1,
                    "hedge_margin_rate_short": 0.1,
                }
            )
            for clock in ("09:35", "15:00"):
                minute_bars.append(
                    {
                        "day": day.isoformat(),
                        "subject": PRODUCT,
                        "product": PRODUCT,
                        "symbol": symbol,
                        "timestamp": shanghai(day, clock),
                        "open": 3000.0,
                        "high": 3001.0,
                        "low": 2999.0,
                        "close": 3000.0,
                        "volume": 100.0,
                    }
                )
            costs.append(
                {
                    "day": day.isoformat(),
                    "subject": None,
                    "timestamp": cost_stamp,
                    "known_at": cost_stamp,
                    "symbol": symbol,
                    "trading_date": day.isoformat(),
                    "rate": 0.0001,
                    "fixed_per_lot": 0.0,
                    "multiplier": 300.0,
                }
            )
        for clock in ("09:35", "15:00"):
            signal_bars.append(
                {
                    "day": day.isoformat(),
                    "subject": PRODUCT,
                    "symbol": PRODUCT,
                    "timestamp": shanghai(day, clock),
                    "close": 3000.0,
                }
            )
        known = datetime.combine(day, time(1, 0), tzinfo=UTC)
        known_iso = known.isoformat()
        for symbol, interest in ((PRIMARY, 2000.0), (OTHER, 1000.0)):
            catalog.append(
                {
                    "day": day.isoformat(),
                    "subject": PRODUCT,
                    "product": PRODUCT,
                    "symbol": symbol,
                    "timestamp": known_iso,
                    "known_at": known_iso,
                    "listing_date": "2024-06-01",
                    "maturity_date": "2025-02-21",
                    "multiplier": 300.0,
                    "tick_size": 0.2,
                    "field_known_at": {
                        name: known_iso
                        for name in (
                            "symbol",
                            "product",
                            "listing_date",
                            "maturity_date",
                            "multiplier",
                            "tick_size",
                        )
                    },
                }
            )
            observation: dict = {
                "day": day.isoformat(),
                "subject": symbol,
                "symbol": symbol,
                "trading_date": day.isoformat(),
                "timestamp": known_iso,
                "known_at": known_iso,
            }
            for field, value in (("open_interest", interest), ("volume", 100.0), ("close", 3000.0)):
                observation[field] = {"value": value, "known_at": known_iso}
            observations.append(observation)
    return {
        "trading-calendar": calendar,
        "example-bars": signal_bars,
        "future-bar": contract_day,
        "future-bar-minute": minute_bars,
        "execution-costs": costs,
        CATALOG_CAPABILITY: catalog,
        "execution-terms": _default_terms_rows(trading),
        OBSERVATION_CAPABILITY: observations,
        DAILY_SIGNAL_CAPABILITY: daily_signal,
        FUTURES_OPEN_CAPABILITY: futures_open,
    }


TERMS_CAPABILITY = "execution-terms"
BAR_PROVIDER = "canon-future-bar"
CAT_PROVIDER = "canon-catalog"
TERMS_PROVIDER = "canon-terms"
V2_BASE_CAPABILITIES = (
    "trading-calendar",
    "example-bars",
    "future-bar-minute",
    "future-bar",
    TERMS_CAPABILITY,
)


def canonical_sources(*extra: str, exclude=()) -> dict[str, list[str]]:
    provider_for = {
        "future-bar": BAR_PROVIDER,
        CATALOG_CAPABILITY: CAT_PROVIDER,
        TERMS_CAPABILITY: TERMS_PROVIDER,
    }
    caps = dict.fromkeys((*V2_BASE_CAPABILITIES, CATALOG_CAPABILITY, *extra))
    return {cap: [provider_for.get(cap, SOURCE)] for cap in caps if cap not in exclude}


def _default_terms_rows(days):
    rows = []
    schema = default_registry().for_capability(TERMS_CAPABILITY)
    for day in days:
        stamp = shanghai(day, "09:00")
        for symbol in (PRIMARY, OTHER):
            row = dict.fromkeys(schema.fields, 0.0)
            row.update(
                day=day.isoformat(),
                symbol=symbol,
                subject=None,
                effective_from=day.isoformat(),
                effective_to=day.isoformat(),
                rate=0.0001,
                fixed_per_lot=0.0,
                close_rate=0.0001,
                close_today_rate=0.0001,
                close_fixed_per_lot=0.0,
                close_today_fixed_per_lot=0.0,
                margin_rate_long=0.1,
                margin_rate_short=0.1,
                hedge_margin_rate_long=0.1,
                hedge_margin_rate_short=0.1,
                timestamp=stamp,
                known_at=stamp,
                field_known_at=dict.fromkeys(schema.fields, stamp),
            )
            rows.append(row)
    return rows


def _dt(value):
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _d(value):
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return date.fromisoformat(str(value)[:10])


def _typed_row(row, cat=False):
    out = dict(row)
    for key in ("day", "listing_date", "maturity_date", "effective_from", "effective_to"):
        if key in out and out[key] is not None:
            out[key] = _d(out[key])
    for key in ("timestamp", "known_at"):
        if key in out:
            out[key] = _dt(out[key])
    if isinstance(out.get("field_known_at"), dict):
        out["field_known_at"] = {k: _dt(v) for k, v in out["field_known_at"].items()}
        if cat:
            out["field_known_at"].setdefault("symbol", out["known_at"])
    if isinstance(out.get("availability"), dict):
        out["availability"] = {k: _dt(v) for k, v in out["availability"].items()}
    return out


def _row_day(row):
    return _d(row["day"])


def _bar_cell_key(row):
    return CoverageCell("future-bar", _row_day(row), row.get("subject"))


def _cat_cell_key(row):
    return CoverageCell(CATALOG_CAPABILITY, _row_day(row), row["product"])


def _term_cell_key(row):
    return CoverageCell(TERMS_CAPABILITY, _row_day(row), row.get("subject"))


def _canon_fetch(capability):
    def fetch(cells):
        log_path = os.environ.get(CALLS_ENV)
        if log_path:
            entry = {
                "capability": capability,
                "days": sorted({cell.day.isoformat() for cell in cells if cell.day is not None}),
                "cells": len(cells),
                "subjects": sorted({cell.symbol for cell in cells if cell.symbol is not None}),
            }
            with Path(log_path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
        data = json.loads(Path(os.environ[DATA_ENV]).read_text(encoding="utf-8"))
        dataset = data.get(capability, [])
        if capability == CATALOG_CAPABILITY:
            rows = []
            clocks = {}
            for raw in dataset:
                cell = CoverageCell(capability, _row_day(raw), raw["product"])
                if cell not in cells:
                    continue
                row = dict(raw)
                row.setdefault("multiplier", 300.0)
                row.setdefault("tick_size", 0.2)
                fka = dict(row.get("field_known_at") or {})
                known = row.get("known_at") or row.get("timestamp")
                for name in ("product", "listing_date", "maturity_date"):
                    fka.setdefault(name, known)
                row["field_known_at"] = fka
                typed = _typed_row(row, cat=True)
                rows.append(typed)
                stamp = typed["known_at"]
                if isinstance(stamp, datetime):
                    clocks[cell] = max(clocks.get(cell, stamp), stamp)
            rows.sort(key=lambda r: (r["day"], r["symbol"]))
            return RowFetchResult(rows, completeness=clocks)
        if capability == "future-bar":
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
            rows = []
            seen = set()
            for cell in sorted(cells, key=lambda item: (item.day, str(item.symbol))):
                for raw in dataset:
                    if _row_day(raw) != cell.day or cell.day is None:
                        continue
                    symbol = str(raw["symbol"])
                    target = cell.symbol
                    if not (
                        symbol == target
                        or raw.get("product") == target
                        or (target and symbol.startswith(target))
                    ):
                        continue
                    if (cell, symbol) in seen:
                        continue
                    seen.add((cell, symbol))
                    known = raw.get("known_at") or raw.get("timestamp")
                    avail = raw.get("availability") or {}
                    fka = {
                        name: _dt(avail.get(name, known))
                        for name in bar_fields
                        if avail.get(name, known) is not None
                    }
                    candidates = [
                        v
                        for v in (raw.get("timestamp"), known, *avail.values())
                        if isinstance(v, str)
                    ]
                    ts = (
                        max(candidates, key=lambda v: datetime.fromisoformat(v))
                        if candidates
                        else known
                    )
                    product = str(raw.get("product", PRODUCT))
                    converted = {name: raw[name] for name in bar_fields if name in raw}
                    converted.setdefault("amount", 90000000.0)
                    converted.setdefault("amount_basis", "vendor_reported")
                    fka.setdefault("amount", _dt(ts))
                    fka.setdefault("amount_basis", _dt(ts))
                    fka = {k: v for k, v in fka.items() if v is not None and v <= _dt(ts)}
                    converted.update(
                        day=_d(raw["day"]),
                        symbol=symbol,
                        subject=cell.symbol,
                        product=product,
                        timestamp=_dt(ts),
                        known_at=_dt(known),
                        field_known_at=fka,
                        availability=dict(fka),
                    )
                    rows.append(converted)
            return rows
        # execution-terms
        rows = []
        seen_terms = set()
        for cell in sorted(cells, key=lambda item: (item.day, str(item.symbol))):
            binding = current_contract_binding()
            bound = binding.for_cell(cell) if binding is not None else None
            for raw in dataset:
                if _row_day(raw) != cell.day:
                    continue
                if bound is not None and raw["symbol"] not in bound:
                    continue
                key = (cell, raw["symbol"])
                if key in seen_terms:
                    continue
                seen_terms.add(key)
                rows.append(_typed_row({**raw, "day": _row_day(raw), "subject": cell.symbol}))
        return rows

    return fetch


def _spec(provider_id, capability, cell_key):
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
        cell_key=cell_key,
        fetch=_canon_fetch(capability),
    )


_BAR_DAILY_SPEC = _spec(BAR_PROVIDER, "future-bar", _bar_cell_key)
_CAT_SPEC = _spec(CAT_PROVIDER, CATALOG_CAPABILITY, _cat_cell_key)
_TERMS_SPEC = _spec(TERMS_PROVIDER, TERMS_CAPABILITY, _term_cell_key)


def install_env(tmp_path: Path, monkeypatch, data: dict) -> Path:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tests"))
    xdg = tmp_path / "xdg"
    env_file = xdg / "joseph" / ".env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text(f"{CREDENTIAL_KEY}={CREDENTIAL_VALUE}\n", encoding="utf-8")
    env_file.chmod(0o600)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    data_path = tmp_path / "canonical-data.json"
    write_data(monkeypatch, data_path, data)
    return data_path


def write_data(monkeypatch, path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv(DATA_ENV, str(path))


def read_calls(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class _JsonExport:
    def __init__(self, rows: list[dict], strip_fields: tuple[str, ...] = ()):
        self.coverage_data = json.dumps(rows, sort_keys=True).encode() if strip_fields else None
        content = [
            {key: value for key, value in row.items() if key not in strip_fields} for row in rows
        ]
        self.data = json.dumps(content, sort_keys=True).encode()
        self.digest = hashlib.sha256(self.data).hexdigest()

    def export(self, capability: str, window: Window, out_dir: Path) -> RevisionRecord:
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
        digest = RevisionRecord.compute_content_digest(capability, "1", SOURCE, tuple(files))
        return RevisionRecord(
            revision_id=digest,
            capability_id=capability,
            schema_version="1",
            source=SOURCE,
            content_digest=digest,
            window=RevisionWindow(start=window.start, end=window.end),
            files=tuple(files),
        )


class CanonicalFixtureProvider:
    provider_id = SOURCE
    source = SOURCE
    transports = ("live",)
    supported_intervals = (MINUTE_INTERVAL,)
    cache_default = True
    auth = AuthDeclaration(SOURCE, ("marker",))
    capabilities = tuple(
        CapabilityDeclaration(
            capability_id=name, schema_version="1", source=SOURCE, history_mode="by_date"
        )
        for name in (*CAPABILITIES, DAILY_SIGNAL_CAPABILITY, FUTURES_OPEN_CAPABILITY)
    )

    def __init__(self, *, credentials):
        if credentials.field("marker") != CREDENTIAL_VALUE:
            raise ValueError("fixture authentication failed")

    @staticmethod
    def closed_week_before() -> date:
        return date(2026, 1, 5)

    @staticmethod
    def compatible(revision) -> bool:
        return revision.record.schema_version == "1" and revision.record.source == SOURCE

    @staticmethod
    def coverage(revision) -> Coverage:
        capability = revision.record.capability_id
        name = "coverage.json" if capability == "execution-costs" else "rows.json"
        with revision.open_verified(name) as stream:
            rows = json.load(stream)
        cells = frozenset(cell_key(capability, row) for row in rows)
        if capability != CATALOG_CAPABILITY:
            return Coverage(SOURCE, "1", cells, True, complete=True)
        clocks = {
            cell_key(capability, row): datetime.fromisoformat(row["known_at"]) for row in rows
        }
        fallback = datetime.combine(revision.record.window.start, time(7, 0), tzinfo=UTC)
        evidence = tuple(
            CatalogCompleteness(
                cell,
                revision.record.revision_id,
                revision.record.content_digest,
                clocks.get(cell, fallback),
            )
            for cell in sorted(cells, key=lambda item: (item.day or date.min, item.symbol or ""))
        )
        return Coverage(SOURCE, "1", cells, True, complete=True, catalog_completeness=evidence)

    @staticmethod
    def iter_events(revision, capability: str):
        name = "coverage.json" if capability == "execution-costs" else "rows.json"
        with revision.open_verified(name) as stream:
            rows = json.load(stream)
        for source in rows:
            row = dict(source)
            if capability == DAILY_SIGNAL_CAPABILITY:
                yield (
                    cell_key(capability, row),
                    datetime.fromisoformat(row["timestamp"]),
                    Bar(
                        symbol=row["symbol"],
                        exchange="CFFEX",
                        start=datetime.fromisoformat(row["start"]),
                        end=datetime.fromisoformat(row["timestamp"]),
                        open=3000.0,
                        high=3001.0,
                        low=2999.0,
                        close=row["close"],
                        volume=100,
                        extra={"known_at": row["known_at"]},
                    ),
                )
                continue
            if capability == CATALOG_CAPABILITY:
                for field in ("listing_date", "maturity_date"):
                    row[field] = date.fromisoformat(row[field])
                row["known_at"] = datetime.fromisoformat(row["known_at"])
                row["field_known_at"] = {
                    key: datetime.fromisoformat(value)
                    for key, value in row["field_known_at"].items()
                }
            elif capability == OBSERVATION_CAPABILITY:
                for field in ("open_interest", "volume", "close"):
                    if field in row and isinstance(row[field], dict):
                        row[field] = dict(
                            row[field],
                            known_at=datetime.fromisoformat(row[field]["known_at"]),
                        )
            yield cell_key(capability, row), datetime.fromisoformat(row["timestamp"]), row

    def acquire(self, cells, *, target_dir: Path):
        capability = next(iter(cells)).capability_id
        log_path = os.environ.get(CALLS_ENV)
        if log_path:
            entry = {
                "capability": capability,
                "days": sorted({cell.day.isoformat() for cell in cells if cell.day is not None}),
                "cells": len(cells),
                "subjects": sorted({cell.symbol for cell in cells if cell.symbol is not None}),
            }
            with Path(log_path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
        data = json.loads(Path(os.environ[DATA_ENV]).read_text(encoding="utf-8"))
        rows = [row for row in data.get(capability, []) if cell_key(capability, row) in cells]
        if not rows:
            return ()
        rows.sort(key=lambda row: (row["timestamp"], row.get("symbol") or ""))
        if capability == "execution-costs":
            # Like a binding-aware cost source, fetch only the bound contracts of each day.
            binding = current_contract_binding()
            if binding is not None and binding.by_day:
                rows = [
                    row
                    for row in rows
                    if row["symbol"] in (binding.for_day(date.fromisoformat(row["day"])) or ())
                ]
            destinations = []
            for day in sorted({row["day"] for row in rows}):
                batch = _JsonExport(
                    [row for row in rows if row["day"] == day],
                    ("day", "subject", "timestamp"),
                )
                destination = target_dir / f"{capability}-{day}-{batch.digest}"
                stamp = date.fromisoformat(day)
                publish_revision(
                    batch,
                    capability,
                    Window(start=stamp, end=stamp),
                    destination,
                    receipt_name="receipt.json",
                )
                destinations.append(destination)
            return tuple(destinations)
        days = [cell_key(capability, row).day for row in rows]
        batch = _JsonExport(rows)
        destination = target_dir / f"{capability}-{batch.digest}"
        publish_revision(
            batch,
            capability,
            Window(start=min(days), end=max(days)),
            destination,
            receipt_name="receipt.json",
        )
        return (destination,)


class WarmupWeightStrategy(WeightStub):
    warmup_sessions = 252
    lookback_sessions = 252

    def demands(self, start: date, end: date) -> list[CoverageCell]:
        days = tuple(dict.fromkeys((*getattr(self, "warmup_dates", ()), *self.sessions)))
        return [
            CoverageCell("example-bars", day, product) for day in days for product in self.products
        ]


DAL_PROVIDERS = {
    SOURCE: CanonicalFixtureProvider,
    BAR_PROVIDER: _BAR_DAILY_SPEC,
    CAT_PROVIDER: _CAT_SPEC,
    TERMS_PROVIDER: _TERMS_SPEC,
}
STRATEGIES = {"WeightStub": WeightStub, "WarmupWeightStrategy": WarmupWeightStrategy}
