"""Public synthetic inputs for the daily spot batch CLI test."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime

from joseph_api import RevisionFile, RevisionRecord, RevisionWindow
from joseph_dal import CapabilityDeclaration, CoverageCell, Window, publish_revision
from joseph_dal.coverage import Coverage

SYMBOL = "SSE.SYNTH"
DAYS = (date(2025, 1, 2), date(2025, 1, 3))
MULTI_SYMBOLS = (SYMBOL, "SSE.TWO", "SSE.THREE", "SSE.FOUR")


def _cell(capability, row):
    return CoverageCell(
        capability, date.fromisoformat(row.get("day", row["timestamp"][:10])), row["subject"]
    )


class SpotFixtureProvider:
    provider_id = "spot-fixture"
    transports = ("file",)
    published_only = True
    capabilities = tuple(
        CapabilityDeclaration(
            capability_id=name, schema_version="1", source="spot-fixture", history_mode="by_date"
        )
        for name in ("spot-bars", "trading_calendar", "spot-distributions", "bundle")
    )

    @staticmethod
    def compatible(revision):
        return revision.record.schema_version == "1"

    @staticmethod
    def coverage(revision):
        with revision.open_verified("rows.json") as stream:
            rows = json.load(stream)
        return Coverage(
            "spot-fixture",
            "1",
            frozenset(_cell(revision.record.capability_id, row) for row in rows),
            True,
        )

    @staticmethod
    def calendar(revision):
        with revision.open_verified("rows.json") as stream:
            rows = json.load(stream)
        return [row for row in rows if row.get("type") == "calendar"]

    @staticmethod
    def iter_events(revision, capability):
        with revision.open_verified("rows.json") as stream:
            rows = json.load(stream)
        for row in sorted(rows, key=lambda item: item["timestamp"]):
            if row.get("type") == "calendar":
                continue
            yield (
                _cell(capability, row),
                datetime.fromisoformat(row["timestamp"]).astimezone(UTC),
                row,
            )


class _Rows:
    def __init__(self, rows):
        self.data = json.dumps(rows, sort_keys=True).encode()

    def export(self, capability, window, out_dir):
        (out_dir / "rows.json").write_bytes(self.data)
        files = (
            RevisionFile(
                path="rows.json", size=len(self.data), digest=hashlib.sha256(self.data).hexdigest()
            ),
        )
        digest = RevisionRecord.compute_content_digest(capability, "1", "spot-fixture", files)
        return RevisionRecord(
            revision_id=digest,
            capability_id=capability,
            schema_version="1",
            source="spot-fixture",
            content_digest=digest,
            window=RevisionWindow(start=window.start, end=window.end),
            files=files,
        )


def publish_fixture(
    root,
    *,
    repeated=False,
    multi=False,
    combined=False,
    missing=None,
    missing_calendar=None,
    missing_bar=None,
):
    rows = {
        "trading_calendar": [
            {
                "day": f"2025-01-0{day}",
                "subject": None,
                "timestamp": f"2025-01-0{day}T15:00:00+08:00",
                "is_trading": day in (2, 3),
            }
            for day in range(2, 6)
        ],
        "spot-bars": [
            {
                "day": day.isoformat(),
                "subject": SYMBOL,
                "symbol": SYMBOL,
                "timestamp": f"{day.isoformat()}T15:00:00+08:00",
                "open": 2,
                "high": 4,
                "low": 1,
                "close": 3,
                "volume": 1000,
            }
            for day in DAYS
        ],
        "spot-distributions": [
            {
                "day": "2025-01-02",
                "subject": SYMBOL,
                "timestamp": "2025-01-02T09:00:00+08:00",
                "event_id": "distribution-1",
                "symbol": SYMBOL,
                "publication_date": "2025-01-02",
                "record_date": "2025-01-03",
                "ex_date": "2025-01-04",
                "payment_date": "2025-01-05",
                "amount_per_unit": "0.1",
            }
        ],
    }
    if repeated:
        rows["trading_calendar"][2]["is_trading"] = True
        rows["spot-bars"].append(
            {**rows["spot-bars"][-1], "day": "2025-01-04", "timestamp": "2025-01-04T15:00:00+08:00"}
        )
    if multi:
        rows["trading_calendar"][2]["is_trading"] = True
        rows["spot-bars"] = [
            {
                **row,
                "day": f"2025-01-0{day}",
                "timestamp": f"2025-01-0{day}T15:00:00+08:00",
                "symbol": symbol,
                "subject": symbol,
            }
            for row in rows["spot-bars"][:1]
            for day in (2, 3, 4)
            for symbol in MULTI_SYMBOLS
        ]
    if missing_calendar:
        rows["trading_calendar"] = [
            row for row in rows["trading_calendar"] if row["day"] != missing_calendar
        ]
    if missing_bar:
        rows["spot-bars"] = [row for row in rows["spot-bars"] if row["day"] != missing_bar]
    if missing:
        rows["spot-distributions"][0].pop(missing)
    if combined:
        rows = {
            "bundle": [
                {**row, "type": kind}
                for capability, kind in (
                    ("spot-bars", "bar"),
                    ("spot-distributions", "distribution"),
                )
                for row in rows[capability]
            ]
            + [{**row, "type": "calendar"} for row in rows["trading_calendar"]]
        }
    result = {}
    for capability, values in rows.items():
        destination = root / capability
        publish_revision(
            _Rows(values),
            capability,
            Window(start=date(2025, 1, 2), end=date(2025, 1, 5)),
            destination,
            receipt_name="receipt.json",
        )
        result[capability] = [str(destination)]
    return result


@dataclass(frozen=True)
class SpotFixtureCost:
    symbol: str
    trading_date: date
    known_at: datetime
    rate: float = 0.01
    fixed_per_lot: float = 0
    multiplier: float = 1
    close_rate: float | None = None
    close_today_rate: float | None = None
    close_fixed_per_lot: float | None = None
    close_today_fixed_per_lot: float | None = None


class SpotFixtureCosts:
    @staticmethod
    def cost(symbol, trading_day, at):
        return SpotFixtureCost(symbol, trading_day, at)


class SpotWeightFixture:
    target_kind = "weights"
    products = (SYMBOL,)
    timezone = "Asia/Shanghai"
    planning = "calendar"
    warmup_sessions = 0
    clock = "spot-bars"
    lookback_sessions = 0
    session_admission = False
    decision_timing = "next_close"

    def plan(self, sessions, warmup_sessions):
        self.sessions = list(sessions)
        self.warmup_dates = list(warmup_sessions)

    def demands(self, start, end):
        return [CoverageCell("spot-bars", day, SYMBOL) for day in self.sessions]

    def decide(self, as_of, view):
        if as_of.date() == DAYS[0] and any(
            datetime.fromisoformat(row["timestamp"]) == as_of for row in view.rows(self.clock)
        ):
            return [(SYMBOL, 1.0)]
        return []


class WarmupWeightFixture(SpotWeightFixture):
    warmup_sessions = 1


class InsufficientWarmupWeightFixture(SpotWeightFixture):
    warmup_sessions = 2


class NoDecisionFixture(SpotWeightFixture):
    def decide(self, as_of, view):
        return []


class JournalWeightFixture(SpotWeightFixture):
    def __init__(self):
        self.records = []
        self.count = 0

    def decide(self, as_of, view):
        self.count += 1
        self.records.append({"call": self.count, "date": str(as_of.date())})
        return super().decide(as_of, view)

    def drain_decision_records(self):
        records, self.records = self.records, []
        return records


class RepeatedWeightFixture(SpotWeightFixture):
    def decide(self, as_of, view):
        if as_of.date() in DAYS:
            return [(SYMBOL, 1.0)]
        return []


class CashWeightFixture(SpotWeightFixture):
    def decide(self, as_of, view):
        if as_of.date() == DAYS[0]:
            return [(SYMBOL, 1.0)]
        if as_of.date() == DAYS[1]:
            return [(SYMBOL, 0.0)]
        return []


class MultiWeightFixture(SpotWeightFixture):
    products = MULTI_SYMBOLS
    weight = 0.25

    def demands(self, start, end):
        return [
            CoverageCell("spot-bars", day, symbol)
            for day in self.sessions
            for symbol in self.products
        ]

    def decide(self, as_of, view):
        return [(symbol, self.weight) for symbol in self.products] if as_of.date() in DAYS else []


class OvercommitWeightFixture(MultiWeightFixture):
    weight = 0.3


DAL_PROVIDERS = {"spot-fixture": SpotFixtureProvider}
STRATEGIES = {
    "SpotWeightFixture": SpotWeightFixture,
    "WarmupWeightFixture": WarmupWeightFixture,
    "InsufficientWarmupWeightFixture": InsufficientWarmupWeightFixture,
    "NoDecisionFixture": NoDecisionFixture,
    "JournalWeightFixture": JournalWeightFixture,
    "RepeatedWeightFixture": RepeatedWeightFixture,
    "CashWeightFixture": CashWeightFixture,
    "MultiWeightFixture": MultiWeightFixture,
    "OvercommitWeightFixture": OvercommitWeightFixture,
}
COST_INPUTS = SpotFixtureCosts()
