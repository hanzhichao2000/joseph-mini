"""A pinned Tick economics input cannot certify its own revision."""

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest
from joseph_dal.execution_costs import CostRecord

from joseph_mini.batch_tick_costs import tick_cost_revision
from joseph_mini.batch_tick_terms import load_tick_terms

START = datetime(2025, 1, 2, 10, tzinfo=UTC)
END = START + timedelta(days=1, seconds=1)
CONTRACTS = ("EX.A", "EX.B")
DAYS = (START.date(), END.date())
KNOWN = START - timedelta(seconds=1)


def document():
    return {
        "schema": "tick-terms-v1",
        "known_at": KNOWN.isoformat(),
        "risk": {
            "account_id": "a",
            "revision": "r1",
            "contracts": {
                s: {
                    "valid_from": START.isoformat(),
                    "valid_until": (END + timedelta(seconds=1)).isoformat(),
                    "allowed": [
                        ["BUY", "OPEN"],
                        ["SELL", "CLOSE_TODAY"],
                        ["SELL", "CLOSE_YESTERDAY"],
                    ],
                    "max_long": 10,
                    "max_short": 0,
                }
                for s in CONTRACTS
            },
        },
        "records": [
            {
                "symbol": s,
                "day": d.isoformat(),
                "known_at": KNOWN.isoformat(),
                "rate": 0,
                "fixed_per_lot": 2,
                "multiplier": 10,
                "close_rate": 0,
                "close_today_rate": 0,
                "close_fixed_per_lot": 2,
                "close_today_fixed_per_lot": 2,
                "margin_rate": 0.1,
                "settlement": 100,
                "settlement_known_at": datetime.combine(d, START.time(), tzinfo=UTC).isoformat(),
            }
            for d in DAYS
            for s in CONTRACTS
        ],
    }


def fee_pin():
    coverage = frozenset((s, d) for s in CONTRACTS for d in DAYS)
    rows = [CostRecord(s, d, KNOWN, 0, 2, 10, 0, 0, 2, 2) for s, d in sorted(coverage)]
    return tick_cost_revision(START, END, rows, coverage)


def load(tmp_path, data, *, fee=None, digest=None):
    raw = json.dumps(data).encode()
    path = tmp_path / "terms.json"
    path.write_bytes(raw)
    return load_tick_terms(
        path=path,
        expected_sha256=digest or sha256(raw).hexdigest(),
        expected_fee_revision=fee or fee_pin(),
        window_start=START,
        window_end=END,
        contracts=CONTRACTS,
        account_id="a",
    )


def test_independently_pinned_complete_window(tmp_path):
    terms = load(tmp_path, document())
    assert terms.days == DAYS and terms.costs.revision == fee_pin()
    assert terms.settlements[DAYS[0]][CONTRACTS[0]] == 100
    assert terms.risk["contracts"][CONTRACTS[1]]["max_long"] == 10


@pytest.mark.parametrize(
    "damage", ["digest", "fee", "late", "missing", "duplicate", "risk", "nan", "coerced"]
)
def test_untrusted_or_incomplete_terms_are_rejected(tmp_path, damage):
    data = document()
    kw = {}
    if damage == "digest":
        kw["digest"] = "0" * 64
    elif damage == "fee":
        kw["fee"] = "0" * 64
    elif damage == "late":
        data["records"][0]["known_at"] = (START + timedelta(microseconds=1)).isoformat()
    elif damage == "missing":
        data["records"].pop()
    elif damage == "duplicate":
        data["records"].append(data["records"][0])
    elif damage == "risk":
        data["risk"]["contracts"].pop(CONTRACTS[0])
    elif damage == "nan":
        data["records"][0]["settlement"] = float("nan")
    else:
        data["records"][0]["fixed_per_lot"] = True
    with pytest.raises(ValueError, match="invalid pinned tick terms"):
        load(tmp_path, data, **kw)


def test_terms_reject_submicrosecond_before_parsing(tmp_path):
    data = document()
    data["records"][0]["known_at"] = "2025-01-02T09:59:59.000000001+00:00"
    with pytest.raises(ValueError, match="invalid pinned tick terms"):
        load(tmp_path, data)


def test_duplicate_terms_keys_are_rejected(tmp_path):
    raw = json.dumps(document()).encode().replace(b'"schema":', b'"schema": "x", "schema":', 1)
    path = tmp_path / "terms.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="invalid pinned tick terms"):
        load_tick_terms(
            path=path,
            expected_sha256=sha256(raw).hexdigest(),
            expected_fee_revision=fee_pin(),
            window_start=START,
            window_end=END,
            contracts=CONTRACTS,
            account_id="a",
        )


def test_terms_reject_compact_iso_submicrosecond_before_parsing(tmp_path):
    data = document()
    data["records"][0]["settlement_known_at"] = "20250102T100003.0000009Z"
    with pytest.raises(ValueError, match="invalid pinned tick terms"):
        load(tmp_path, data)


def test_research_source_and_terms_keep_nanosecond_clock_or_fail_closed():
    from importlib import import_module
    from importlib.util import find_spec

    from joseph_mini.batch_tick_research import _clock
    from joseph_mini.batch_tick_terms import _utc

    text = "2025-01-02T10:00:00.000000001Z"
    if find_spec("joseph_api.clock") is None:
        with pytest.raises(ValueError, match="exact ISO UTC timestamp"):
            _utc(text, nanosecond=True)
        with pytest.raises(ValueError, match="exact ISO UTC timestamp"):
            _clock(text)
        return
    exact = import_module("joseph_api.clock").EpochNanosecond
    instant = exact.parse(text)
    assert _utc(text, nanosecond=True) == _clock(text) == _clock(instant) == instant
    assert _clock(instant) > START
    assert _clock(instant) != _clock("2025-01-02T10:00:00.000000002Z")


@pytest.mark.parametrize(
    "value",
    [
        "2025-01-02T10:00:00,000000001Z",
        "2025-01-02T10:00:00.0000000001Z",
        "20250102T100000.0000001Z",
    ],
)
def test_noncanonical_submicrosecond_clocks_are_never_rounded(value):
    from joseph_mini.batch_tick_research import _clock
    from joseph_mini.batch_tick_terms import _utc

    with pytest.raises(ValueError):
        _utc(value, nanosecond=True)
    with pytest.raises(ValueError):
        _utc(value)
    with pytest.raises(ValueError):
        _clock(value)


def test_research_source_microseconds_preserve_original_offset():
    from joseph_mini.batch_tick_research import _clock

    stamp = "2025-01-02T18:00:00.000001+08:00"
    assert _clock(stamp).isoformat() == stamp
    assert _clock(datetime.fromisoformat(stamp)) == START + timedelta(microseconds=1)
    with pytest.raises(ValueError, match="no offset"):
        _clock("2025-01-02T10:00:00")
