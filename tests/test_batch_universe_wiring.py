import json
from datetime import date, datetime
from importlib.metadata import version

import pytest
import yaml
from joseph_dal import CapabilityDeclaration
from joseph_dal.coverage import CatalogCompleteness, Coverage, CoverageCell
from test_batch_weights import env_builder, rows, run

from joseph_mini.batch import BatchError


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [("CFFEX.IF%1", True), ("CFFEX.IF2502", False), ("CFFEX.IF%0", False)],
)
def test_selector_classification_uses_dal_syntax(symbol, expected):
    from joseph_mini.batch_universe import is_selector

    assert is_selector(symbol) is expected


@pytest.mark.parametrize("symbol", ["CFFEX.IF%0", "CFFEX.IF%1%1"])
def test_malformed_universe_selector_is_rejected(tmp_path, monkeypatch, symbol):
    from joseph_mini.batch_config import ConfigError

    path = env_builder(tmp_path, monkeypatch)(rows(), universe=None)
    config = yaml.safe_load(path.read_text())
    config["strategies"][0]["params"] = {}
    config["universe"] = {"symbols": [{"symbol": symbol}]}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match="invalid selector") as error:
        run(tmp_path, path)
    assert symbol in str(error.value)
    assert not (tmp_path / "out").exists()


def test_fixed_primary_runs_without_universe_plugin(tmp_path, monkeypatch):
    from test_batch_futures_v2 import configure

    config_path, _ = configure(tmp_path, monkeypatch)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF2502"
    config_path.write_text(yaml.safe_dump(config))

    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    result = run(tmp_path, config_path)
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0
    assert (tmp_path / "out" / "run.json").exists()


def test_selector_primary_runs_with_universe_plugin(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    import batch_fixture

    provider = batch_fixture.FixtureProvider
    additions = ("future-contract-catalog", "contract-observation")
    monkeypatch.setattr(
        provider,
        "capabilities",
        provider.capabilities
        + tuple(
            CapabilityDeclaration(
                capability_id=name, schema_version="1", source="fixture", history_mode="by_date"
            )
            for name in additions
        ),
    )
    original_coverage = provider.coverage
    original_events = provider.iter_events

    def coverage(revision):
        result = original_coverage(revision)
        if revision.record.capability_id != "future-contract-catalog":
            return result
        with revision.open_verified("rows.json") as stream:
            catalog = json.load(stream)
        known = (
            datetime.fromisoformat(catalog[0]["known_at"])
            if catalog
            else datetime.fromisoformat(
                f"{revision.record.window.start.isoformat()}T07:00:00+00:00"
            )
        )
        requested = CoverageCell(
            "future-contract-catalog", revision.record.window.start, "CFFEX.IF"
        )
        cells = result.cells or frozenset({requested})
        evidence = tuple(
            CatalogCompleteness(
                cell, revision.record.revision_id, revision.record.content_digest, known
            )
            for cell in cells
        )
        return Coverage("fixture", "1", cells, True, complete=True, catalog_completeness=evidence)

    def events(revision, capability):
        for cell, stamp, row in original_events(revision, capability):
            if capability == "future-contract-catalog":
                for field in ("listing_date", "maturity_date"):
                    row[field] = date.fromisoformat(row[field])
                row["known_at"] = datetime.fromisoformat(row["known_at"])
                row["field_known_at"] = {
                    key: datetime.fromisoformat(value)
                    for key, value in row["field_known_at"].items()
                }
            elif capability == "contract-observation":
                for field in ("open_interest", "volume", "close"):
                    if field in row:
                        row[field]["known_at"] = datetime.fromisoformat(row[field]["known_at"])
            yield cell, stamp, row

    monkeypatch.setattr(provider, "coverage", staticmethod(coverage))
    monkeypatch.setattr(provider, "iter_events", staticmethod(events))
    data = rows()
    data["future-contract-catalog"] = []
    data["contract-observation"] = []
    for day in ("2024-12-31", "2025-01-02"):
        known = f"{day}T07:00:00+00:00"
        for symbol, oi in (("CFFEX.IF2502", 2000), ("CFFEX.IF2503", 1000)):
            data["future-contract-catalog"].append(
                {
                    "day": day,
                    "subject": "CFFEX.IF",
                    "timestamp": known,
                    "symbol": symbol,
                    "product": "CFFEX.IF",
                    "listing_date": "2024-06-01",
                    "maturity_date": "2025-02-21",
                    "known_at": known,
                    "field_known_at": {
                        key: known for key in ("symbol", "product", "listing_date", "maturity_date")
                    },
                }
            )
            data["contract-observation"].append(
                {
                    "day": day,
                    "subject": symbol,
                    "timestamp": known,
                    "symbol": symbol,
                    "trading_date": day,
                    "open_interest": {"value": oi, "known_at": known},
                }
            )
    config_path = build(data, universe=None)
    config = yaml.safe_load(config_path.read_text())
    config["universe"] = {"plugins": ["futures"], "filters": {}}
    config["dal"]["sources"].update({name: ["fixture"] for name in additions})
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    config_path.write_text(yaml.safe_dump(config))

    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    result = run(tmp_path, config_path)
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0
    entries = result.run["strategies"][0]["universe"]
    assert all(
        entry["rule"] == {"name": "%1", "version": version("joseph-dal")} for entry in entries
    )
    receipt = entries[0]["receipt"]
    assert receipt["plugin"] == "futures"
    assert receipt["selector"] == "CFFEX.IF%1"
    assert receipt["instance"] == "strategy-1"
    assert receipt["filters"] == {}
    assert receipt["input_identities"]
    assert receipt["day"] == "2025-01-02"
    assert receipt["previous_day"] == "2024-12-31"


@pytest.mark.parametrize(
    ("selector", "winner"),
    [
        ("CFFEX.IF%1", "CFFEX.IF2502"),
        ("CFFEX.IF@1", "CFFEX.IF2503"),
        ("CFFEX.IF$1", "CFFEX.IF2502"),
        ("CFFEX.IF*1", "CFFEX.IF2503"),
    ],
)
def test_all_selectors_reach_batch_replay(tmp_path, monkeypatch, selector, winner):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["future-contract-catalog"]:
        if selector == "CFFEX.IF@1" and row["symbol"] == "CFFEX.IF2502":
            row["maturity_date"] = "2025-01-02"
    for row in data["contract-observation"]:
        symbol = row["symbol"]
        if selector == "CFFEX.IF%1":
            row["open_interest"]["value"] = 3000 if symbol == "CFFEX.IF2502" else 1000
        elif selector == "CFFEX.IF$1":
            row["volume"] = {
                "value": 100 if symbol == "CFFEX.IF2502" else 10,
                "known_at": row["open_interest"]["known_at"],
            }
            row["close"] = {
                "value": 4000 if symbol == "CFFEX.IF2502" else 3000,
                "known_at": row["open_interest"]["known_at"],
            }
        elif selector == "CFFEX.IF*1":
            row["open_interest"]["value"] = 3000 if symbol == "CFFEX.IF2503" else 1000
            row["volume"] = {
                "value": 100 if symbol == "CFFEX.IF2503" else 10,
                "known_at": row["open_interest"]["known_at"],
            }
            row["close"] = {
                "value": 4000 if symbol == "CFFEX.IF2503" else 3000,
                "known_at": row["open_interest"]["known_at"],
            }
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["primary_instrument"] = selector
    config_path.write_text(yaml.safe_dump(config))
    result = run(tmp_path, config_path)
    entries = [
        entry for entry in result.run["strategies"][0]["universe"] if entry["day"] == "2025-01-03"
    ]
    assert entries and all(entry["contract"] == winner for entry in entries)
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0


@pytest.mark.parametrize("kind", ["catalog_missing", "catalog_late", "observation_late"])
def test_futures_selector_rejects_invalid_field_clocks(tmp_path, monkeypatch, kind):
    from joseph_dal.futures_universe import FuturesUniverseFilter

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    if kind.startswith("catalog"):
        row = data["future-contract-catalog"][0]
        if kind == "catalog_missing":
            del row["field_known_at"]["maturity_date"]
        else:
            row["field_known_at"]["maturity_date"] = "2025-01-02T15:00:00+00:00"
    else:
        data["contract-observation"][0]["open_interest"]["known_at"] = "2025-01-02T15:00:00+00:00"
    calls = []
    demand = FuturesUniverseFilter.observation_demand
    resolve = FuturesUniverseFilter.resolve

    def track_demand(self, *args, **kwargs):
        calls.append("demand")
        return demand(self, *args, **kwargs)

    def track_resolve(self, *args, **kwargs):
        calls.append("resolve")
        return resolve(self, *args, **kwargs)

    monkeypatch.setattr(FuturesUniverseFilter, "observation_demand", track_demand)
    monkeypatch.setattr(FuturesUniverseFilter, "resolve", track_resolve)
    with pytest.raises(BatchError):
        run(tmp_path, _selector_config(build, data))
    assert "demand" in calls
    assert ("resolve" in calls) == (kind == "observation_late")


def test_null_day_without_clock_events_still_exits_holdings(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2025-01-02")
    data["example-bars"] = [row for row in data["example-bars"] if row["day"] != "2025-01-03"]
    from weight_stub import WeightStub

    monkeypatch.setattr(
        WeightStub,
        "demands",
        lambda self, start, end: [CoverageCell("example-bars", date(2025, 1, 2), "IF")],
    )
    result = run(tmp_path, _selector_config(build, data))
    assert result.instances["strategy-1"].tables["daily"]["trading_date"].to_pylist() == [
        date(2025, 1, 2),
        date(2025, 1, 3),
    ]
    fills = result.instances["strategy-1"].tables["fills"]
    orders = result.instances["strategy-1"].tables["orders"]
    assert any(row["kind"] == "decision" and row["offset"] == "CLOSE" for row in orders.to_pylist())
    assert fills["offset"].to_pylist()[-1] == "CLOSE"
    assert result.instances["strategy-1"].tables["positions"]["trading_date"].to_pylist() == [
        date(2025, 1, 2)
    ]


@pytest.mark.parametrize("listed", [False, True])
def test_clockless_flat_session(tmp_path, monkeypatch, listed):
    from weight_stub import WeightStub

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    first = date(2025, 1, 2)
    prior = "2024-12-31"
    data = _selector_data_with_null_on(None if listed else prior)
    data["example-bars"] = [row for row in data["example-bars"] if row["day"] != first.isoformat()]
    monkeypatch.setattr(
        WeightStub,
        "demands",
        lambda self, start, end: [CoverageCell("example-bars", date(2025, 1, 3), "IF")],
    )
    if listed:
        # The prior session's evidence arrives before the first execution
        # bar at 09:35 local, but after midnight on the replay date.
        known = "2025-01-02T00:30:00+00:00"
        for row in data["future-contract-catalog"]:
            if row["day"] == prior:
                row["timestamp"] = row["known_at"] = known
                row["field_known_at"] = dict.fromkeys(row["field_known_at"], known)
        for row in data["contract-observation"]:
            if row["day"] == prior:
                row["timestamp"] = row["open_interest"]["known_at"] = known
    else:
        data["future-bar-minute"] = [
            row for row in data["future-bar-minute"] if row["day"] != first.isoformat()
        ]

    result = run(tmp_path, _selector_config(build, data))
    assert result.instances["strategy-1"].tables["daily"]["trading_date"].to_pylist() == [
        first,
        date(2025, 1, 3),
    ]
    if not listed:
        entry = result.run["strategies"][0]["universe"][0]
        assert entry["day"] == first.isoformat()
        assert entry["status"] == "null"


def _selector_data_with_null_on(second_day):
    data = rows()
    data["future-contract-catalog"] = []
    data["contract-observation"] = []
    for day in ("2024-12-31", "2025-01-02"):
        known = f"{day}T07:00:00+00:00"
        if day == second_day:
            continue
        for symbol, oi in (("CFFEX.IF2502", 2000), ("CFFEX.IF2503", 1000)):
            data["future-contract-catalog"].append(
                {
                    "day": day,
                    "subject": "CFFEX.IF",
                    "timestamp": known,
                    "symbol": symbol,
                    "product": "CFFEX.IF",
                    "listing_date": "2024-06-01",
                    "maturity_date": "2025-02-21",
                    "known_at": known,
                    "field_known_at": {
                        key: known for key in ("symbol", "product", "listing_date", "maturity_date")
                    },
                }
            )
            data["contract-observation"].append(
                {
                    "day": day,
                    "subject": symbol,
                    "timestamp": known,
                    "symbol": symbol,
                    "trading_date": day,
                    "open_interest": {"value": oi, "known_at": known},
                }
            )
    return data


def _activate_selector_fixture(monkeypatch):
    import batch_fixture

    provider = batch_fixture.FixtureProvider
    additions = ("future-contract-catalog", "contract-observation")
    monkeypatch.setattr(
        provider,
        "capabilities",
        provider.capabilities
        + tuple(
            CapabilityDeclaration(
                capability_id=name, schema_version="1", source="fixture", history_mode="by_date"
            )
            for name in additions
        ),
    )
    original_coverage = provider.coverage
    original_events = provider.iter_events

    def coverage(revision):
        result = original_coverage(revision)
        if revision.record.capability_id != "future-contract-catalog":
            return result
        with revision.open_verified("rows.json") as stream:
            catalog = json.load(stream)
        known = (
            datetime.fromisoformat(catalog[0]["known_at"])
            if catalog
            else datetime.fromisoformat(
                f"{revision.record.window.start.isoformat()}T07:00:00+00:00"
            )
        )
        requested = CoverageCell(
            "future-contract-catalog", revision.record.window.start, "CFFEX.IF"
        )
        cells = result.cells or frozenset({requested})
        evidence = tuple(
            CatalogCompleteness(
                cell, revision.record.revision_id, revision.record.content_digest, known
            )
            for cell in cells
        )
        return Coverage("fixture", "1", cells, True, complete=True, catalog_completeness=evidence)

    def events(revision, capability):
        for cell, stamp, row in original_events(revision, capability):
            if capability == "future-contract-catalog":
                for field in ("listing_date", "maturity_date"):
                    row[field] = date.fromisoformat(row[field])
                row["known_at"] = datetime.fromisoformat(row["known_at"])
                row["field_known_at"] = {
                    key: datetime.fromisoformat(value)
                    for key, value in row["field_known_at"].items()
                }
            elif capability == "contract-observation":
                for field in ("open_interest", "volume", "close"):
                    if field in row:
                        row[field]["known_at"] = datetime.fromisoformat(row[field]["known_at"])
            yield cell, stamp, row

    original_acquire = provider.acquire

    def acquire(self, cells, *, target_dir):
        roots = original_acquire(self, cells, target_dir=target_dir)
        if roots or next(iter(cells)).capability_id != "future-contract-catalog":
            return roots
        from joseph_dal import Window

        days = [cell.day for cell in cells]
        destination = target_dir / "future-contract-catalog-empty"
        batch_fixture.publish_revision(
            batch_fixture._Rows([]),
            "future-contract-catalog",
            Window(start=min(days), end=max(days)),
            destination,
            receipt_name="receipt.json",
        )
        return (destination,)

    monkeypatch.setattr(provider, "acquire", acquire)
    monkeypatch.setattr(provider, "coverage", staticmethod(coverage))
    monkeypatch.setattr(provider, "iter_events", staticmethod(events))
    return additions


def _selector_config(build, data):
    config_path = build(data, universe=None)
    config = yaml.safe_load(config_path.read_text())
    config["universe"] = {"plugins": ["futures"], "filters": {}}
    additions = ("future-contract-catalog", "contract-observation")
    config["dal"]["sources"].update({name: ["fixture"] for name in additions})
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    config_path.write_text(yaml.safe_dump(config))
    return config_path


@pytest.mark.parametrize(
    "unavailable", [None, "missing", "late", "unknown", "late_holiday", "late_field", "hole"]
)
def test_expiry_calendar_extends_past_last_session_only_for_selection(
    tmp_path, monkeypatch, unavailable
):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["future-contract-catalog"]:
        if row["symbol"] == "CFFEX.IF2502":
            row["maturity_date"] = "2025-01-06"
    calendar = data["trading-calendar"]
    published = "2024-12-30T00:00:00+00:00"
    for row in calendar:
        row["known_at"] = published
    for n in (4, 5, 6, 7):
        if n == 7 and unavailable == "missing":
            continue
        day = f"2025-01-0{n}"
        calendar.append(
            {
                "day": day,
                "subject": None,
                "timestamp": day + "T00:00:00+00:00",
                "is_trading": n >= 6,
                "known_at": published,
            }
        )
    if unavailable == "late":
        calendar[-1]["known_at"] = "2025-01-03T22:00:00+00:00"
    if unavailable == "late_holiday":
        calendar[-3]["known_at"] = "2025-01-03T22:00:00+00:00"
    if unavailable == "late_field":
        calendar[-1]["availability"] = {"is_trading": "2025-01-03T22:00:00+00:00"}
    if unavailable == "hole":
        del calendar[-3]
    if unavailable == "unknown":
        del calendar[-1]["known_at"]
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["universe"]["filters"] = {"futures": {"min_sessions_before_expiry": 1}}
    config_path.write_text(yaml.safe_dump(config))
    if unavailable:
        with pytest.raises(BatchError, match="calendar"):
            run(tmp_path, config_path)
        return
    result = run(tmp_path, config_path)
    strategy = result.run["strategies"][0]
    assert strategy["sessions"] == ["2025-01-02", "2025-01-03"]
    assert {(entry["day"], entry["contract"]) for entry in strategy["universe"]} == {
        ("2025-01-02", "CFFEX.IF2502"),
        ("2025-01-03", "CFFEX.IF2503"),
    }


@pytest.mark.parametrize("missing", [None, "bar", "settlement"])
def test_null_universe_exits_existing_position(tmp_path, monkeypatch, missing):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2025-01-02")
    if missing == "bar":
        data["future-bar-minute"] = [
            row
            for row in data["future-bar-minute"]
            if (row["day"], row["symbol"]) != ("2025-01-03", "CFFEX.IF2502")
        ]
    elif missing == "settlement":
        for row in data["future-bar"]:
            if (row["day"], row["symbol"]) == ("2025-01-03", "CFFEX.IF2502"):
                row["settle"] = None
    config_path = _selector_config(build, data)
    if missing:
        diagnosis = "missing future-bar-minute" if missing == "bar" else "settlement gap"
        with pytest.raises(BatchError, match=rf"{diagnosis}.*CFFEX.IF2502"):
            run(tmp_path, config_path)
        return

    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    from joseph_mini.portfolio import EpisodeSizing

    released = []
    release = EpisodeSizing.release

    def record_release(self, instance):
        released.append(instance)
        release(self, instance)

    monkeypatch.setattr(EpisodeSizing, "release", record_release)
    result = run(tmp_path, config_path)
    fills = result.instances["strategy-1"].tables["fills"]
    positions = result.instances["strategy-1"].tables["positions"]
    assert released == ["strategy-1"]
    assert fills.num_rows > 0
    assert fills["offset"].to_pylist()[-1] == "CLOSE"
    assert positions["trading_date"].to_pylist() == [date(2025, 1, 2)]
    null_entries = [
        entry for entry in result.run["strategies"][0]["universe"] if entry["status"] == "null"
    ]
    assert len(null_entries) == 1
    assert null_entries[0]["receipt"]["day"] == "2025-01-03"


def test_partial_null_exit_keeps_share_locked(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2025-01-02")
    for row in data["future-bar-minute"]:
        if row["day"] == "2025-01-03":
            row["volume"] = 2.0
    config_path = _selector_config(build, data)

    import joseph_trading_gw
    from weight_stub import WeightStub

    from joseph_mini.portfolio import EpisodeSizing

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    open_session = joseph_trading_gw.open_session
    monkeypatch.setattr(
        joseph_trading_gw,
        "open_session",
        lambda name, **kwargs: open_session(name, participation=0.5, **kwargs),
    )
    released = []
    monkeypatch.setattr(EpisodeSizing, "release", lambda self, instance: released.append(instance))
    from joseph_mini.trading.day_engine import TradingDayEngine

    replay_day = TradingDayEngine.replay_target_day

    def without_finalization(self, **kwargs):
        kwargs["finalize"] = False
        return replay_day(self, **kwargs)

    monkeypatch.setattr(TradingDayEngine, "replay_target_day", without_finalization)
    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match="replay failed") as error:
        run(tmp_path, config_path)
    assert "partial target order" in str(error.value.__cause__)
    assert not released


def test_null_universe_without_holdings_has_no_exit(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2024-12-31")
    config_path = _selector_config(build, data)

    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    result = run(tmp_path, config_path)
    fills = result.instances["strategy-1"].tables["fills"]
    assert date(2025, 1, 2) not in fills["trading_date"].to_pylist()
    null_entries = [
        entry for entry in result.run["strategies"][0]["universe"] if entry["status"] == "null"
    ]
    assert len(null_entries) == 1
    assert null_entries[0]["day"] == "2025-01-02"
    assert null_entries[0]["receipt"]["selector"] == "CFFEX.IF%1"


@pytest.mark.parametrize(
    ("weight", "requested", "active"),
    [(0.6, 2.0, True), (1.2, 4.0, True), (0.6, 1.0, False), (1.2, 2.0, False)],
)
def test_null_instance_and_opening_share(tmp_path, monkeypatch, weight, requested, active):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["future-bar"]:
        row["margin_rate"] = 1.0
        row["margin_rate_long"] = row["margin_rate"]
        row["margin_rate_short"] = row["margin_rate"]
        row["hedge_margin_rate_long"] = row["margin_rate"]
        row["hedge_margin_rate_short"] = row["margin_rate"]
    for day in ("2024-12-31", "2025-01-02"):
        known = f"{day}T07:00:00+00:00"
        data["future-contract-catalog"].append(
            {
                "day": day,
                "subject": "CFFEX.IM",
                "timestamp": known,
                "symbol": "CFFEX.IM2506",
                "product": "CFFEX.IM",
                "listing_date": "2025-06-01",
                "maturity_date": "2025-06-20",
                "known_at": known,
                "field_known_at": {
                    key: known for key in ("symbol", "product", "listing_date", "maturity_date")
                },
            }
        )
    for capability in ("example-bars", "future-bar"):
        additions = []
        for row in data[capability]:
            if row["subject"] != "IF":
                continue
            cloned = dict(row, subject="IM")
            cloned["symbol"] = cloned["symbol"].replace("IF", "IM")
            additions.append(cloned)
        data[capability].extend(additions)
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["weight"] = weight
    if not active:
        config["portfolios"][0]["klass"] = "EqualNotional"
        config["accounts"][0]["fractional_diagnostic"] = False
    config["strategies"].append(
        {
            "id": "strategy-2",
            "portfolio": "equal",
            "accounts": ["main"],
            "klass": "WeightStub",
            "params": {"products": ["IM"], "primary_instrument": "CFFEX.IM%1"},
        }
    )
    config_path.write_text(yaml.safe_dump(config))

    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    result = run(tmp_path, config_path)
    allocations = result.instances["strategy-1"].tables["allocations"].to_pylist()
    assert [row["share"] for row in allocations] == [3_000_000 if active else 1_500_000] * 4
    assert [row["requested_quantity"] for row in allocations] == [requested] * 4
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    if not active:
        assert fills[0]["fill_quantity"] == 1.0
    elif requested == 2.0:
        assert fills[0]["fill_quantity"] == 2.0
    else:
        assert fills[0]["fill_quantity"] == pytest.approx(3.333, abs=0.001)
    assert result.instances["strategy-2"].tables["fills"].num_rows == 0


@pytest.mark.parametrize(
    ("missing", "diagnosis"),
    [
        (None, None),
        ("market", r"missing future-bar-minute for CFFEX.IM2502 on 2025-01-03"),
        ("catalog", r"insufficient coverage for future-contract-catalog.*2024-12-31"),
        ("selector", r"invalid or unregistered Universe selector 'CFFEX.IM\*0'"),
    ],
)
def test_prelisting_market_admission(tmp_path, monkeypatch, missing, diagnosis):
    import batch_fixture

    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["contract-observation"]:
        row.update(volume=row["open_interest"], close=row["open_interest"])
    for capability in (
        "example-bars",
        "future-bar",
        "future-bar-minute",
        "future-contract-catalog",
        "contract-observation",
        "execution-costs",
    ):
        for row in list(data[capability]):
            if "IF" not in row["symbol"]:
                continue
            if capability == "future-bar-minute" and (
                row["day"] == "2025-01-02" or (missing == "market" and "IF2502" in row["symbol"])
            ):
                continue
            if (
                capability == "future-contract-catalog"
                and missing == "catalog"
                and row["day"] == "2024-12-31"
            ):
                continue
            clone = dict(row)
            for key in ("subject", "symbol", "product"):
                if clone.get(key) is not None:
                    clone[key] = clone[key].replace("IF", "IM")
            if capability == "future-contract-catalog":
                clone["listing_date"] = "2025-01-02"
            data[capability].append(clone)

    requested_bars = set()
    acquire = batch_fixture.FixtureProvider.acquire

    def track_bars(self, cells, *, target_dir):
        requested_bars.update(cell for cell in cells if cell.capability_id == "future-bar-minute")
        return acquire(self, cells, target_dir=target_dir)

    monkeypatch.setattr(batch_fixture.FixtureProvider, "acquire", track_bars)
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF*1"
    config["strategies"].append(
        {
            "id": "strategy-2",
            "portfolio": "equal",
            "accounts": ["main"],
            "klass": "WeightStub",
            "params": {
                "products": ["IM"],
                "primary_instrument": "CFFEX.IM*0" if missing == "selector" else "CFFEX.IM*1",
            },
        }
    )
    config_path.write_text(yaml.safe_dump(config))
    prelisting = date(2025, 1, 2)
    if diagnosis:
        with pytest.raises(BatchError, match=diagnosis):
            run(tmp_path, config_path)
    else:
        result = run(tmp_path, config_path)
        first, second = (result.instances[f"strategy-{i}"].tables for i in (1, 2))
        assert first["fills"]["trading_date"].to_pylist()[0] == prelisting
        assert first["allocations"]["share"].to_pylist()[0] == 3_000_000
        assert prelisting not in second["orders"]["trading_date"].to_pylist()
        assert prelisting not in second["allocations"]["trading_date"].to_pylist()
        assert set(second["allocations"]["trading_date"].to_pylist()) == {date(2025, 1, 3)}
        entries = result.run["strategies"][1]["universe"]
        assert entries[0]["status"] == "null"
        assert entries[0]["day"] == prelisting.isoformat()
        assert {entry["contract"] for entry in entries[1:]} == {"CFFEX.IM2502"}
        assert CoverageCell("future-bar-minute", date(2025, 1, 3), "IM", 5) in requested_bars
    assert CoverageCell("future-bar-minute", prelisting, "IM", 5) not in requested_bars


@pytest.mark.parametrize("first_weight", [0.0, 0.6])
def test_session_funding_moves_only_idle_principal(tmp_path, monkeypatch, first_weight):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2025-01-02")
    full = _selector_data_with_null_on(None)
    for capability in (
        "example-bars",
        "future-bar",
        "future-bar-minute",
        "future-contract-catalog",
        "contract-observation",
        "execution-costs",
    ):
        for row in full[capability]:
            if "IF" not in row["symbol"]:
                continue
            clone = dict(row)
            for key in ("subject", "symbol", "product"):
                if clone.get(key) is not None:
                    clone[key] = clone[key].replace("IF", "IM")
            data[capability].append(clone)
    for row in data["future-bar"]:
        row["margin_rate"] = 1.0
        row["margin_rate_long"] = row["margin_rate"]
        row["margin_rate_short"] = row["margin_rate"]
        row["hedge_margin_rate_long"] = row["margin_rate"]
        row["hedge_margin_rate_short"] = row["margin_rate"]
    for capability in ("example-bars", "future-bar-minute"):
        for row in data[capability]:
            if row["day"] == "2025-01-03" and row["subject"] == "IF":
                row["timestamp"] = row["timestamp"].replace("T01:35:", "T01:40:")
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"]["weight"] = first_weight
    config["strategies"].append(
        {
            "id": "strategy-2",
            "portfolio": "equal",
            "accounts": ["main"],
            "klass": "WeightStub",
            "params": {
                "products": ["IM"],
                "primary_instrument": "CFFEX.IM%1",
                "weights_by_day": {"2025-01-02": 0.0},
            },
        }
    )
    config_path.write_text(yaml.safe_dump(config))

    result = run(tmp_path, config_path)
    left, right = (result.instances[f"strategy-{i}"].tables for i in (1, 2))
    for tables in (left, right):
        entries = tables["ledger"].to_pylist()
        assert entries[0]["amount"] == 1_500_000
    transfers = [
        [row for row in tables["ledger"].to_pylist() if row["entry_type"] == "PORTFOLIO_TRANSFER"]
        for tables in (left, right)
    ]
    assert right["allocations"].to_pylist()[-1]["share"] == 3_000_000
    fill = right["fills"].to_pylist()[0]
    assert fill["trading_date"] == date(2025, 1, 3)
    if first_weight == 0.0:
        assert [[entry["amount"] for entry in rows] for rows in transfers] == [
            [-1_500_000],
            [1_500_000],
        ]
        assert transfers[0][0]["timestamp"] == transfers[1][0]["timestamp"]
        assert transfers[1][0]["timestamp"] <= fill["timestamp"]
        assert fill["fill_quantity"] == 2.0
    else:
        assert transfers == [[], []]
        exit_fill = left["fills"].to_pylist()[-1]
        assert exit_fill["offset"] == "CLOSE"
        assert datetime.fromisoformat(exit_fill["timestamp"]).strftime("%H:%M") == "09:40"
        assert fill["fill_quantity"] == pytest.approx(1.6665, abs=0.001)


def test_weight_account_rejects_mismatched_session_plans(tmp_path, monkeypatch):
    from weight_stub import WeightStub

    from joseph_mini.batch import BatchError

    build = env_builder(tmp_path, monkeypatch)
    config_path = build(rows(), universe=None)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"].append(
        {
            "id": "strategy-2",
            "portfolio": "equal",
            "accounts": ["main"],
            "klass": "WeightStub",
            "params": {"weight": 0.5},
        }
    )
    config_path.write_text(yaml.safe_dump(config))
    original_plan = WeightStub.plan

    def plan(self, sessions, warmup_sessions):
        original_plan(self, sessions[:1] if self.weight == 0.5 else sessions, warmup_sessions)

    monkeypatch.setattr(WeightStub, "plan", plan)
    with pytest.raises(BatchError, match="require the same trading sessions"):
        run(tmp_path, config_path)
    assert not (tmp_path / "out" / "run.json").exists()


def test_filled_flat_reopens_at_current_session_share(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for capability in ("example-bars", "future-bar-minute"):
        for row in list(data[capability]):
            if row["day"] == "2025-01-03" and "01:35:00" in row["timestamp"]:
                data[capability].append(
                    dict(row, timestamp=row["timestamp"].replace("01:35:00", "01:40:00"))
                )
    for capability in (
        "example-bars",
        "future-bar",
        "future-bar-minute",
        "future-contract-catalog",
        "contract-observation",
        "execution-costs",
    ):
        for row in list(data[capability]):
            if "IF" not in row["symbol"]:
                continue
            clone = dict(row)
            if capability == "future-contract-catalog" and row["day"] == "2025-01-02":
                # Not yet listed on Jan 2, but still before the February maturity.
                clone["listing_date"] = "2025-01-06"
            for key in ("subject", "symbol", "product"):
                if clone.get(key) is not None:
                    clone[key] = clone[key].replace("IF", "IM")
            data[capability].append(clone)
    for row in data["future-bar"]:
        row["margin_rate"] = 1.0
        row["margin_rate_long"] = row["margin_rate"]
        row["margin_rate_short"] = row["margin_rate"]
        row["hedge_margin_rate_long"] = row["margin_rate"]
        row["hedge_margin_rate_short"] = row["margin_rate"]
    config_path = _selector_config(build, data)
    config = yaml.safe_load(config_path.read_text())
    config["strategies"].append(
        {
            "id": "strategy-2",
            "portfolio": "equal",
            "accounts": ["main"],
            "klass": "WeightStub",
            "params": {"products": ["IM"], "primary_instrument": "CFFEX.IM%1"},
        }
    )
    config_path.write_text(yaml.safe_dump(config))

    from weight_stub import WeightStub

    decide = WeightStub.decide

    def exit_then_reopen(self, as_of, view):
        result = decide(self, as_of, view)
        if result and as_of.day == 3 and as_of.minute == 35:
            self.decisions[-1]["weight"] = 0.0
            return [(result[0][0], 0.0)]
        return result

    monkeypatch.setattr(WeightStub, "decide", exit_then_reopen)
    result = run(tmp_path, config_path)
    allocations = result.instances["strategy-1"].tables["allocations"].to_pylist()
    reopened = next(row for row in allocations if row["decision_id"] == "2025-01-03#1")
    assert reopened["share"] == 3_000_000
    assert reopened["requested_quantity"] == pytest.approx(2.0)
    assert reopened["admitted_quantity"] < reopened["requested_quantity"]
    assert reopened["reason"] == "capital, fee or margin allocation"


def _shfe_selector_data():
    data = rows()
    for row in data["future-bar"]:
        row.update(subject="SHFE.rb", product="SHFE.rb")
        row["symbol"] = row["symbol"].replace("CFFEX.IF", "SHFE.rb")
        row["maturity_date"] = "2025-02-21" if row["symbol"].endswith("2502") else "2025-03-21"
    for row in data["future-bar-minute"]:
        row.update(subject="SHFE.rb")
        row["symbol"] = row["symbol"].replace("CFFEX.IF", "SHFE.rb")
    for row in data["example-bars"]:
        row.update(subject="SHFE.rb", symbol="SHFE.rb")
    data["execution-costs"] = [
        row for row in data["execution-costs"] if row["symbol"] != "CFFEX.IH2502"
    ]
    for row in data["execution-costs"]:
        row["symbol"] = row["symbol"].replace("CFFEX.IF", "SHFE.rb")
    data["future-contract-catalog"] = []
    data["contract-observation"] = []
    for day in ("2024-12-31", "2025-01-02", "2025-01-03"):
        known = f"{day}T07:00:00+00:00"
        for symbol, oi, volume, close, maturity in (
            ("SHFE.rb2502", 1000, 10, 3000, "2025-02-21"),
            ("SHFE.rb2503", 3000, 100, 4000, "2025-03-21"),
        ):
            data["future-contract-catalog"].append(
                {
                    "day": day,
                    "subject": "SHFE.rb",
                    "timestamp": known,
                    "symbol": symbol,
                    "product": "SHFE.rb",
                    "listing_date": "2024-06-01",
                    "maturity_date": maturity,
                    "known_at": known,
                    "field_known_at": {
                        key: known for key in ("symbol", "product", "listing_date", "maturity_date")
                    },
                }
            )
            data["contract-observation"].append(
                {
                    "day": day,
                    "subject": symbol,
                    "timestamp": known,
                    "symbol": symbol,
                    "trading_date": day,
                    "open_interest": {"value": oi, "known_at": known},
                    "volume": {"value": volume, "known_at": known},
                    "close": {"value": close, "known_at": known},
                }
            )
    return data


@pytest.mark.parametrize(
    ("selector", "winner"),
    [("SHFE.rb@1", "SHFE.rb2502"), ("SHFE.rb*1", "SHFE.rb2503")],
)
def test_universe_symbols_selector_uses_existing_dal_filter(
    tmp_path, monkeypatch, selector, winner
):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _shfe_selector_data()
    config_path = build(data, universe=None)
    config = yaml.safe_load(config_path.read_text())
    config["universe"] = {
        "symbols": [{"symbol": selector, "name": "螺纹钢"}],
        "filters": {"futures": {"min_volume": 0}},
    }
    config["dal"]["sources"].update(
        {"future-contract-catalog": ["fixture"], "contract-observation": ["fixture"]}
    )
    config["accounts"][0]["fractional_diagnostic"] = False
    config["strategies"][0]["params"] = {"weight": 0.6}
    config_path.write_text(yaml.safe_dump(config))

    result = run(tmp_path, config_path)
    entries = [
        entry for entry in result.run["strategies"][0]["universe"] if entry["day"] == "2025-01-03"
    ]
    assert entries and all(entry["contract"] == winner for entry in entries)
    receipt = entries[0]["receipt"]
    assert receipt["plugin"] == "futures"
    assert receipt["selector"] == selector
    assert str(receipt["filters"]["min_volume"]) == "0"
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0


def test_universe_symbols_futures_filter_applies_before_ranking(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _shfe_selector_data()
    config_path = build(data, universe=None)
    config = yaml.safe_load(config_path.read_text())
    config["universe"] = {
        "symbols": [{"symbol": "SHFE.rb@1"}],
        "filters": {"futures": {"min_volume": 50}},
    }
    config["dal"]["sources"].update(
        {"future-contract-catalog": ["fixture"], "contract-observation": ["fixture"]}
    )
    config["accounts"][0]["fractional_diagnostic"] = False
    config["strategies"][0]["params"] = {"weight": 0.6}
    config_path.write_text(yaml.safe_dump(config))

    result = run(tmp_path, config_path)
    entries = [
        entry for entry in result.run["strategies"][0]["universe"] if entry["day"] == "2025-01-03"
    ]
    assert entries and all(entry["contract"] == "SHFE.rb2503" for entry in entries)


@pytest.mark.parametrize(
    ("first", "second"),
    [("SHFE.ag%1", "SHFE.ag*1"), ("SHFE.ag@1", "SHFE.ag2505"), ("SHFE.ag2505", "SHFE.ag2506")],
)
def test_duplicate_universe_product_stops_batch_before_replay(tmp_path, monkeypatch, first, second):
    from joseph_mini.batch_config import ConfigError

    path = env_builder(tmp_path, monkeypatch)(rows(), universe=None)
    config = yaml.safe_load(path.read_text())
    config["strategies"][0]["params"] = {}
    config["universe"] = {"symbols": [{"symbol": first}, {"symbol": second}]}
    path.write_text(yaml.safe_dump(config))

    with pytest.raises(ConfigError, match=r"duplicate futures product SHFE\.ag") as error:
        run(tmp_path, path)
    assert first in str(error.value) and second in str(error.value)
    assert not (tmp_path / "out").exists()
