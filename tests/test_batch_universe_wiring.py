import json
from datetime import date, datetime

import pytest
import yaml
from joseph_dal import CapabilityDeclaration
from joseph_dal.coverage import CatalogCompleteness, Coverage, CoverageCell
from test_batch_weights import env_builder, rows, run


def test_fixed_primary_runs_without_universe_plugin(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    config_path = build(rows(), universe=None)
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
    additions = ("contract-catalog", "contract-observation")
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
        if revision.record.capability_id != "contract-catalog":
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
        requested = CoverageCell("contract-catalog", revision.record.window.start, "CFFEX.IF")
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
            if capability == "contract-catalog":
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
    data["contract-catalog"] = []
    data["contract-observation"] = []
    for day in ("2024-12-31", "2025-01-02"):
        known = f"{day}T07:00:00+00:00"
        for symbol, oi in (("CFFEX.IF2502", 2000), ("CFFEX.IF2503", 1000)):
            data["contract-catalog"].append(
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
    assert all(entry["rule"] == {"name": "%1", "version": "0.1.0"} for entry in entries)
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
    for row in data["contract-catalog"]:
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


def _selector_data_with_null_on(second_day):
    data = rows()
    data["contract-catalog"] = []
    data["contract-observation"] = []
    for day in ("2024-12-31", "2025-01-02"):
        known = f"{day}T07:00:00+00:00"
        if day == second_day:
            continue
        for symbol, oi in (("CFFEX.IF2502", 2000), ("CFFEX.IF2503", 1000)):
            data["contract-catalog"].append(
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
    additions = ("contract-catalog", "contract-observation")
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
        if revision.record.capability_id != "contract-catalog":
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
        requested = CoverageCell("contract-catalog", revision.record.window.start, "CFFEX.IF")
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
            if capability == "contract-catalog":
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
        if roots:
            return roots
        from joseph_dal import Window

        days = [cell.day for cell in cells]
        destination = target_dir / "contract-catalog-empty"
        batch_fixture.publish_revision(
            batch_fixture._Rows([]),
            "contract-catalog",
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
    additions = ("contract-catalog", "contract-observation")
    config["dal"]["sources"].update({name: ["fixture"] for name in additions})
    config["strategies"][0]["params"]["primary_instrument"] = "CFFEX.IF%1"
    config_path.write_text(yaml.safe_dump(config))
    return config_path


def test_null_universe_exits_existing_position(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on("2025-01-02")
    config_path = _selector_config(build, data)

    from weight_stub import WeightStub

    original = WeightStub.__init__

    def init(self, primary_instrument, **kwargs):
        original(self, **kwargs)
        self.primary_instrument = primary_instrument

    monkeypatch.setattr(WeightStub, "__init__", init)
    result = run(tmp_path, config_path)
    fills = result.instances["strategy-1"].tables["fills"]
    positions = result.instances["strategy-1"].tables["positions"]
    assert fills.num_rows > 0
    assert fills["offset"].to_pylist()[-1] == "CLOSE"
    assert positions["trading_date"].to_pylist() == [date(2025, 1, 2)]
    null_entries = [
        entry for entry in result.run["strategies"][0]["universe"] if entry["status"] == "null"
    ]
    assert len(null_entries) == 1
    assert null_entries[0]["receipt"]["day"] == "2025-01-03"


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


def test_null_instance_does_not_consume_opening_share(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for day in ("2024-12-31", "2025-01-02"):
        known = f"{day}T07:00:00+00:00"
        data["contract-catalog"].append(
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
    for capability in ("example-bars", "contract-day", "contract-bars-5m"):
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
    config["strategies"].append(
        {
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
    assert [row["share"] for row in allocations] == [3_000_000] * 4
    assert [row["requested_quantity"] for row in allocations] == [2.0] * 4
    assert result.instances["strategy-2"].tables["fills"].num_rows == 0
