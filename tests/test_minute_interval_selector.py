"""Selector, window and pinned admission demand the clock's minute interval."""

from datetime import date, datetime
from pathlib import Path

import pytest
import test_window_pinned_multi as window_cases
import yaml
from joseph_dal.coverage import CoverageCell
from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, run
from weight_stub import ZONE, WeightStub


def patch_minute_clock(monkeypatch, interval):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples" / "batch-fixture")
    )
    import batch_fixture

    def cell(capability, row):
        minute = capability in {"spot-bar-minute", "future-bar-minute"}
        return CoverageCell(
            capability,
            date.fromisoformat(row["day"]),
            row["subject"],
            row.get("interval", 5) if minute else None,
        )

    def demands(self, start, end):
        return [
            CoverageCell("future-bar-minute", day, product, interval)
            for day in self.sessions
            for product in self.products
        ]

    def decide(self, as_of, view):
        rows = [
            row
            for row in view.rows("future-bar-minute")
            if row["symbol"] == "CFFEX.IF2502" and datetime.fromisoformat(row["timestamp"]) == as_of
        ]
        calls = self._clock_calls.get(as_of, 0)
        self._clock_calls[as_of] = calls + 1
        if calls >= len(rows):
            return []
        day = date.fromisoformat(rows[calls]["day"])
        index = sum(record["trading_date"] == day for record in self.decisions)
        self.decisions.append(
            {
                "decision_id": f"{day.isoformat()}#{index}",
                "trading_date": day,
                "timestamp": as_of.astimezone(ZONE).replace(tzinfo=None),
                "symbol": rows[calls]["subject"],
                "weight": self.weight,
                "inputs": {},
            }
        )
        return [(rows[calls]["subject"], self.weight)]

    monkeypatch.setattr(batch_fixture.FixtureProvider, "supported_intervals", (1, 5))
    monkeypatch.setattr(batch_fixture, "_cell", cell)
    monkeypatch.setattr(WeightStub, "clock", "future-bar-minute")
    monkeypatch.setattr(WeightStub, "demands", demands)
    monkeypatch.setattr(WeightStub, "decide", decide)

    def data(second_day):
        rows = _selector_data_with_null_on(second_day)
        for row in rows["future-bar-minute"]:
            row["interval"] = interval
        return rows

    return data


def demanded_intervals(result):
    return {
        cell["interval"]
        for entry in result.manifest["instances"][0]["provenance"]
        if entry["capability"] == "future-bar-minute"
        for revision in entry["revisions"]
        for cell in revision["scope"]
    }


@pytest.mark.parametrize("interval", [1, 5])
@pytest.mark.parametrize("mode", ["selector", "window", "pinned"])
def test_selector_paths_admit_and_replay_the_clock_interval(tmp_path, monkeypatch, mode, interval):
    data = patch_minute_clock(monkeypatch, interval)
    if mode == "selector":
        _activate_selector_fixture(monkeypatch)
        path = _selector_config(env_builder(tmp_path, monkeypatch), data(None))
        result = run(tmp_path, path, "target")
    else:
        monkeypatch.setattr(window_cases, "_selector_data_with_null_on", data)
        path, _calls, _entered = window_cases.build_case(tmp_path, monkeypatch, mode, False)
        config = yaml.safe_load(path.read_text())
        config["dal"]["sources"].pop("example-bars", None)
        path.write_text(yaml.safe_dump(config))
        result = run(tmp_path, path, "target")
    assert demanded_intervals(result) == {interval}
    assert result.instances["strategy-1"].tables["fills"].num_rows > 0
