import json
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, time
from pathlib import Path

import pytest
import yaml

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results


@pytest.fixture
def fixture_config(tmp_path, monkeypatch):
    fixture = Path(__file__).resolve().parents[1] / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(fixture))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(fixture / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    credentials = tmp_path / "xdg" / "joseph" / ".env"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    config = yaml.safe_load((fixture / "config.yaml").read_text())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return load_config(path, start="2025-01-02", end="2025-01-03")


def test_calendar_planning_and_run_metadata(tmp_path, fixture_config):
    output = tmp_path / "out"
    run_batch(fixture_config, base_dir=tmp_path, output=output, date_source="cli")
    manifest = json.loads((output / "manifest.json").read_text())
    run = json.loads((output / "run.json").read_text())
    assert manifest["run"] == "run.json"
    assert run["date_source"] == "cli"
    assert run["configuration"]["trading_gateway"]["klass"] == "NaiveBarGateway"
    assert run["strategies"][0]["sessions"] == ["2025-01-02", "2025-01-03"]
    assert len(run["strategies"][0]["warmup_dates"]) == 2
    assert manifest["instances"][0]["provenance"][0]["capability"] == "trading-calendar"
    results = read_results(output)
    for instance in results.instances.values():
        ledger = instance.tables["ledger"].to_pylist()
        assert ledger[0]["entry_type"] == "INIT"
        assert ledger[0]["amount"] == 100_000
        assert any(row["entry_type"] == "COMMISSION" and row["amount"] < 0 for row in ledger)


def test_calendar_failures_name_the_gap_and_publish_nothing(tmp_path, fixture_config, monkeypatch):
    import batch_fixture

    output = tmp_path / "missing-source"
    fixture_config.dal.sources.pop("trading-calendar")
    with pytest.raises(Exception, match="configure a source for trading-calendar"):
        run_batch(fixture_config, base_dir=tmp_path, output=output)
    assert not output.exists()

    output = tmp_path / "short-warmup"
    fixture_config.dal.sources["trading-calendar"] = ["fixture"]
    monkeypatch.setattr(batch_fixture.FixtureStrategy, "warmup_sessions", 30)
    with pytest.raises(
        Exception, match=r"insufficient coverage for trading-calendar: \d+ missing cells on 2024-"
    ):
        run_batch(fixture_config, base_dir=tmp_path, output=output)
    assert not output.exists()


def test_calendar_accepts_shorter_complete_prefix_with_enough_sessions(
    tmp_path, fixture_config, monkeypatch
):
    from batch_fixture import FixtureStrategy

    monkeypatch.setattr(FixtureStrategy, "warmup_sessions", 10)
    output = tmp_path / "out"
    run_batch(fixture_config, base_dir=tmp_path, output=output)
    run = json.loads((output / "run.json").read_text())
    assert len(run["strategies"][0]["warmup_dates"]) == 10
    assert run["strategies"][0]["sessions"] == ["2025-01-02", "2025-01-03"]


def test_batch_closes_calendar_decoder_when_planning_rejects_row(
    tmp_path, fixture_config, monkeypatch
):
    from batch_fixture import FixtureProvider

    original_iter_events = FixtureProvider.iter_events
    opened = []
    closed = []

    def iter_events(revision, capability):
        with closing(original_iter_events(revision, capability)) as events:
            cell, stamp, row = next(events)
            revision_id = revision.record.revision_id
            opened.append(revision_id)
            try:
                yield cell, stamp, {**row, "trade_date": "invalid", "is_trading": True}
                pytest.fail("planning should reject the invalid row before reading another")
            finally:
                closed.append(revision_id)

    monkeypatch.setattr(FixtureProvider, "iter_events", staticmethod(iter_events))
    output = tmp_path / "out"
    with pytest.raises(BatchError, match="calendar planning failed for FixtureStrategy") as error:
        run_batch(fixture_config, base_dir=tmp_path, output=output)

    assert isinstance(error.value.__cause__, ValueError)
    assert len(opened) == 1
    assert closed == opened
    assert not output.exists()


def test_strategy_without_opt_in_makes_no_calendar_demand(tmp_path, fixture_config, monkeypatch):
    import batch_fixture

    monkeypatch.setattr(batch_fixture.FixtureStrategy, "planning", "none")
    output = tmp_path / "out"
    run_batch(fixture_config, base_dir=tmp_path, output=output, date_source="config")
    result = read_results(output)
    for instance in result.manifest["instances"]:
        assert "trading-calendar" not in [entry["capability"] for entry in instance["provenance"]]
        assert instance["decisions_recorded"] is False
    assert result.run["date_source"] == "config"
    assert set(result.instances["strategy-1"].tables) == {
        "daily",
        "fills",
        "positions",
        "ledger",
        "orders",
        "decisions",
        "allocations",
        "actions",
    }
    assert result.instances["strategy-1"].tables["decisions"].num_rows == 0


def test_recorded_decisions_must_match_opportunities(tmp_path, fixture_config, monkeypatch):
    import batch_fixture

    class Recording(batch_fixture.FixtureStrategy):
        short = False

        def __init__(self, **params):
            super().__init__(**params)
            self.decisions = []

        def prepare(self, start, end, events):
            plans = super().prepare(start, end, events)
            for day in plans:
                count = sum(
                    1 for row in events["example-bars"] if date.fromisoformat(row["day"]) == day
                ) - int(self.short)
                for index in range(count):
                    self.decisions.append(
                        {
                            "decision_id": f"{day}#{index}",
                            "trading_date": day,
                            "timestamp": datetime.combine(day, time(10)),
                            "symbol": "CFFEX.IF2401",
                            "target_quantity": self.quantity,
                            "weight": 1.0,
                            "inputs": {},
                        }
                    )
            return plans

    monkeypatch.setattr(batch_fixture, "STRATEGIES", {"FixtureStrategy": Recording})
    output = tmp_path / "out"
    run_batch(fixture_config, base_dir=tmp_path, output=output, date_source="cli")
    result = read_results(output)
    tables = result.instances["strategy-1"].tables
    decisions = {row["decision_id"] for row in tables["decisions"].to_pylist()}
    order_links = {row["decision_id"] for row in tables["orders"].to_pylist() if row["decision_id"]}
    assert decisions and order_links <= decisions
    assert {row["kind"] for row in tables["orders"].to_pylist()} == {"decision"}
    allocations = tables["allocations"].to_pylist()
    assert {row["decision_id"] for row in allocations} >= decisions
    assert result.manifest["instances"][0]["decisions_recorded"] is True

    monkeypatch.setattr(Recording, "short", True)
    with pytest.raises(Exception, match="recorded decisions do not match opportunities"):
        run_batch(fixture_config, base_dir=tmp_path, output=tmp_path / "short")


@pytest.mark.parametrize(
    ("missing_final_bar", "expected_diagnostic"),
    [(True, "missing final bar"), (False, None)],
    ids=["missing-final-bar", "no-fill"],
)
def test_batch_window_end_validates_or_retains_second_strategy(
    tmp_path, fixture_config, monkeypatch, missing_final_bar, expected_diagnostic
):
    import batch_fixture

    class TerminalFailure(batch_fixture.FixtureStrategy):
        def prepare(self, start, end, events):
            plans = super().prepare(start, end, events)
            if self.quantity == 2:
                last_day = max(plans)
                final_plan = plans[last_day]

                def cannot_finalize(positions):
                    plan = final_plan(positions)
                    *earlier, (symbol, quantity, universe, bars) = plan.opportunities
                    assert any(p.symbol == symbol and p.direction == "LONG" for p in positions)
                    if missing_final_bar:
                        return replace(plan, opportunities=earlier)
                    final_bar = bars[symbol]
                    locked = final_bar.model_copy(update={"limit_down": final_bar.close})
                    return replace(
                        plan,
                        opportunities=[*earlier, (symbol, quantity, universe, {symbol: locked})],
                    )

                plans[last_day] = cannot_finalize
            return plans

    monkeypatch.setattr(batch_fixture, "STRATEGIES", {"FixtureStrategy": TerminalFailure})
    output = tmp_path / "out"
    if expected_diagnostic is None:
        run_batch(fixture_config, base_dir=tmp_path, output=output, date_source="cli")
        from joseph_mini.batch_results import read_results

        retained = read_results(output).instances["strategy-2"]
        assert retained.summary["warnings"][0]["code"] == "window_end_open_positions"
        assert {row["kind"] for row in retained.tables["orders"].to_pylist()} == {"decision"}
        return
    with pytest.raises(BatchError, match=r"replay failed for strategy-2$") as error:
        run_batch(fixture_config, base_dir=tmp_path, output=output, date_source="cli")

    cause = error.value.__cause__
    assert isinstance(cause, ValueError)
    assert expected_diagnostic in str(cause)
    assert {path.name for path in output.glob("*")} <= {".batch-incomplete"}


def test_a_batch_run_names_the_gateway_it_was_given(tmp_path, fixture_config):
    explicit = type(fixture_config).model_validate(
        {
            **fixture_config.model_dump(),
            "trading_gateway": {
                "klass": "NaiveBarGateway",
                "params": fixture_config.trading_gateway.params,
            },
        }
    )
    output = tmp_path / "out"
    run_batch(explicit, base_dir=tmp_path, output=output, date_source="cli")
    run = json.loads((output / "run.json").read_text())
    assert run["configuration"]["trading_gateway"]["klass"] == "NaiveBarGateway"


def test_a_strategy_can_be_bound_to_its_account_before_it_prepares(tmp_path, monkeypatch):
    import importlib
    from uuid import uuid4

    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config

    fixture = Path(__file__).resolve().parents[1] / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(fixture))
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    stub_name = f"bind_stub_{uuid4().hex}"
    (stub_dir / f"{stub_name}.py").write_text(
        "import batch_fixture\n\n"
        "BOUND = []\n\n"
        "class BoundStrategy(batch_fixture.FixtureStrategy):\n"
        "    def bind_account(self, share):\n"
        "        BOUND.append(share)\n\n"
        "    def prepare(self, start, end, events):\n"
        "        assert BOUND, 'the batch binds the account before the strategy prepares'\n"
        "        return super().prepare(start, end, events)\n\n"
        "STRATEGIES = {'Bound': BoundStrategy}\n"
    )
    monkeypatch.syspath_prepend(str(stub_dir))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(fixture / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    credentials = tmp_path / "xdg" / "joseph" / ".env"
    credentials.parent.mkdir(parents=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    config = yaml.safe_load((fixture / "config.yaml").read_text())
    config["plugins"] = [stub_name, "batch_fixture"]
    config["strategies"][0]["klass"] = "Bound"
    account = config["accounts"][0]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    run_batch(
        load_config(path, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path,
        output=tmp_path / "out",
        date_source="cli",
    )
    bound = importlib.import_module(stub_name).BOUND
    assert bound == [account["initial_capital"] / len(config["strategies"])]


def _bound_batch(tmp_path, monkeypatch, strategies, stub_body=""):
    """Run the example batch with stub strategies that record the share they are bound to."""
    import importlib
    from uuid import uuid4

    from joseph_mini.batch import run_batch
    from joseph_mini.batch_config import load_config

    fixture = Path(__file__).resolve().parents[1] / "examples" / "batch-fixture"
    monkeypatch.syspath_prepend(str(fixture))
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir(exist_ok=True)
    name = f"bind_stub_{uuid4().hex}"
    (stub_dir / f"{name}.py").write_text(
        "import batch_fixture\n\n"
        "BOUND = []\n\n"
        "class BoundStrategy(batch_fixture.FixtureStrategy):\n"
        "    def bind_account(self, share):\n"
        "        BOUND.append(share)\n\n"
        "    def prepare(self, start, end, events):\n"
        "        assert BOUND, 'the batch binds the account before the strategy prepares'\n"
        "        return super().prepare(start, end, events)\n"
        + stub_body
        + "STRATEGIES = {'Bound': BoundStrategy}\n"
    )
    monkeypatch.syspath_prepend(str(stub_dir))
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(fixture / "rows.json"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    credentials = tmp_path / "xdg" / "joseph" / ".env"
    credentials.parent.mkdir(parents=True, exist_ok=True)
    credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
    credentials.chmod(0o600)
    config = yaml.safe_load((fixture / "config.yaml").read_text())
    config["plugins"] = [name, "batch_fixture"]
    first = config["strategies"][0]
    first["klass"] = "Bound"
    config["strategies"] = [first, *strategies]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    run_batch(
        load_config(path, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path,
        output=tmp_path / "out",
        date_source="cli",
    )
    return importlib.import_module(name).BOUND, config["accounts"][0]["initial_capital"]


def test_each_instance_is_bound_to_its_own_share(tmp_path, monkeypatch):
    bound, capital = _bound_batch(tmp_path, monkeypatch, strategies=[])
    assert bound == [capital]


def test_two_instances_are_bound_to_half_the_account_each(tmp_path, monkeypatch):
    bound, capital = _bound_batch(
        tmp_path,
        monkeypatch,
        strategies=[
            {
                "id": "strategy-2",
                "portfolio": "equal",
                "accounts": ["main"],
                "klass": "Bound",
                "params": yaml.safe_load(
                    (
                        Path(__file__).resolve().parents[1]
                        / "examples"
                        / "batch-fixture"
                        / "config.yaml"
                    ).read_text()
                )["strategies"][0]["params"],
            }
        ],
    )
    assert bound == [capital / 2, capital / 2]


@pytest.mark.parametrize("entry_point", ["library", "cli"])
def test_binding_failure_stops_the_batch_before_planning(
    entry_point, tmp_path, fixture_config, monkeypatch, capsys
):
    import batch_fixture

    from joseph_mini.batch_cli import main

    bound = []
    failure = RuntimeError("private binding detail")

    class FailingBind(batch_fixture.FixtureStrategy):
        def bind_account(self, share):
            bound.append((self.quantity, share))
            if self.quantity == 2:
                raise failure

        def demands(self, start, end):
            pytest.fail("strategy demands must not run after a binding failure")

        def prepare(self, start, end, events):
            pytest.fail("strategy preparation must not run after a binding failure")

    monkeypatch.setattr(batch_fixture, "STRATEGIES", {"FixtureStrategy": FailingBind})
    provider_calls = tmp_path / "provider-calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(provider_calls))
    output = tmp_path / "out"

    if entry_point == "library":
        with pytest.raises(RuntimeError) as exc:
            run_batch(fixture_config, base_dir=tmp_path, output=output)
        assert exc.value is failure
    else:
        argv = [
            "batch",
            "--path-config",
            str(tmp_path / "config.yaml"),
            "--dir-output",
            str(output),
            "--start",
            "2025-01-02",
            "--end",
            "2025-01-03",
        ]
        assert main(argv) == 1
        captured = capsys.readouterr()
        assert captured.err == "joseph batch: execution or output publication failed\n"
        assert captured.out == ""

    share = fixture_config.accounts[0].initial_capital / 2
    assert bound == [(1, share), (2, share)]
    assert not provider_calls.exists()
    assert not output.exists()


def test_a_strategy_that_declares_capital_is_still_rejected(tmp_path, monkeypatch):
    import pytest

    from joseph_mini.batch import BatchError

    with pytest.raises(BatchError, match="invalid strategy or parameters"):
        _bound_batch(
            tmp_path,
            monkeypatch,
            strategies=[],
            stub_body="    def __init__(self, **params):\n"
            "        super().__init__(**params)\n"
            "        self.initial_capital = 1.0\n\n",
        )
