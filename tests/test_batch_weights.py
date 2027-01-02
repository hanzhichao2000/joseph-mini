import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest
import weight_stub
import yaml

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config
from joseph_mini.batch_results import read_results

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples" / "batch-fixture"
CAPABILITIES = (
    "trading-calendar",
    "example-bars",
    "future-bar-minute",
    "future-bar",
    "future-contract-catalog",
    "execution-terms",
)
FIXTURE_PROVIDER_FOR = {
    "future-bar": "fixture-future-bar",
    "future-contract-catalog": "fixture-catalog",
    "execution-terms": "fixture-terms",
}


def default_sources(capabilities=None):
    return {
        capability: [FIXTURE_PROVIDER_FOR.get(capability, "fixture")]
        for capability in (CAPABILITIES if capabilities is None else capabilities)
    }


MARGIN_FIELDS = (
    "margin_rate_long",
    "margin_rate_short",
    "hedge_margin_rate_long",
    "hedge_margin_rate_short",
)
RULE = {"name": "oi", "version": "1", "metric": "open_interest"}


def local(day, clock):
    return datetime.combine(
        date.fromisoformat(day), time.fromisoformat(clock), tzinfo=UTC
    ).isoformat()


def shanghai(day, clock):
    from zoneinfo import ZoneInfo

    return (
        datetime.combine(
            date.fromisoformat(day), time.fromisoformat(clock), tzinfo=ZoneInfo("Asia/Shanghai")
        )
        .astimezone(UTC)
        .isoformat()
    )


def trading_days(first="2024-12-10", last="2025-01-03"):
    day = date.fromisoformat(first)
    while day <= date.fromisoformat(last):
        if day.weekday() < 5 and day != date(2025, 1, 1):
            yield day.isoformat()
        day = date.fromisoformat(day.isoformat()) + timedelta(days=1)


def rows(prior=True):
    trading = set(trading_days())
    calendar = [
        {
            "day": (date(2024, 12, 10) + timedelta(days=n)).isoformat(),
            "subject": None,
            "timestamp": local((date(2024, 12, 10) + timedelta(days=n)).isoformat(), "00:00"),
            "is_trading": (date(2024, 12, 10) + timedelta(days=n)).isoformat() in trading,
        }
        for n in range(25)
    ]
    bars = [
        {
            "day": day,
            "subject": "IF",
            "symbol": symbol,
            "timestamp": shanghai(day, clock),
            "open": 3000.0,
            "high": 3000.0,
            "low": 3000.0,
            "close": 3000.0,
            "volume": 100.0,
        }
        for day in ("2025-01-02", "2025-01-03")
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503")
        for clock in ("09:35", "15:00")
    ]
    contract_day = []
    catalog = []
    terms = []
    cat_fields = ("product", "listing_date", "maturity_date", "multiplier", "tick_size")
    terms_fields = (
        "effective_from",
        "effective_to",
        "rate",
        "fixed_per_lot",
        "close_rate",
        "close_today_rate",
        "close_fixed_per_lot",
        "close_today_fixed_per_lot",
        *MARGIN_FIELDS,
    )
    for day in trading_days():
        if not prior and day < "2025-01-02":
            continue
        second = 3000 if day == "2025-01-03" else 1000
        clock = shanghai(day, "09:00" if day >= "2025-01-02" else "15:00")
        for symbol, interest in (("CFFEX.IF2502", 2000), ("CFFEX.IF2503", second)):
            contract_day.append(
                {
                    "day": day,
                    "availability": {
                        "settle": clock,
                        "margin_rate": clock,
                        **dict.fromkeys(MARGIN_FIELDS, clock),
                        "multiplier": clock,
                        "open_interest": clock,
                    },
                    "subject": "IF",
                    "product": "IF",
                    "symbol": symbol,
                    "listing_date": "2024-06-01",
                    "timestamp": shanghai(day, "15:00"),
                    "known_at": clock,
                    "open_interest": float(interest),
                    "volume": 10.0,
                    "open": 3000.0,
                    "high": 3000.0,
                    "low": 3000.0,
                    "close": 3000.0,
                    "multiplier": 300.0,
                    "margin_rate": 0.1,
                    "margin_rate_long": 0.1,
                    "margin_rate_short": 0.1,
                    "hedge_margin_rate_long": 0.1,
                    "hedge_margin_rate_short": 0.1,
                    "settle": 3000.0,
                    "maturity_date": "2025-02-21",
                }
            )
    for day in trading_days(last="2025-01-06"):
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503", "CFFEX.IH2502"):
            product = "CFFEX.IH" if "IH" in symbol else "CFFEX.IF"
            prev_day = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
            cat_clock = shanghai(prev_day, "09:00")
            catalog.append(
                {
                    "day": day,
                    "subject": product,
                    "product": product,
                    "symbol": symbol,
                    "listing_date": "2024-06-01",
                    "maturity_date": "2025-02-21",
                    "multiplier": 300.0,
                    "tick_size": 0.2,
                    "timestamp": cat_clock,
                    "known_at": cat_clock,
                    "field_known_at": dict.fromkeys(cat_fields, cat_clock),
                }
            )
    for day in trading_days(last="2025-01-06"):
        prev_day = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        term_clock = shanghai(prev_day, "09:00")
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503", "CFFEX.IH2502"):
            terms.append(
                {
                    "day": day,
                    "subject": None,
                    "symbol": symbol,
                    "effective_from": day,
                    "effective_to": day,
                    "timestamp": term_clock,
                    "known_at": term_clock,
                    "field_known_at": dict.fromkeys(terms_fields, term_clock),
                    "rate": 0.0001,
                    "fixed_per_lot": 0.0,
                    "close_rate": 0.0001,
                    "close_today_rate": 0.0001,
                    "close_fixed_per_lot": 0.0,
                    "close_today_fixed_per_lot": 0.0,
                    "margin_rate_long": 0.1,
                    "margin_rate_short": 0.1,
                    "hedge_margin_rate_long": 0.1,
                    "hedge_margin_rate_short": 0.1,
                }
            )
    execution_costs = [
        {
            "day": day,
            "subject": None,
            "timestamp": shanghai(
                (date.fromisoformat(day) - timedelta(days=1)).isoformat(), "15:00"
            ),
            "symbol": symbol,
            "trading_date": day,
            "known_at": shanghai(
                (date.fromisoformat(day) - timedelta(days=1)).isoformat(), "15:00"
            ),
            "rate": 0.0001,
            "fixed_per_lot": 0,
            "multiplier": 300.0,
        }
        for day in trading_days(last="2025-01-06")
        for symbol in ("CFFEX.IF2502", "CFFEX.IF2503", "CFFEX.IH2502")
    ]
    return {
        "trading-calendar": calendar,
        "example-bars": [
            {
                "day": day,
                "subject": "IF",
                "symbol": "IF",
                "timestamp": shanghai(day, clock),
                "close": 3000.0,
            }
            for day in ("2025-01-02", "2025-01-03")
            for clock in ("09:35", "15:00")
        ],
        "future-bar-minute": bars,
        "future-bar": contract_day,
        "future-contract-catalog": catalog,
        "execution-terms": terms,
        "execution-costs": execution_costs,
    }


def env_builder(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.syspath_prepend(str(ROOT / "tests"))

    def build(
        data,
        *,
        sources=None,
        universe=None,
        initial=None,
        weight=0.6,
        products=("IF",),
        weights_by_day=None,
    ):
        path = tmp_path / "rows.json"
        path.write_text(json.dumps(data))
        monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_DATA", str(path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        credentials = tmp_path / "xdg" / "joseph" / ".env"
        credentials.parent.mkdir(parents=True, exist_ok=True)
        credentials.write_text("JOSEPH_FIXTURE_MARKER=local-sample\n")
        credentials.chmod(0o600)
        config = {
            "plugins": ["weight_stub", "batch_fixture"],
            "portfolios": [{"id": "equal", "klass": "ActiveEqualNotional"}],
            "accounts": [
                {"id": "main", "initial_capital": 3_000_000, "fractional_diagnostic": True}
            ],
            "strategies": [
                {
                    "id": "strategy-1",
                    "portfolio": "equal",
                    "accounts": ["main"],
                    "klass": "WeightStub",
                    "params": {
                        "weight": weight,
                        "products": list(products),
                        "weights_by_day": weights_by_day,
                        "primary_instrument": "CFFEX.IF2502",
                    },
                }
            ],
            "dal": {
                "cache_dir": "cache",
                "sources": sources if sources is not None else default_sources(),
            },
            "trading_gateway": {
                "params": {"fill_timing": weight_stub.STRATEGIES["WeightStub"].decision_timing}
            },
        }
        if universe is not None:
            config["universe"] = {
                "rule": universe,
                "initial": {"IF": "CFFEX.IF2502"} if initial is None else initial,
            }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    return build


@pytest.fixture
def env(tmp_path, monkeypatch):
    return env_builder(tmp_path, monkeypatch)


def run(tmp_path, config, output="out"):
    run_batch(
        load_config(config, start="2025-01-02", end="2025-01-03"),
        base_dir=tmp_path / f"{output}-work",  # each run keeps its own DAL cache
        output=tmp_path / output,
        date_source="cli",
    )
    return read_results(tmp_path / output)


def test_post_eod_requires_authoritative_session_close(tmp_path, env):
    data = rows()
    for row in data["future-bar"]:
        if row["day"] >= "2025-01-02":
            row["availability"]["settle"] = shanghai(row["day"], "16:00")
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        day: shanghai(day, "17:00") for day in ("2025-01-02", "2025-01-03")
    }
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="session close"):
        run(tmp_path, path)


def test_post_eod_settlement_uses_explicit_cutoffs_and_real_final_bar(tmp_path, env):
    data = rows()
    for row in data["future-bar"]:
        if row["day"] >= "2025-01-02":
            row["availability"]["settle"] = shanghai(row["day"], "16:00")
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        day: shanghai(day, "17:00") for day in ("2025-01-02", "2025-01-03")
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    loaded = load_config(path, start="2025-01-02", end="2025-01-03")
    assert loaded.model_dump()["settlement_cutoffs"] == loaded.settlement_cutoffs
    assert loaded.model_copy(deep=True).settlement_cutoffs == loaded.settlement_cutoffs
    assert (
        type(loaded).model_validate(loaded.model_dump()).settlement_cutoffs
        == loaded.settlement_cutoffs
    )
    assert (
        type(loaded).model_validate_json(loaded.model_dump_json()).settlement_cutoffs
        == loaded.settlement_cutoffs
    )
    result = run(tmp_path, path)
    instance = result.instances["strategy-1"]
    fills = instance.tables["fills"].to_pylist()
    assert len(fills) == 1
    assert all(fill["offset"] == "OPEN" for fill in fills)
    assert instance.summary["terminal_equity"] == 2_999_820.0
    assert instance.summary["total_fees"] == 180.0
    assert instance.summary["warnings"][0]["code"] == "window_end_open_positions"
    assert instance.tables["daily"].to_pylist()[-1]["account_margin"] == 180_000.0
    assert all(row["kind"] == "decision" for row in instance.tables["orders"].to_pylist())
    assert result.run["configuration"]["settlement_cutoffs"] == {
        day: shanghai(day, "17:00").replace("+00:00", "Z") for day in ("2025-01-02", "2025-01-03")
    }
    assert result.run["configuration"]["session_close"] == {
        day: shanghai(day, "15:00").replace("+00:00", "Z") for day in ("2025-01-02", "2025-01-03")
    }


def test_settlement_without_availability_is_rejected_only_in_post_eod_mode():
    from joseph_mini.futures_inputs import FuturesInputs
    from joseph_mini.futures_plan import FuturesDayPlanner
    from joseph_mini.portfolio import EpisodeSizing
    from joseph_mini.weight_types import WeightStrategyError

    day = date(2025, 1, 2)
    cutoff = datetime.fromisoformat(shanghai("2025-01-02", "17:00"))
    row = {
        "symbol": "CFFEX.IF2502",
        "timestamp": shanghai("2025-01-02", "15:00"),
        "known_at": shanghai("2025-01-02", "16:00"),
        "settle": 3000.0,
    }
    replay = FuturesDayPlanner(FuturesInputs(("IF",), "UTC", "test"), EpisodeSizing(1), None)
    assert replay.inputs._settlement_prices([row], {row["symbol"]}, day, cutoff) == {
        "CFFEX.IF2502": 3000.0
    }
    replay.inputs.settlement_cutoffs = {day: cutoff}
    with pytest.raises(WeightStrategyError, match="settlement gap"):
        replay.inputs._settlement_prices([row], {row["symbol"]}, day, cutoff)


@pytest.mark.parametrize("clock", [None, "17:01"])
def test_post_eod_rejects_missing_or_late_row_known_at(tmp_path, env, clock):
    data = rows()
    for row in data["future-bar"]:
        if row["day"] >= "2025-01-02":
            row["availability"]["settle"] = shanghai(row["day"], "16:00")
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2502":
            row["known_at"] = shanghai(row["day"], clock) if clock else None
            if clock is not None:
                row["availability"]["settle"] = row["known_at"]
                row["timestamp"] = row["known_at"]
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        day: shanghai(day, "17:00") for day in ("2025-01-02", "2025-01-03")
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="settlement gap"):
        run(tmp_path, path)


@pytest.mark.parametrize("clock", ["14:59", "15:00"])
def test_post_eod_cutoff_must_follow_all_bars(tmp_path, env, clock):
    path = env(rows())
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        "2025-01-02": shanghai("2025-01-02", clock),
        "2025-01-03": shanghai("2025-01-03", "17:00"),
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="invalid settlement cutoff"):
        run(tmp_path, path)


@pytest.mark.parametrize("clock", [None, "17:01"])
def test_post_eod_rejects_missing_or_late_settlement_clock(tmp_path, env, clock):
    data = rows()
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2502":
            row["availability"]["settle"] = shanghai(row["day"], clock) if clock else None
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        day: shanghai(day, "17:00") for day in ("2025-01-02", "2025-01-03")
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="settlement gap"):
        run(tmp_path, path)


def test_post_eod_rejects_settlement_clock_before_observation(tmp_path, env):
    data = rows()
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        day: shanghai(day, "17:00") for day in ("2025-01-02", "2025-01-03")
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="inconsistent settlement clock"):
        run(tmp_path, path)


@pytest.mark.parametrize("empty", [False, True])
def test_post_eod_rejects_incomplete_or_empty_session(tmp_path, env, empty):
    data = rows()
    data["future-bar-minute"] = [
        row
        for row in data["future-bar-minute"]
        if row["day"] != "2025-01-02"
        or (not empty and row["timestamp"] != shanghai("2025-01-02", "15:00"))
    ]
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        "2025-01-02": shanghai("2025-01-02", "17:00"),
        "2025-01-03": shanghai("2025-01-03", "17:00"),
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError) as error:
        run(tmp_path, path)
    if empty:
        assert "insufficient coverage" in str(error.value)
    else:
        assert "incomplete session close bars" in str(error.value.__cause__)


def test_post_eod_rejects_late_final_bar_arrival(tmp_path, env, monkeypatch):
    from joseph_mini.futures_inputs import FuturesInputs

    original = FuturesInputs.load_bars

    def late_final(self, bar_rows, arrivals=None):
        arrivals = dict(arrivals or {})
        for key in arrivals:
            if key[0] == date(2025, 1, 3) and key[2] == "CFFEX.IF2502" and key[1].hour == 7:
                arrivals[key] = datetime.fromisoformat(shanghai("2025-01-03", "15:01"))
        return original(self, bar_rows, arrivals)

    monkeypatch.setattr(FuturesInputs, "load_bars", late_final)
    data = rows()
    for row in data["future-bar"]:
        if row["day"] >= "2025-01-02":
            row["availability"]["settle"] = shanghai(row["day"], "16:00")
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        day: shanghai(day, "17:00") for day in ("2025-01-02", "2025-01-03")
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError) as error:
        run(tmp_path, path)
    assert "invisible final bar" in str(error.value.__cause__)


def test_post_eod_rejects_stale_bar_for_held_symbol(tmp_path, env):
    data = rows()
    for row in data["future-bar"]:
        if row["day"] >= "2025-01-02":
            row["availability"]["settle"] = shanghai(row["day"], "16:00")
    extra = next(
        row.copy()
        for row in data["future-bar-minute"]
        if row["day"] == "2025-01-03"
        and row["symbol"] == "CFFEX.IF2503"
        and row["timestamp"] == shanghai("2025-01-03", "15:00")
    )
    extra["timestamp"] = shanghai("2025-01-03", "15:05")
    data["future-bar-minute"].append(extra)
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        day: shanghai(day, "17:00") for day in ("2025-01-02", "2025-01-03")
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError) as error:
        run(tmp_path, path)
    assert "incomplete session close bars" in str(error.value.__cause__)


def test_post_eod_rejects_next_session_bar_before_prior_settlement(tmp_path, env):
    data = rows()
    for row in data["future-bar"]:
        if row["day"] >= "2025-01-02":
            row["availability"]["settle"] = shanghai(row["day"], "16:00")
    bar = next(row.copy() for row in data["future-bar-minute"] if row["day"] == "2025-01-03")
    bar["timestamp"] = shanghai("2025-01-02", "16:30")
    data["future-bar-minute"].append(bar)
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {
        day: shanghai(day, "17:00") for day in ("2025-01-02", "2025-01-03")
    }
    config["session_close"] = {day: shanghai(day, "15:00") for day in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError):
        run(tmp_path, path)


def test_batch_artifacts_use_frozen_redacted_runtime(tmp_path, env, monkeypatch, capsys):
    from joseph_api.env import Declaration

    from joseph_mini.runtime import bootstrap_context

    canary = "runtime-secret-canary-287"
    monkeypatch.setenv("JOSEPH_SAMPLE_SECRET", canary)
    monkeypatch.setenv("JOSEPH_PROGRESS", "off")
    context = bootstrap_context(
        declarations=[Declaration(owner="sample", name="JOSEPH_SAMPLE_SECRET", sensitive=True)],
        reservations=[("sample", "JOSEPH_SAMPLE_")],
    )
    monkeypatch.setenv("JOSEPH_SAMPLE_SECRET", "changed")
    config = load_config(env(rows()), start="2025-01-02", end="2025-01-03")
    output = tmp_path / "runtime-out"
    run_batch(
        config,
        base_dir=tmp_path / "runtime-work",
        output=output,
        date_source="cli",
        runtime=context,
    )
    result = read_results(output)
    assert context.values["JOSEPH_SAMPLE_SECRET"] == canary
    assert result.manifest["runtime"]["JOSEPH_SAMPLE_SECRET"] == "***"
    assert result.run["runtime"]["JOSEPH_SAMPLE_SECRET"] == "***"
    captured = capsys.readouterr()
    assert canary not in captured.out + captured.err
    assert canary not in (output / "run.json").read_text()
    assert canary not in (output / "manifest.json").read_text()


@pytest.mark.parametrize(
    ("declaration", "value"), [("clock", " "), ("lookback_sessions", True), ("decide", None)]
)
def test_invalid_weight_declaration_fails_before_provider_access(
    tmp_path, env, monkeypatch, declaration, value
):
    from weight_stub import WeightStub

    monkeypatch.setattr(WeightStub, "clock", "example-bars", raising=False)
    monkeypatch.setattr(WeightStub, "lookback_sessions", 0, raising=False)
    monkeypatch.setattr(WeightStub, "decide", lambda *_: (), raising=False)
    monkeypatch.setattr(WeightStub, declaration, value)
    calls = tmp_path / "provider-calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(calls))
    with pytest.raises(BatchError, match=declaration):
        run(tmp_path, env(rows()))
    assert not calls.exists()
    assert not (tmp_path / "out").exists()


def test_framework_demand_cannot_serve_as_the_strategy_clock(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    monkeypatch.setattr(WeightStub, "clock", "future-bar-minute", raising=False)
    monkeypatch.setattr(WeightStub, "lookback_sessions", 0, raising=False)
    monkeypatch.setattr(WeightStub, "decide", lambda *_: (), raising=False)
    calls = tmp_path / "provider-calls"
    monkeypatch.setenv("JOSEPH_BATCH_FIXTURE_CALLS", str(calls))
    with pytest.raises(BatchError, match=r"clock 'future-bar-minute'.*strategy demand"):
        run(tmp_path, env(rows()))
    assert calls.read_text().splitlines() == ["construct", "authenticate", "source"]
    assert not (tmp_path / "out").exists()


def test_selector_primary_rejects_duplicate_product_before_data_access(tmp_path, env):
    config_path = env(rows())
    config = yaml.safe_load(config_path.read_text())
    config["strategies"][0]["params"].update(primary_instrument="CFFEX.IF*1", product="IF")
    config_path.write_text(yaml.safe_dump(config))

    with pytest.raises(ValueError, match="product.*primary_instrument"):
        load_config(config_path, start="2025-01-02", end="2025-01-03")
    assert not (tmp_path / "out" / "run.json").exists()


def test_batch_decides_all_instances_by_trading_day(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    calls = []
    original = WeightStub.decide

    def decide(self, as_of, view):
        result = original(self, as_of, view)
        if result:
            calls.append((self.weight, self.decisions[-1]["trading_date"]))
        return result

    monkeypatch.setattr(WeightStub, "decide", decide)
    config_path = env(rows())
    config = yaml.safe_load(config_path.read_text())
    other = {**config["strategies"][0], "params": {**config["strategies"][0]["params"]}}
    other["params"]["weight"] = 0.4
    config["strategies"].append(dict(other, id="strategy-2"))
    config_path.write_text(yaml.safe_dump(config))

    run(tmp_path, config_path)

    assert calls == [
        (0.6, date(2025, 1, 2)),
        (0.6, date(2025, 1, 2)),
        (0.4, date(2025, 1, 2)),
        (0.4, date(2025, 1, 2)),
        (0.6, date(2025, 1, 3)),
        (0.6, date(2025, 1, 3)),
        (0.4, date(2025, 1, 3)),
        (0.4, date(2025, 1, 3)),
    ]


def test_weight_decide_uses_admitted_clock_and_bounded_strategy_rows(tmp_path, env, monkeypatch):
    import weight_stub
    from joseph_dal.coverage import CoverageCell

    first, second = date(2025, 1, 2), date(2025, 1, 3)
    early = shanghai(first.isoformat(), "09:35")
    late = shanghai(first.isoformat(), "15:00")
    data = rows()
    data["example-bars"] = [
        dict(data["example-bars"][0], close=1.0),
        dict(data["example-bars"][0], close=2.0, known_at=shanghai(first.isoformat(), "10:02")),
        data["example-bars"][1],
        dict(
            data["example-bars"][0],
            day=second.isoformat(),
            timestamp=shanghai(second.isoformat(), "09:35"),
            close=5.0,
        ),
    ]
    calls = []

    class DecideOnly:
        target_kind = "weights"
        products = ("IF",)
        timezone = "Asia/Shanghai"
        planning = "calendar"
        warmup_sessions = 1
        clock = "example-bars"
        lookback_sessions = 0
        session_admission = False
        decision_timing = "same_close"
        primary_instrument = "CFFEX.IF2502"

        build_targets = weight_stub.WeightStub.build_targets

        def __init__(self, **_):
            pass

        def demands(self, start, end):
            return [CoverageCell(self.clock, day, "IF") for day in self.sessions]

        def decide(self, as_of, view):
            assert as_of == view.as_of and as_of.utcoffset() is not None
            with pytest.raises(ValueError, match="future-bar-minute"):
                view.rows("future-bar-minute")
            visible = view.rows(self.clock)
            with pytest.raises(TypeError):
                visible[0]["close"] = -1.0
            calls.append((as_of.astimezone(UTC).isoformat(), [row["close"] for row in visible]))
            return []

    monkeypatch.setitem(weight_stub.STRATEGIES, "WeightStub", DecideOnly)
    result = run(tmp_path, env(data))
    assert calls == [
        (early, [1.0]),
        (early, [1.0]),
        (late, [1.0, 2.0, 3000.0]),
        (shanghai(second.isoformat(), "09:35"), [5.0]),
    ]
    tables = result.instances["strategy-1"].tables
    assert tables["daily"]["trading_date"].to_pylist() == [first, second]


@pytest.mark.parametrize("clock", ["missing", "null", "known"])
def test_strategy_decision_ignores_unknown_contract_day_field(tmp_path, env, monkeypatch, clock):
    from joseph_dal.coverage import CoverageCell
    from weight_stub import WeightStub

    original_demands = WeightStub.demands
    original_decide = WeightStub.decide
    observed = []

    def demands(self, start, end):
        return [
            *original_demands(self, start, end),
            *(CoverageCell("future-bar", day, "IF") for day in self.sessions),
        ]

    def decide(self, as_of, view):
        values = [row.get("signal", 0) for row in view.rows("future-bar")]
        weight = 0.6 if max(values, default=0) > 100 else 0.0
        observed.append(weight)
        self.weight = weight
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "demands", demands)
    monkeypatch.setattr(WeightStub, "decide", decide)
    data = rows()
    for row in data["future-bar"]:
        row["signal"] = 999
        if clock != "missing":
            row["availability"]["signal"] = row["known_at"] if clock == "known" else None
    run(tmp_path, env(data))
    assert observed and (0.6 in observed if clock == "known" else set(observed) == {0.0})


def test_shared_clock_uses_dal_stamp_and_only_strategy_owned_cells(tmp_path, env, monkeypatch):
    from batch_fixture import FixtureProvider
    from joseph_dal.coverage import CoverageCell
    from weight_stub import WeightStub

    from joseph_mini.weight_types import CONTRACT_BARS

    warmup, first = date(2024, 12, 31), date(2025, 1, 2)
    morning = shanghai(first.isoformat(), "09:35")
    earlier = shanghai(first.isoformat(), "09:37")
    delayed = shanghai(first.isoformat(), "09:40")
    data = rows()
    example = data[CONTRACT_BARS][0]
    data[CONTRACT_BARS].extend(
        [
            dict(example, day=warmup.isoformat(), timestamp=shanghai(warmup.isoformat(), "15:00")),
            dict(example, timestamp=earlier),
        ]
    )
    original_iter = FixtureProvider.iter_events

    def iter_events(revision, capability):
        events = [
            (
                cell,
                datetime.fromisoformat(delayed)
                if capability == CONTRACT_BARS and row["timestamp"] == morning
                else stamp,
                row,
            )
            for cell, stamp, row in original_iter(revision, capability)
        ]
        return iter(sorted(events, key=lambda event: event[1]))

    def demands(self, start, end):
        return [CoverageCell(self.clock, day, "IF", 5) for day in (warmup, first, date(2025, 1, 3))]

    calls = []

    def decide(self, as_of, view):
        calls.append(
            (as_of.isoformat(), [(row["day"], row["timestamp"]) for row in view.rows(self.clock)])
        )
        return ()

    monkeypatch.setattr(FixtureProvider, "iter_events", staticmethod(iter_events))
    monkeypatch.setattr(WeightStub, "clock", CONTRACT_BARS)
    monkeypatch.setattr(WeightStub, "lookback_sessions", 1)
    monkeypatch.setattr(WeightStub, "demands", demands)
    monkeypatch.setattr(WeightStub, "decide", decide)
    result = run(tmp_path, env(data))
    warm = (warmup.isoformat(), shanghai(warmup.isoformat(), "15:00"))
    before = [warm, (first.isoformat(), earlier)]
    after = [*before, *((first.isoformat(), morning),) * 2]
    close = shanghai(first.isoformat(), "15:00")
    expected_first_day = [
        (earlier, before),
        (delayed, after),
        (delayed, after),
        (close, [*after, *((first.isoformat(), close),) * 2]),
        (close, [*after, *((first.isoformat(), close),) * 2]),
    ]
    assert calls[:5] == expected_first_day
    assert all(stamp[:10] == "2025-01-03" for stamp, _ in calls[5:])
    assert all(warm not in rows for _, rows in calls[5:])
    assert result.instances["strategy-1"].tables["daily"].num_rows == 2


def test_clock_without_admitted_coverage_does_not_run_decide(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    calls = []
    monkeypatch.setattr(WeightStub, "decide", lambda *args: calls.append(args))
    data = rows()
    data["example-bars"] = data["example-bars"][:2]
    with pytest.raises(BatchError, match=r"insufficient coverage for example-bars.*2025-01-03"):
        run(tmp_path, env(data))
    assert calls == []
    assert not (tmp_path / "out" / "run.json").exists()


def test_weight_inputs_decode_one_replay_day_at_a_time(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    from joseph_mini import batch_admission

    original_merge = batch_admission._merged_events
    reads = []

    def merged_events(capability, result, cells=None):
        for stamp, row in original_merge(capability, result, cells):
            if capability == "future-bar-minute":
                reads.append(row["day"])
            yield stamp, row

    original_decide = WeightStub.decide
    next_day_reads = []

    def decide(self, as_of, view):
        next_day_reads.append(reads.count("2025-01-03"))
        return original_decide(self, as_of, view)

    monkeypatch.setattr(batch_admission, "_merged_events", merged_events)
    monkeypatch.setattr(WeightStub, "decide", decide)
    run(tmp_path, env(rows()))
    assert next_day_reads[0] == 0
    assert "2025-01-03" in reads


@pytest.mark.parametrize("lookback", [0, 1])
@pytest.mark.parametrize("overlapping_execution", [False, True])
def test_interleaved_trading_days_decide_in_trading_day_order(
    tmp_path, env, monkeypatch, lookback, overlapping_execution
):
    from zoneinfo import ZoneInfo

    from weight_stub import WeightStub

    data = rows()
    first, second = "2025-01-02", "2025-01-03"
    clocks = [
        (second, first, "21:00"),
        (first, first, "21:30"),
        (second, first, "21:30"),
        (first, first, "22:00"),
        (second, second, "09:35"),
    ]
    signals = []
    bars = []
    for day, civil_day, clock in clocks:
        stamp = shanghai(civil_day, clock)
        signals.append(dict(data["example-bars"][0], day=day, timestamp=stamp))
        if day == first or civil_day == second or overlapping_execution:
            for symbol in ("CFFEX.IF2502", "CFFEX.IF2503"):
                bars.append(
                    dict(data["future-bar-minute"][0], day=day, symbol=symbol, timestamp=stamp)
                )
    bars.extend(
        row
        for row in data["future-bar-minute"]
        if row["day"] == second and row["timestamp"] == shanghai(second, "15:00")
    )
    data["example-bars"] = signals
    data["future-bar-minute"] = bars
    for row in data["future-bar"]:
        if row["day"] == first:
            row.update(timestamp=shanghai(first, "22:10"), known_at=shanghai(first, "22:10"))

    ordered_clocks = sorted(clocks, key=lambda item: (item[0], item[1], item[2]))
    calls = []
    builds = []
    original_build = WeightStub.build_targets

    def decide(self, as_of, view):
        visible = [(row["day"], row["timestamp"]) for row in view.rows(self.clock)]
        self.weight = (len(calls) + 1) / 10
        day = ordered_clocks[len(calls)][0]
        calls.append((as_of, visible, self.weight))
        index = sum(record["trading_date"].isoformat() == day for record in self.decisions)
        self.decisions.append(
            {
                "decision_id": f"{day}#{index}",
                "trading_date": date.fromisoformat(day),
                "timestamp": as_of.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None),
                "symbol": "IF",
                "weight": self.weight,
                "inputs": {},
            }
        )
        return [("IF", self.weight)]

    def build(self, as_of, weights, context):
        builds.append((as_of, tuple(weights)))
        with pytest.raises(ValueError, match="decision cutoff"):
            context.main("IF", as_of + timedelta(seconds=1))
        return original_build(self, as_of, weights, context)

    monkeypatch.setattr(WeightStub, "lookback_sessions", lookback)
    monkeypatch.setattr(WeightStub, "decide", decide)
    monkeypatch.setattr(WeightStub, "build_targets", build)
    if overlapping_execution:
        with pytest.raises(BatchError, match="replay failed") as failure:
            run(tmp_path, env(data))
        assert str(failure.value.__cause__) == "day must follow previous settlement"
        return
    result = run(tmp_path, env(data))
    assert [stamp.isoformat() for stamp, _, _ in calls] == [
        shanghai(civil_day, clock) for _, civil_day, clock in ordered_clocks
    ]
    assert [weight for _, _, weight in calls] == [0.1, 0.2, 0.3, 0.4, 0.5]
    for index, (stamp, visible, _) in enumerate(calls):
        day = ordered_clocks[index][0]
        expected_days = {day} | ({first} if lookback and day == second else set())
        assert visible == [
            (seen_day, shanghai(civil_day, seen_clock))
            for seen_day, civil_day, seen_clock in clocks
            if seen_day in expected_days
            and datetime.fromisoformat(shanghai(civil_day, seen_clock)) <= stamp
        ]
        assert all(datetime.fromisoformat(row_stamp) <= stamp for _, row_stamp in visible)
    records = result.instances["strategy-1"].tables["decisions"].to_pylist()
    assert {(str(row["trading_date"]), row["weight"]) for row in records} == {
        (day, (index + 1) / 10) for index, (day, _, _) in enumerate(ordered_clocks)
    }
    assert {(stamp.isoformat(), weights[0][1]) for stamp, weights in builds} == {
        (shanghai(civil_day, clock), (index + 1) / 10)
        for index, (day, civil_day, clock) in enumerate(ordered_clocks)
        if day == first or civil_day == second
    }
    allocations = result.instances["strategy-1"].tables["allocations"].to_pylist()
    assert sum("no contract bar" in (row["reason"] or "") for row in allocations) == 2


def test_weight_replay_retains_each_contract_day_row_once():
    from weight_stub import WeightStub

    from joseph_mini.futures_inputs import FuturesInputs
    from joseph_mini.futures_plan import FuturesDayPlanner
    from joseph_mini.portfolio import EpisodeSizing

    strategy = WeightStub()
    allocation = EpisodeSizing(3_000_000)
    replay = FuturesDayPlanner(
        FuturesInputs(strategy.products, strategy.timezone, "fixture"), allocation, strategy
    )
    data = rows()
    replay.inputs.load(data, [date.fromisoformat(day) for day in trading_days()])

    def row_references(value):
        if isinstance(value, dict):
            if {"product", "day", "symbol"} <= value.keys():
                return 1
            return sum(row_references(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return sum(row_references(item) for item in value)
        return 0

    assert row_references(vars(replay.inputs)) + row_references(vars(replay)) == len(
        data["future-bar"]
    )


def test_load_bars_retains_window_rows():
    from weight_stub import WeightStub

    from joseph_mini.futures_inputs import FuturesInputs
    from joseph_mini.futures_plan import FuturesDayPlanner
    from joseph_mini.portfolio import EpisodeSizing
    from joseph_mini.weight_types import CONTRACT_DAY, WeightDecision

    strategy = WeightStub()
    allocation = EpisodeSizing(3_000_000)
    contract_rows = [
        dict(row, open_interest=1000.0 if row["symbol"] == "CFFEX.IF2503" else 2000.0)
        for row in globals()["rows"]()[CONTRACT_DAY]
    ]
    calendar = tuple(date.fromisoformat(day) for day in trading_days())

    allocation.share(1)

    def make_replay():
        replay = FuturesDayPlanner(
            FuturesInputs(strategy.products, strategy.timezone, "fixture"), allocation, strategy
        )
        replay.inputs.load({CONTRACT_DAY: contract_rows}, calendar)
        return replay

    days = tuple(date(2025, 1, day) for day in (2, 3, 4))
    symbol = "CFFEX.IF2502"
    stamps = [datetime.fromisoformat(shanghai(day.isoformat(), "15:00")) for day in days]
    rows = [
        {
            "day": day.isoformat(),
            "timestamp": stamp.isoformat(),
            "symbol": symbol,
            "open": 100.0 + index,
            "high": 100.0 + index,
            "low": 100.0 + index,
            "close": 100.0 + index,
            "volume": 1.0,
        }
        for index, (day, stamp) in enumerate(zip(days, stamps, strict=True))
    ]
    arrivals = {(day, stamp, symbol): stamp for day, stamp in zip(days, stamps, strict=True)}
    replay = make_replay()
    initial = replay.inputs.load_bars(rows[:2], arrivals)
    replay.inputs.retain_bar_window(days[1], 1, days, initial)
    row_index, arrival_index = replay.inputs._bar_rows, replay.inputs._bar_arrivals
    retained_key = (days[1], replay.inputs._local(stamps[1]), symbol)
    retained = replay.inputs._bar_rows[retained_key]
    retained_bar = replay.inputs.bars[retained_key]
    retained_input = initial[days[1]][0]
    indexed = replay.inputs.load_bars([dict(rows[1]), rows[2]], arrivals)
    assert indexed[days[1]][0] is retained_input
    replay.inputs.retain_bar_window(days[2], 1, days, indexed)
    baseline = make_replay()
    rebuilt = baseline.inputs.load_bars(rows[1:], arrivals)
    baseline.inputs.retain_bar_window(days[2], 1, days, rebuilt)
    assert replay.inputs._bar_rows is row_index and replay.inputs._bar_arrivals is arrival_index
    assert replay.inputs._bar_rows[retained_key] is retained
    assert replay.inputs.bars[retained_key] is retained_bar
    assert (
        set(replay.inputs._bar_rows) == set(replay.inputs._bar_arrivals) == set(replay.inputs.bars)
    )
    assert {key[0] for key in replay.inputs._bar_rows} == set(days[1:])
    assert replay.inputs._bar_rows == baseline.inputs._bar_rows
    assert replay.inputs._bar_arrivals == baseline.inputs._bar_arrivals
    assert replay.inputs.bars == baseline.inputs.bars
    decision = WeightDecision(stamps[1], (("IF", 0.5),))
    for instance in (replay, baseline):
        instance.inputs.prepare_snapshot(days[1], days[0], stamps[1], symbol, None, {}, {})
    actual_plan = replay.plan(days[1], [decision], ())
    baseline_plan = baseline.plan(days[1], [decision], ())
    assert actual_plan.opportunities == baseline_plan.opportunities
    assert actual_plan.opportunities, (replay.gaps, replay.universe)
    for day, stamp in zip(days[1:], stamps[1:], strict=True):
        assert replay.inputs._bar(
            day, replay.inputs._local(stamp), symbol, stamp
        ) == baseline.inputs._bar(day, baseline.inputs._local(stamp), symbol, stamp)
    changed = dict(rows[1], close=150.0, high=150.0)
    updated = replay.inputs.load_bars([changed, rows[2]], arrivals)
    assert updated[days[1]][0] is not retained_input
    replay.inputs.retain_bar_window(days[2], 1, days, updated)
    assert replay.inputs.bars[retained_key].close == 150.0
    assert replay.inputs.bars[retained_key] is not retained_bar
    new_stamp = stamps[1] + timedelta(minutes=5)
    added = dict(changed, timestamp=new_stamp.isoformat())
    updated = replay.inputs.load_bars([changed, added, rows[2]], arrivals)
    replay.inputs.retain_bar_window(days[2], 1, days, updated)
    assert (days[1], replay.inputs._local(new_stamp), symbol) in replay.inputs.bars


@pytest.mark.parametrize("lookback", [0, 1])
def test_contract_bar_price_and_arrival_are_scoped_to_explicit_day(lookback):
    from weight_stub import WeightStub

    from joseph_mini.futures_inputs import FuturesInputs
    from joseph_mini.futures_plan import FuturesDayPlanner
    from joseph_mini.futures_targets import TargetContext
    from joseph_mini.portfolio import EpisodeSizing
    from joseph_mini.weight_types import WeightStrategyError

    first, second = date(2025, 1, 2), date(2025, 1, 3)
    stamp = datetime.fromisoformat(shanghai(first.isoformat(), "21:30"))
    symbol = "CFFEX.IF2502"
    row = {
        "day": first.isoformat(),
        "timestamp": stamp.isoformat(),
        "symbol": symbol,
        "open": 100.0,
        "high": 100.0,
        "low": 100.0,
        "close": 100.0,
        "volume": 1.0,
    }
    later = dict(row, day=second.isoformat(), open=200.0, high=200.0, low=200.0, close=200.0)
    strategy = WeightStub()
    allocation = EpisodeSizing(3_000_000)
    replay = FuturesDayPlanner(
        FuturesInputs(strategy.products, strategy.timezone, "fixture"), allocation, strategy
    )
    calendar = (first, second)
    local_stamp = replay.inputs._local(stamp)

    prior = replay.inputs.load_bars([row])
    replay.inputs.retain_bar_window(first, lookback, calendar, prior)
    replay.inputs.retain_bar_window(second, lookback, calendar, prior)
    assert not replay.inputs._has_price(second, local_stamp, symbol, stamp)

    replay = FuturesDayPlanner(
        FuturesInputs(strategy.products, strategy.timezone, "fixture"), allocation, strategy
    )
    delayed = stamp + timedelta(minutes=1)
    indexed = replay.inputs.load_bars(
        [row, later], {(first, stamp, symbol): stamp, (second, stamp, symbol): delayed}
    )
    replay.inputs.retain_bar_window(second, lookback, calendar, indexed)
    assert not replay.inputs._has_price(second, local_stamp, symbol, stamp)
    assert replay.inputs._has_price(second, local_stamp, symbol, delayed)
    context = TargetContext(replay.inputs, second, stamp)
    with pytest.raises(WeightStrategyError, match="missing contract bar"):
        context.price(symbol, stamp)
    replay.inputs._bar_arrivals[(second, local_stamp, symbol)] = stamp
    assert context.price(symbol, stamp) == 200.0
    if lookback:
        assert replay.inputs._bar(first, local_stamp, symbol, stamp).close == 100.0
    with pytest.raises(WeightStrategyError, match="duplicate contract bar"):
        replay.inputs.load_bars([row, dict(row)])


@pytest.mark.parametrize("lookback", [0, 1])
def test_weight_replay_retains_bar_window_by_trading_session(tmp_path, env, monkeypatch, lookback):
    from joseph_dal.coverage import CoverageCell
    from weight_stub import WeightStub

    from joseph_mini.futures_plan import FuturesDayPlanner
    from joseph_mini.weight_types import CONTRACT_BARS

    warmup = date(2024, 12, 31)
    first, friday, monday = date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6)
    original_demands = WeightStub.demands

    def demands(self, start, end):
        return [*original_demands(self, start, end), CoverageCell(CONTRACT_BARS, warmup, "IF", 5)]

    monkeypatch.setattr(WeightStub, "demands", demands)
    monkeypatch.setattr(WeightStub, "lookback_sessions", lookback, raising=False)
    data = rows()
    for day in ("2025-01-04", "2025-01-05", "2025-01-06"):
        data["trading-calendar"].append(
            {
                "day": day,
                "subject": None,
                "timestamp": local(day, "00:00"),
                "is_trading": day.endswith("06"),
            }
        )
    for capability in (CONTRACT_BARS, "example-bars", "future-bar"):
        for row in list(data[capability]):
            if row["day"] == friday.isoformat():
                monday_row = dict(row, day=monday.isoformat())
                for clock in ("timestamp", "known_at"):
                    if clock in row:
                        monday_row[clock] = (
                            datetime.fromisoformat(row[clock]) + (monday - friday)
                        ).isoformat()
                data[capability].append(monday_row)
    late_close = shanghai(first.isoformat(), "21:10")
    for row in data["future-bar"]:
        if row["day"] == first.isoformat():
            row.update(timestamp=late_close, known_at=late_close)
    morning = data[CONTRACT_BARS][0]
    data[CONTRACT_BARS].extend(
        [
            dict(morning, day=warmup.isoformat(), timestamp=shanghai(warmup.isoformat(), "15:00")),
            dict(morning, day=friday.isoformat(), timestamp=shanghai(first.isoformat(), "21:05")),
            dict(morning, timestamp=shanghai(first.isoformat(), "21:10")),
        ]
    )
    original_plan = FuturesDayPlanner.plan
    retained = {}
    fed = {}

    def plan(self, day, targets, positions, **kwargs):
        result = original_plan(self, day, targets, positions, **kwargs)
        retained[day] = {bar.trading_date for bar in self.inputs.bars.values()}
        fed[day] = {bar.trading_date for at_time in result.bars for bar in at_time.values()}
        if day == friday:
            assert any(
                bar.timestamp == datetime(2025, 1, 2, 21, 5)
                for at_time in result.bars
                for bar in at_time.values()
            )
        return result

    monkeypatch.setattr(FuturesDayPlanner, "plan", plan)
    run_batch(
        load_config(env(data), start=first.isoformat(), end=monday.isoformat()),
        base_dir=tmp_path / "work",
        output=tmp_path / "out",
        date_source="cli",
    )
    assert fed == {day: {day} for day in (first, friday, monday)}
    assert retained == (
        {first: {warmup, first}, friday: {first, friday}, monday: {friday, monday}}
        if lookback
        else {day: {day} for day in (first, friday, monday)}
    )


def test_pricing_index_work_is_bounded_by_new_sessions(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    from joseph_mini.futures_inputs import FuturesInputs
    from joseph_mini.weight_types import CONTRACT_BARS

    monkeypatch.setattr(WeightStub, "lookback_sessions", 1, raising=False)
    data = rows()
    counts = []
    original = FuturesInputs._partition_bars

    def partition(self, rows):
        items = list(rows)
        counts.append(len(items))
        return original(self, items)

    monkeypatch.setattr(FuturesInputs, "_partition_bars", partition)
    run(tmp_path, env(data))
    new_rows = sum(row["day"] == "2025-01-03" for row in data[CONTRACT_BARS])
    assert len(counts) == 3
    assert counts[-1] <= new_rows


def test_economic_field_reuses_resolution_for_session(monkeypatch):
    from weight_stub import WeightStub

    from joseph_mini.futures_inputs import FuturesInputs
    from joseph_mini.futures_plan import FuturesDayPlanner
    from joseph_mini.portfolio import EpisodeSizing

    strategy = WeightStub()
    allocation = EpisodeSizing(3_000_000)
    replay = FuturesDayPlanner(
        FuturesInputs(strategy.products, strategy.timezone, "fixture"), allocation, strategy
    )
    calendar = tuple(date.fromisoformat(day) for day in trading_days())
    replay.inputs.load({"future-bar": rows()["future-bar"]}, calendar)
    count = 0
    original = replay.inputs._field_clock

    def clock(row, name):
        nonlocal count
        count += 1
        return original(row, name)

    monkeypatch.setattr(replay.inputs, "_field_clock", clock)
    cutoff = datetime.fromisoformat(shanghai("2025-01-03", "15:00"))
    first = replay.inputs._economic_field(calendar[-1], "CFFEX.IF2502", "multiplier", cutoff)
    initial_count = count
    assert (
        replay.inputs._economic_field(calendar[-1], "CFFEX.IF2502", "multiplier", cutoff) == first
    )
    assert count == initial_count


def test_weight_decide_cannot_change_host_contract_bars(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    from joseph_mini.weight_types import CONTRACT_BARS

    config = env(rows())
    baseline = run(tmp_path, config, output="baseline").instances["strategy-1"].tables
    original_decide = WeightStub.decide

    def decide(self, as_of, view):
        with pytest.raises(ValueError, match=CONTRACT_BARS):
            view.rows(CONTRACT_BARS)
        with pytest.raises(TypeError):
            view.rows(self.clock)[-1]["close"] = 6000.0
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", decide)
    actual = run(tmp_path, config).instances["strategy-1"].tables
    assert actual["fills"]["fill_price"].to_pylist()[0] == 3000.0
    for table in ("allocations", "orders", "fills"):
        assert actual[table].equals(baseline[table])


def test_weight_cold_and_warm_cache_results_match(tmp_path, env):
    config = env(rows())
    published = {}
    for output in ("cold", "warm"):
        run_batch(
            load_config(config, start="2025-01-02", end="2025-01-03"),
            base_dir=tmp_path / "work",
            output=tmp_path / output,
            date_source="cli",
        )
        published[output] = read_results(tmp_path / output)
    cold, warm = published.values()
    assert (
        cold.manifest["instances"][0]["provenance"] == warm.manifest["instances"][0]["provenance"]
    )
    assert cold.run["strategies"][0]["input_bounds"] == warm.run["strategies"][0]["input_bounds"]
    for name, table in cold.instances["strategy-1"].tables.items():
        assert table.equals(warm.instances["strategy-1"].tables[name]), name


def test_weights_become_engine_days_sized_by_the_portfolio(tmp_path, env):
    result = run(tmp_path, env(rows()))
    assert result.manifest["format_version"] == "v3"
    capabilities = [entry["capability"] for entry in result.manifest["instances"][0]["provenance"]]
    assert set(capabilities) == set(CAPABILITIES)
    tables = result.instances["strategy-1"].tables
    decisions = tables["decisions"].to_pylist()
    assert [row["weight"] for row in decisions] == [0.6] * 4
    assert all(row["target_quantity"] is None for row in decisions)
    allocations = tables["allocations"].to_pylist()
    assert [(row["share"], row["notional"]) for row in allocations] == [(3_000_000, 1_800_000)] * 4
    assert all(row["requested_quantity"] == 2.0 for row in allocations)
    assert len(tables["positions"].to_pylist()) == 2
    orders = tables["orders"].to_pylist()
    assert [row["kind"] for row in orders] == ["decision"]
    assert orders[0]["quantity"] == 2.0 and orders[0]["decision_id"] == "2025-01-02#0"
    assert result.instances["strategy-1"].summary["fill_count"] == 1
    assert result.instances["strategy-1"].summary["warnings"][0]["positions"][0]["quantity"] == 2.0
    universe = result.run["strategies"][0]["universe"]
    assert [(e["day"], e["index"], e["contract"], e["status"]) for e in universe] == [
        ("2025-01-02", 0, "CFFEX.IF2502", "resolved"),
        ("2025-01-02", 1, "CFFEX.IF2502", "resolved"),
        ("2025-01-03", 0, "CFFEX.IF2502", "resolved"),
        ("2025-01-03", 1, "CFFEX.IF2502", "resolved"),
    ]
    assert all(entry["rule"] is None and entry["receipt"] is None for entry in universe)


@pytest.mark.parametrize(
    ("method", "key"), [("main", "IF"), ("price", "CFFEX.IF2502"), ("multiplier", "CFFEX.IF2502")]
)
@pytest.mark.parametrize("query", ["other_bar", "naive"])
def test_target_context_rejects_a_different_cutoff(tmp_path, env, monkeypatch, method, key, query):
    from weight_stub import WeightStub

    original = WeightStub.build_targets

    def build_targets(self, as_of, weights, context):
        other = (
            as_of.replace(hour=15, minute=0) if query == "other_bar" else as_of.replace(tzinfo=None)
        )
        getattr(context, method)(key, other)
        return original(self, as_of, weights, context)

    monkeypatch.setattr(WeightStub, "build_targets", build_targets)
    with pytest.raises(BatchError, match=r"TargetContext.*decision cutoff"):
        run(tmp_path, env(rows()))


def test_target_context_accepts_the_same_instant_in_utc(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    config = env(rows())
    baseline = run(tmp_path, config, output="local").instances["strategy-1"].tables
    original = WeightStub.build_targets

    def build_targets(self, as_of, weights, context):
        assert not hasattr(context, "inputs")
        assert not hasattr(context, "policy")
        return original(self, as_of.astimezone(UTC), weights, context)

    monkeypatch.setattr(WeightStub, "build_targets", build_targets)
    actual = run(tmp_path, config, output="utc").instances["strategy-1"].tables
    assert actual.keys() == baseline.keys()
    for name, table in actual.items():
        assert table.equals(baseline[name]), name


def test_fixed_contract_does_not_require_legacy_initial_state(tmp_path, env):
    result = run(tmp_path, env(rows(), initial={}))
    tables = result.instances["strategy-1"].tables
    assert tables["fills"].num_rows > 0
    assert [entry["status"] for entry in result.run["strategies"][0]["universe"]] == [
        "resolved"
    ] * 4
    assert [row["weight"] for row in tables["decisions"].to_pylist()] == [0.6] * 4


def test_framework_demands_need_sources(tmp_path, env):
    data = rows()
    sources = {c: ["fixture"] for c in CAPABILITIES if c != "future-bar"}
    with pytest.raises(BatchError, match="configure sources for each demand"):
        run(tmp_path, env(data, sources=sources))


def _after_cut_rows():
    """The 15:00 bars and the end-of-day open interest of 2025-01-02 favour IF2503."""
    data = rows()
    for row in data["future-bar-minute"]:
        if row["day"] == "2025-01-02" and row["timestamp"].endswith("07:00:00+00:00"):
            row.update(open=3100.0, high=3100.0, low=3100.0, close=3100.0)
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["open_interest"] = 9000.0
            row["availability"]["open_interest"] = shanghai("2025-01-02", "15:00")
    return data


def _decision_rows(result, decision_id):
    """The decision record, its allocation and the orders and fills it produced."""
    tables = result.instances["strategy-1"].tables
    decisions = [r for r in tables["decisions"].to_pylist() if r["decision_id"] == decision_id]
    allocations = [r for r in tables["allocations"].to_pylist() if r["decision_id"] == decision_id]
    orders = [r for r in tables["orders"].to_pylist() if r["decision_id"] == decision_id]
    order_ids = {r["order_id"] for r in orders}
    fills = [r for r in tables["fills"].to_pylist() if r["order_id"] in order_ids]
    return decisions, allocations, orders, fills


def _universe(result, day, index=0):
    entries = [
        e
        for e in result.run["strategies"][0]["universe"]
        if e["day"] == day and e["index"] == index
    ]
    assert len(entries) == 1
    return entries[0]


def test_intraday_truncation_leaves_the_morning_decision_unchanged(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    original_decide = WeightStub.decide

    def decide(self, as_of, view):
        self.weight = view.rows(self.clock)[-1]["close"] / 5000
        return original_decide(self, as_of, view)

    import joseph_trading_gw
    from test_execution_routing import RecordingGateway

    original_open = joseph_trading_gw.open_session
    sessions = []

    def recording_session(*args, **kwargs):
        session = RecordingGateway(original_open(*args, **kwargs))
        sessions.append(session)
        return session

    monkeypatch.setattr(joseph_trading_gw, "open_session", recording_session)
    monkeypatch.setattr(WeightStub, "decide", decide)
    morning_cutoff = datetime(2025, 1, 2, 9, 35)
    source = rows()
    revised = _after_cut_rows()
    revised["example-bars"][1]["close"] = 1000.0
    baseline = run(tmp_path, env(source), output="base")
    altered = run(tmp_path, env(revised), output="altered")
    # Remove only the suffix of the strategy's first-day input, not the mandatory
    # closing bar or settlement inputs. Later execution is outside this comparison.
    source["example-bars"].pop(1)
    truncated = run(tmp_path, env(source), output="truncated")

    def through_cutoff(result):
        tables = result.instances["strategy-1"].tables
        return {
            name: [
                row
                for row in tables[name].to_pylist()
                if row["trading_date"] == morning_cutoff.date()
                and row[field] is not None
                and datetime.fromisoformat(row[field]) <= morning_cutoff
            ]
            for name, field in (
                ("decisions", "timestamp"),
                ("orders", "submitted_at"),
                ("fills", "filled_at"),
                ("actions", "timestamp"),
                ("ledger", "timestamp"),
            )
        }

    assert through_cutoff(baseline) == through_cutoff(altered) == through_cutoff(truncated)
    commands = [
        [command for command in session.commands if command.as_of <= morning_cutoff]
        for session in sessions
    ]
    assert len(commands) == 3 and commands[0]
    assert commands[0] == commands[1] == commands[2]
    assert [r["weight"] for r in _decision_rows(altered, "2025-01-02#1")[0]] == [0.2]
    morning = "2025-01-02#0"  # the 09:35 decision
    for name, left, right in zip(
        ("decisions", "allocations", "orders", "fills"),
        _decision_rows(baseline, morning),
        _decision_rows(altered, morning),
        strict=True,
    ):
        assert left, f"{name}: the morning decision produced no rows"
        assert left == right, name
    # A fixed real contract bypasses later observations and remains frozen for every decision.
    assert tuple(_universe(altered, "2025-01-02")[k] for k in ("contract", "status")) == (
        "CFFEX.IF2502",
        "resolved",
    )
    for result in (baseline, altered):
        entry = _universe(result, "2025-01-03")
        assert (entry["contract"], entry["status"]) == ("CFFEX.IF2502", "resolved")


def test_late_multiplier_does_not_change_morning_admission(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    original_decide = WeightStub.decide

    def decide(self, as_of, view):
        self.weight = 0 if as_of.hour == 6 else 60
        return original_decide(self, as_of, view)

    monkeypatch.setattr(WeightStub, "decide", decide)
    early = rows()
    late = rows()
    for data in (early, late):
        for capability in ("example-bars", "future-bar-minute"):
            for row in data[capability]:
                if row["timestamp"].endswith("07:00:00+00:00"):
                    row["timestamp"] = row["timestamp"].replace("07:00:00", "06:55:00")
    for row in late["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2502":
            row["multiplier"] = 600.0
            row["availability"]["multiplier"] = shanghai("2025-01-02", "15:00")

    def limited_capital(config):
        content = yaml.safe_load(config.read_text())
        content["accounts"][0]["initial_capital"] = 200_000
        config.write_text(yaml.safe_dump(content))
        return config

    baseline = run(tmp_path, limited_capital(env(early, weight=60)), output="early")
    actual = run(tmp_path, limited_capital(env(late, weight=60)), output="late")
    morning = "2025-01-02#0"
    assert (
        _decision_rows(actual, morning)[1][0]["admitted_quantity"]
        == _decision_rows(baseline, morning)[1][0]["admitted_quantity"]
    )


def test_unrelated_new_contract_needs_no_early_multiplier(tmp_path, env):
    data = rows()
    data["future-bar"] = [
        row
        for row in data["future-bar"]
        if row["symbol"] != "CFFEX.IF2503" or row["day"] >= "2025-01-02"
    ]
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["availability"]["multiplier"] = shanghai("2025-01-02", "15:00")
    result = run(tmp_path, env(data))
    assert _decision_rows(result, "2025-01-02#0")[1][0]["requested_quantity"] == 2.0


@pytest.mark.parametrize(
    ("price", "known_at"),
    [(3100.0, "15:12"), (3100.0, None), (0.0, "15:00")],
)
def test_required_settlement_reports_gap_at_close(tmp_path, env, price, known_at):
    data = rows()
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2502":
            row["settle"] = price
            row["availability"]["settle"] = shanghai(row["day"], known_at) if known_at else None
    path = env(data)
    config = yaml.safe_load(path.read_text())
    config["settlement_cutoffs"] = {d: shanghai(d, "15:05") for d in ("2025-01-02", "2025-01-03")}
    config["session_close"] = {d: shanghai(d, "15:00") for d in ("2025-01-02", "2025-01-03")}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(BatchError, match="settlement gap on 2025-01-02.*CFFEX.IF2502"):
        run(tmp_path, path)


def test_irrelevant_contract_with_unknown_settlement_is_not_required(tmp_path, env):
    data = rows()
    for row in data["future-bar"]:
        if row["symbol"] == "CFFEX.IF2503":
            row["settle"] = None
            row["availability"]["settle"] = None
    result = run(tmp_path, env(data))
    assert result.instances["strategy-1"].summary["fill_count"] > 0


def test_target_context_rejects_a_bar_not_known_at_the_decision(tmp_path, env):
    data = rows()
    for row in data["future-bar-minute"]:
        if (
            row["day"] == "2025-01-02"
            and row["symbol"] == "CFFEX.IF2502"
            and row["timestamp"] == shanghai("2025-01-02", "09:35")
        ):
            row["known_at"] = shanghai("2025-01-02", "09:40")
    result = run(tmp_path, env(data))
    morning, close = (
        _decision_rows(result, decision_id)[1][0]["requested_quantity"]
        for decision_id in ("2025-01-02#0", "2025-01-02#1")
    )
    assert morning is None
    assert close == 2.0


def test_host_bar_waits_for_its_dal_arrival(tmp_path, env, monkeypatch):
    from batch_fixture import FixtureProvider

    from joseph_mini.weight_types import CONTRACT_BARS

    original_iter = FixtureProvider.iter_events
    morning = shanghai("2025-01-02", "09:35")
    delayed = shanghai("2025-01-02", "09:40")

    def iter_events(revision, capability):
        events = [
            (
                cell,
                datetime.fromisoformat(delayed)
                if capability == CONTRACT_BARS and row["timestamp"] == morning
                else stamp,
                row,
            )
            for cell, stamp, row in original_iter(revision, capability)
        ]
        return iter(sorted(events, key=lambda event: event[1]))

    monkeypatch.setattr(FixtureProvider, "iter_events", staticmethod(iter_events))
    result = run(tmp_path, env(rows()))
    morning, close = (
        _decision_rows(result, decision_id)[1][0]["requested_quantity"]
        for decision_id in ("2025-01-02#0", "2025-01-02#1")
    )
    assert morning is None
    assert close == 2.0


def test_fixed_snapshot_ignores_later_contract_fields(tmp_path, env):
    data = _after_cut_rows()
    # IF2503's open interest is known at 14:40 and its settlement only at 14:55; the
    # decision at 14:55 would pull that later field into a bundle shared by the day.
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02" and row["symbol"] == "CFFEX.IF2503":
            row["known_at"] = shanghai("2025-01-02", "14:40")
            row["availability"] = {"settle": shanghai("2025-01-02", "14:55")}
    for day in ("2025-01-02", "2025-01-03"):
        for clock in ("14:45", "14:55"):
            stamp = shanghai(day, clock)
            data["example-bars"].append(
                {"day": day, "subject": "IF", "symbol": "IF", "timestamp": stamp, "close": 3000.0}
            )
            for symbol in ("CFFEX.IF2502", "CFFEX.IF2503"):
                data["future-bar-minute"].append(
                    {
                        "day": day,
                        "subject": "IF",
                        "symbol": symbol,
                        "timestamp": stamp,
                        "open": 3000.0,
                        "high": 3000.0,
                        "low": 3000.0,
                        "close": 3000.0,
                        "volume": 100.0,
                    }
                )
    result = run(tmp_path, env(data))
    entries = [
        (e["index"], e["status"])
        for e in result.run["strategies"][0]["universe"]
        if e["day"] == "2025-01-02"
    ]
    assert entries == [(0, "resolved"), (1, "resolved"), (2, "resolved"), (3, "resolved")]
    assert _universe(result, "2025-01-03")["contract"] == "CFFEX.IF2502"


def test_fixed_snapshot_ignores_partial_later_observation(tmp_path, env):
    data = rows()
    for row in data["future-bar"]:
        if row["day"] == "2024-12-31" and row["symbol"] == "CFFEX.IF2502":
            row["known_at"] = shanghai("2025-01-02", "10:00")
            row["availability"]["open_interest"] = shanghai("2025-01-02", "09:20")
    for row in data["future-bar"]:
        if row["day"] == "2025-01-02":
            row["availability"]["open_interest"] = shanghai("2025-01-02", "15:00")
    result = run(tmp_path, env(data))
    morning, close = (_universe(result, "2025-01-02", i) for i in (0, 1))
    assert (morning["status"], morning["contract"]) == ("resolved", "CFFEX.IF2502")
    assert (close["status"], close["contract"]) == ("resolved", "CFFEX.IF2502")


def test_allocation_rows_link_to_the_weight_decision_they_come_from(tmp_path, env, monkeypatch):
    from weight_stub import WeightStub

    build_calls = []
    original_build = WeightStub.build_targets

    def build(self, as_of, weights, context):
        build_calls.append((as_of, list(weights)))
        return original_build(self, as_of, weights, context)

    monkeypatch.setattr(WeightStub, "build_targets", build)
    data = rows()
    ih = "CFFEX.IH2502"
    for day in trading_days():
        data["future-bar"].append(
            {
                "day": day,
                "subject": "IH",
                "product": "IH",
                "symbol": ih,
                "listing_date": "2024-06-01",
                "timestamp": shanghai(day, "15:00"),
                "known_at": shanghai(day, "15:00"),
                "open_interest": 1500.0,
                "volume": 10.0,
                "multiplier": 300.0,
                "margin_rate": 0.1,
                "margin_rate_long": 0.1,
                "margin_rate_short": 0.1,
                "hedge_margin_rate_long": 0.1,
                "hedge_margin_rate_short": 0.1,
                "settle": 3000.0,
                "maturity_date": "2025-02-21",
            }
        )
    for day in ("2025-01-02", "2025-01-03"):
        for clock in ("09:35", "15:00"):
            stamp = shanghai(day, clock)
            data["example-bars"].append(
                {"day": day, "subject": "IH", "symbol": "IH", "timestamp": stamp, "close": 3000.0}
            )
            data["future-bar-minute"].append(
                {
                    "day": day,
                    "subject": "IH",
                    "symbol": ih,
                    "timestamp": stamp,
                    "open": 3000.0,
                    "high": 3000.0,
                    "low": 3000.0,
                    "close": 3000.0,
                    "volume": 100.0,
                }
            )
    # The fixed primary maps IF; IH remains unmapped and must retain its own decision IDs.
    result = run(tmp_path, env(data, products=("IF", "IH")))
    first_clock = datetime.fromisoformat(shanghai("2025-01-02", "09:35"))
    assert build_calls[:2] == [(first_clock, [("IF", 0.6)]), (first_clock, [("IH", 0.6)])]
    tables = result.instances["strategy-1"].tables
    decisions = tables["decisions"].to_pylist()
    assert [(r["decision_id"], r["symbol"]) for r in decisions][:2] == [
        ("2025-01-02#0", "IF"),
        ("2025-01-02#1", "IH"),
    ]
    allocations = tables["allocations"].to_pylist()
    assert [r["decision_id"] for r in allocations if r["requested_quantity"] is None] == [
        "2025-01-02#1",
        "2025-01-02#3",
        "2025-01-03#1",
        "2025-01-03#3",
    ]
    filled = [r for r in allocations if r["requested_quantity"] is not None]
    assert [(r["decision_id"], r["requested_quantity"]) for r in filled] == [
        ("2025-01-02#0", 2.0),
        ("2025-01-02#2", 2.0),
        ("2025-01-03#0", 2.0),
        ("2025-01-03#2", 2.0),
    ]
    orders = [r for r in tables["orders"].to_pylist() if r["kind"] == "decision"]
    assert [(r["decision_id"], r["symbol"]) for r in orders] == [("2025-01-02#0", "CFFEX.IF2502")]


def test_a_night_bar_keeps_the_trading_day_of_its_row(tmp_path, env):
    data = rows()
    # A bar stamped 21:00 on 2025-01-02 belongs to the 2025-01-03 trading day.
    stamp = shanghai("2025-01-02", "21:00")
    data["example-bars"].append(
        {"day": "2025-01-03", "subject": "IF", "symbol": "IF", "timestamp": stamp, "close": 3000.0}
    )
    for symbol in ("CFFEX.IF2502", "CFFEX.IF2503"):
        data["future-bar-minute"].append(
            {
                "day": "2025-01-03",
                "subject": "IF",
                "symbol": symbol,
                "timestamp": stamp,
                "open": 3000.0,
                "high": 3000.0,
                "low": 3000.0,
                "close": 3000.0,
                "volume": 100.0,
            }
        )
    result = run(tmp_path, env(data))
    decisions = [
        r["decision_id"]
        for r in result.instances["strategy-1"].tables["decisions"].to_pylist()
        if r["trading_date"].isoformat() == "2025-01-03"
    ]
    assert decisions == ["2025-01-03#0", "2025-01-03#1", "2025-01-03#2"]


def test_a_weight_strategy_is_never_bound_to_an_account(tmp_path, env, monkeypatch):
    import weight_stub

    bound = []

    class BoundWeights(weight_stub.WeightStub):
        def bind_account(self, share):
            bound.append(share)

    monkeypatch.setitem(weight_stub.STRATEGIES, "BoundWeights", BoundWeights)
    config = env(rows())
    data = yaml.safe_load(config.read_text())
    data["strategies"][0]["klass"] = "BoundWeights"
    config.write_text(yaml.safe_dump(data))
    result = run(tmp_path, config)
    assert bound == []
    assert result.instances["strategy-1"].tables["allocations"].num_rows == 4


def test_batch_execution_receives_and_clears_decision_views(tmp_path, env, monkeypatch):
    import joseph_exec
    from joseph_exec_immediate import Immediate

    from joseph_mini.trading.day_engine import TradingDayEngine

    seen = []
    assigned = []

    class Probe(Immediate):
        algo_id = "probe"
        capabilities = ("example-bars",)

        def on_order(self, order, context):
            seen.append((context.data.as_of, context.data.rows("example-bars")))
            super().on_order(order, context)

    original = TradingDayEngine.set_decision_views

    def track(engine, views):
        assigned.append(dict(views))
        original(engine, views)

    monkeypatch.setattr(joseph_exec, "open_execution", lambda name: joseph_exec.Execution(Probe()))
    monkeypatch.setattr(TradingDayEngine, "set_decision_views", track)
    run(tmp_path, env(rows()))
    assert seen
    for stamp, visible in seen:
        assert visible
        assert all(datetime.fromisoformat(row["timestamp"]) <= stamp for row in visible)
    assert assigned and assigned[-1] == {}
    assert all(not assigned[i] for i in range(1, len(assigned), 2))


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_batch_releases_day_views_before_next_day(tmp_path, env, monkeypatch, incremental, fails):
    import gc
    import weakref

    import joseph_exec
    import weight_stub
    from joseph_dal import CoverageCell, verify
    from joseph_exec_immediate import Immediate

    from joseph_mini import batch
    from joseph_mini._clock_admission import _ClockHistory
    from joseph_mini.weight_types import WeightDecision

    assert "view" not in WeightDecision.__dataclass_fields__
    data = rows()
    for row in data["example-bars"]:
        row["known_at"] = row["timestamp"]
    if incremental:

        def clock_request(self):
            return (
                {
                    CoverageCell(self.clock, day, "IF"): {
                        datetime.fromisoformat(shanghai(day.isoformat(), clock))
                        for clock in ("09:35", "15:00")
                    }
                    for day in self.sessions
                },
                {"close"},
            )

        monkeypatch.setattr(
            weight_stub.WeightStub, "incremental_clock_request", clock_request, raising=False
        )
        monkeypatch.setattr(verify, "replay_verification_covers", lambda revisions: True)

    class WeakView:
        def __init__(self, view):
            self.view = view

        def __getattr__(self, name):
            return getattr(self.view, name)

    history_calls = []
    view_at = batch._ParsedWindow.view_at
    history_view = _ClockHistory.view

    def standard(*args, **kwargs):
        return WeakView(view_at(*args, **kwargs))

    def fast(*args, **kwargs):
        history_calls.append(True)
        return WeakView(history_view(*args, **kwargs))

    original_boundary = batch._decision_view
    monkeypatch.setattr(batch._ParsedWindow, "view_at", standard)
    monkeypatch.setattr(_ClockHistory, "view", fast)
    monkeypatch.setattr(batch, "_decision_view", lambda view: WeakView(original_boundary(view)))
    decisions = {}
    original_decide = weight_stub.WeightStub.decide

    def decide(self, stamp, view):
        decisions[stamp] = weakref.ref(view)
        return original_decide(self, stamp, view)

    refs = []

    class Probe(Immediate):
        capabilities = ("example-bars",)

        def on_order(self, order, context):
            assert decisions[context.data.as_of]() is context.data
            refs.append(weakref.ref(context.data))
            if fails:
                raise RuntimeError("probe failure")
            super().on_order(order, context)

    original_ordered = batch._ordered_weight_days
    checked = []

    def ordered(*args, **kwargs):
        generator = original_ordered(*args, **kwargs)
        try:
            while True:
                if refs and not checked:
                    gc.collect()
                    assert all(ref() is None for ref in refs)
                    checked.append(True)
                yield next(generator)
        except StopIteration:
            return
        finally:
            generator.close()
            if fails and refs:
                gc.collect()
                assert all(ref() is None for ref in refs)
                checked.append(True)

    monkeypatch.setattr(weight_stub.WeightStub, "decide", decide)
    monkeypatch.setattr(batch, "_ordered_weight_days", ordered)
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Probe()))
    if fails:
        with pytest.raises(BatchError, match="replay failed"):
            run(tmp_path, env(data))
        gc.collect()
        assert refs and all(ref() is None for ref in refs)
    else:
        run(tmp_path, env(data))
        assert checked
    assert bool(history_calls) is incremental


def test_immediate_batch_never_retains_decision_views(tmp_path, env, monkeypatch):
    import joseph_exec

    from joseph_mini.trading.day_engine import TradingDayEngine

    original_open = joseph_exec.open_execution
    original_plan = joseph_exec.Execution.plan
    original_set = TradingDayEngine.set_decision_views
    data_seen, mappings = [], []

    def plan(execution, order, *, data):
        data_seen.append(data)
        return original_plan(execution, order, data=data)

    def set_views(engine, views):
        mappings.append(dict(views))
        original_set(engine, views)

    monkeypatch.setattr(joseph_exec, "open_execution", original_open)
    monkeypatch.setattr(joseph_exec.Execution, "plan", plan)
    monkeypatch.setattr(TradingDayEngine, "set_decision_views", set_views)
    run(tmp_path, env(rows()))
    assert data_seen and all(data is None for data in data_seen)
    assert mappings and all(not mapping for mapping in mappings)


def test_batch_clears_decision_views_after_execution_failure(tmp_path, env, monkeypatch):
    import joseph_exec
    from joseph_exec_immediate import Immediate

    from joseph_mini.trading.day_engine import TradingDayEngine

    assigned = []

    class Failing(Immediate):
        capabilities = ("example-bars",)

        def on_order(self, order, context):
            assert context.data.rows("example-bars")
            raise RuntimeError("probe failure")

    original = TradingDayEngine.set_decision_views

    def track(engine, views):
        assigned.append(dict(views))
        original(engine, views)

    monkeypatch.setattr(
        joseph_exec, "open_execution", lambda name: joseph_exec.Execution(Failing())
    )
    monkeypatch.setattr(TradingDayEngine, "set_decision_views", track)
    with pytest.raises(BatchError, match="replay failed") as error:
        run(tmp_path, env(rows()))
    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "probe failure"
    assert assigned[0] and assigned[-1] == {}


def test_incremental_clock_rejects_claimed_but_missing_middle_session_before_deciding(
    tmp_path, env, monkeypatch
):
    from batch_fixture import FixtureProvider
    from joseph_dal import CoverageCell
    from weight_stub import WeightStub

    data = rows()
    last = "2025-01-06"
    for day in ("2025-01-04", "2025-01-05", last):
        data["trading-calendar"].append(
            {
                "day": day,
                "subject": None,
                "timestamp": local(day, "00:00"),
                "is_trading": day == last,
            }
        )
    for capability in ("example-bars", "future-bar-minute", "future-bar"):
        for row in list(data[capability]):
            if row["day"] == "2025-01-03":
                data[capability].append(
                    {
                        key: value.replace("2025-01-03", last) if isinstance(value, str) else value
                        for key, value in row.items()
                    }
                )
    data["example-bars"] = [
        row for row in data["example-bars"] if row["timestamp"] == shanghai(row["day"], "09:35")
    ]
    data["example-bars"].append(
        {
            "day": "2025-01-03",
            "subject": "IF",
            "symbol": "IF",
            "timestamp": shanghai("2025-01-03", "10:00"),
            "close": 3000.0,
            "known_at": shanghai("2025-01-03", "10:00"),
        }
    )
    for row in data["example-bars"]:
        row["known_at"] = row["timestamp"]

    original = FixtureProvider.iter_events
    observed = []

    def events(revision, capability):
        for cell, stamp, row in original(revision, capability):
            if capability != "example-bars" or row["timestamp"] != shanghai("2025-01-03", "09:35"):
                if capability == "example-bars" and row["timestamp"] == shanghai(
                    row["day"], "09:35"
                ):
                    observed.append(row["day"])
                yield cell, stamp, row

    def clock_request(self):
        return (
            {
                CoverageCell(self.clock, day, "IF"): {
                    datetime.fromisoformat(shanghai(day.isoformat(), "09:35"))
                }
                for day in self.sessions
            },
            {"close"},
        )

    calls = []
    monkeypatch.setattr(FixtureProvider, "iter_events", staticmethod(events))
    monkeypatch.setattr(WeightStub, "incremental_clock_request", clock_request, raising=False)
    monkeypatch.setattr(WeightStub, "decide", lambda *args: calls.append(args))
    config = load_config(env(data), start="2025-01-02", end=last)
    with pytest.raises(BatchError, match="incremental clock admission failed:"):
        run_batch(config, base_dir=tmp_path / "work", output=tmp_path / "out", date_source="cli")
    assert calls == []
    assert set(observed) == {"2025-01-02", "2025-01-06"}


def test_verify_clock_grid_false_skips_scan_and_records_skip_in_manifest(
    tmp_path, env, monkeypatch
):
    from joseph_dal import CoverageCell
    from joseph_dal import verify as dal_verify
    from weight_stub import WeightStub

    from joseph_mini import _clock_admission

    data = rows()
    last = "2025-01-06"
    for day in ("2025-01-04", "2025-01-05", last):
        data["trading-calendar"].append(
            {
                "day": day,
                "subject": None,
                "timestamp": local(day, "00:00"),
                "is_trading": day == last,
            }
        )
    for capability in ("example-bars", "future-bar-minute", "future-bar"):
        for row in list(data[capability]):
            if row["day"] == "2025-01-03":
                data[capability].append(
                    {
                        key: value.replace("2025-01-03", last) if isinstance(value, str) else value
                        for key, value in row.items()
                    }
                )
    data["example-bars"] = [
        row for row in data["example-bars"] if row["timestamp"] == shanghai(row["day"], "09:35")
    ]
    for row in data["example-bars"]:
        row["known_at"] = row["timestamp"]

    extra_stamp = []
    decisions = []

    def clock_request(self):
        return (
            {
                CoverageCell(self.clock, day, "IF"): {
                    datetime.fromisoformat(shanghai(day.isoformat(), "09:35")),
                    *(
                        {datetime.fromisoformat(shanghai(day.isoformat(), "09:40"))}
                        if extra_stamp
                        else set()
                    ),
                }
                for day in self.sessions
            },
            {"close"},
        )

    monkeypatch.setattr(WeightStub, "incremental_clock_request", clock_request, raising=False)
    monkeypatch.setattr(WeightStub, "decide", lambda *args: decisions.append(args[1]) or ())
    monkeypatch.setattr(dal_verify, "replay_verification_covers", lambda revisions: True)
    # Request an extra 09:40 grid clock with no published bar so strict scan fails
    # completeness while the ordinary bar stream still contains 09:35 rows.
    extra_stamp.append(True)
    strict_config = load_config(env(data), start="2025-01-02", end=last)
    assert strict_config.verify_clock_grid is True
    with pytest.raises(BatchError, match="clock grid is incomplete"):
        run_batch(
            strict_config,
            base_dir=tmp_path / "strict",
            output=tmp_path / "strict-out",
            date_source="cli",
        )

    path = env(data)
    yaml_config = yaml.safe_load(path.read_text())
    yaml_config["verify_clock_grid"] = False
    path.write_text(yaml.safe_dump(yaml_config))
    config = load_config(path, start="2025-01-02", end=last)
    assert config.verify_clock_grid is False
    scan_calls = []
    original_admit = _clock_admission._admit_incremental_clock

    def spy_admit(*args, **kwargs):
        scan_calls.append(args)
        return original_admit(*args, **kwargs)

    monkeypatch.setattr(_clock_admission, "_admit_incremental_clock", spy_admit)
    out = tmp_path / "out"
    run_batch(config, base_dir=tmp_path / "work", output=out, date_source="cli")
    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["clock_admission"] == "skipped"
    assert read_results(out).manifest["clock_admission"] == "skipped"
    assert scan_calls == []
    assert decisions

    extra_stamp.clear()
    strict_out = tmp_path / "strict-ok-out"
    run_batch(strict_config, base_dir=tmp_path / "strict-ok", output=strict_out, date_source="cli")
    strict_on_disk = json.loads((strict_out / "manifest.json").read_text(encoding="utf-8"))
    assert "clock_admission" not in strict_on_disk
    assert read_results(strict_out).manifest.get("clock_admission", "verified") == "verified"
    assert scan_calls


def test_duplicate_decision_view_keys_are_rejected(tmp_path, env, monkeypatch):
    import joseph_exec
    from joseph_exec_immediate import Immediate

    from joseph_mini import batch

    class Probe(Immediate):
        capabilities = ("example-bars",)

    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Probe()))
    from datetime import timedelta

    from joseph_mini.futures_inputs import FuturesInputs

    original = batch._ordered_weight_days
    original_local = FuturesInputs._local
    aliases = {}

    def local(self, stamp):
        return original_local(self, aliases.get(stamp, stamp))

    def ordered(*args, **kwargs):
        for value in original(*args, **kwargs):
            if isinstance(value, tuple) and value[1]:
                views = value[1]
                stamp = next(iter(views))
                alias = stamp + timedelta(seconds=1)
                aliases[alias] = stamp
                views[alias] = views[stamp]
            yield value

    monkeypatch.setattr(FuturesInputs, "_local", local)
    monkeypatch.setattr(batch, "_ordered_weight_days", ordered)
    with pytest.raises(BatchError, match="duplicate decision view"):
        run(tmp_path, env(rows()))


def test_registered_weight_paths_preserve_fixed_share_results(tmp_path, env):
    path = env(rows())
    data = yaml.safe_load(path.read_text())
    data["portfolios"][0]["klass"] = "EqualNotional"
    path.write_text(yaml.safe_dump(data))
    short = run(tmp_path, path, "short")
    data["portfolios"][0]["klass"] = "joseph_mini.portfolio.EqualNotionalAllocation"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="unknown futures allocation"):
        run(tmp_path, path, "removed")
    data["portfolios"][0]["klass"] = "EqualNotional"
    data["strategies"][0]["klass"] = "weight_stub.WeightStub"
    path.write_text(yaml.safe_dump(data))
    full = run(tmp_path, path, "full")
    assert full.manifest["instances"][0]["klass"] == "weight_stub.WeightStub"
    for key, table in short.instances["strategy-1"].tables.items():
        assert table.equals(full.instances["strategy-1"].tables[key])
    data["strategies"][0]["klass"] = "wrong_module.WeightStub"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(BatchError, match="unregistered strategy class"):
        run(tmp_path, path, "invalid")
