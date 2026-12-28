from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from joseph_dal import CoverageCell
from joseph_dal.row_provider import RowFetchResult
from joseph_dal.row_registration import register_row_provider
from joseph_dal.schemas import default_registry
from test_batch_futures_v2 import BAR, sample_row, sample_spec, stamped

from joseph_mini.batch_admission import AdmissionState
from joseph_mini.batch_config import BatchConfig, DalConfig
from joseph_mini.batch_providers import BatchError
from joseph_mini.daily_futures import dynamic_execution_points

D = date(2022, 3, 7)
SYMBOL = "CFFEX.IF2502"
Z = ZoneInfo("Asia/Shanghai")


def registrations(calls, *, execution_hour=15):
    def key(row):
        return CoverageCell(BAR, date.fromisoformat(str(row["day"])), row["symbol"])

    def provider(name, hour):
        def fetch(cells):
            calls.append(name)
            out = []
            for cell in cells:
                row, _ = sample_row(BAR, cell.day, cell.symbol)
                t = datetime.combine(cell.day, datetime.min.time(), Z).replace(hour=hour)
                out.append(stamped(row, cell.day, cell.symbol, cell.symbol, t))
            return RowFetchResult(out)

        return register_row_provider(
            sample_spec(name, BAR, key, fetch), registry=default_registry(), transports=("file",)
        )

    return {"signal": provider("signal", 17), "execution": provider("execution", execution_hour)}


def dal(order=("signal", "execution"), roles=None):
    return DalConfig.model_validate(
        {
            "sources": {BAR: list(order), "execution-terms": ["terms"]},
            "future_bar_roles": roles or {"decision": "signal", "execution": "execution"},
        }
    )


@pytest.mark.parametrize("order", [("signal", "execution"), ("execution", "signal")])
def test_execution_role_is_explicit_and_order_independent(tmp_path, order):
    calls = []
    cfg = BatchConfig.model_construct(dal=dal(order))
    providers = registrations(calls)
    state = AdmissionState(
        config=cfg,
        providers=providers,
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        manifests={},
    )
    points = dynamic_execution_points(
        D,
        {SYMBOL},
        cfg,
        providers,
        state,
        tmp_path / "work",
        tmp_path / "cache",
        {},
        tmp_path,
        [],
        daily_close=True,
        contract_day=True,
    )
    assert calls == ["execution"]
    assert len(points) == 1
    assert points[0][0].astimezone(Z).hour == 15


@pytest.mark.parametrize(
    "sources,roles",
    [
        (["signal", "execution"], {"decision": "signal"}),
        (["signal", "execution"], {"decision": "signal", "execution": "signal"}),
        (["signal"], {"decision": "signal", "execution": "execution"}),
        (["signal", "execution", "other"], {"decision": "signal", "execution": "execution"}),
    ],
)
def test_missing_or_ambiguous_roles_fail(sources, roles):
    with pytest.raises(ValueError):
        DalConfig.model_validate(
            {"sources": {BAR: sources, "execution-terms": ["terms"]}, "future_bar_roles": roles}
        )


def test_role_source_does_not_fallback_on_missing_execution(tmp_path):
    calls = []
    cfg = BatchConfig.model_construct(dal=dal())
    providers = registrations(calls)
    providers.pop("execution")
    state = AdmissionState(
        config=cfg,
        providers=providers,
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        manifests={},
    )
    with pytest.raises(BatchError):
        dynamic_execution_points(
            D,
            {SYMBOL},
            cfg,
            providers,
            state,
            tmp_path / "work",
            tmp_path / "cache",
            {},
            tmp_path,
            [],
            daily_close=True,
            contract_day=True,
        )
    assert calls == []


def test_single_source_stays_unconfigured():
    cfg = DalConfig.model_validate({"sources": {BAR: ["signal"], "execution-terms": ["terms"]}})
    assert cfg.future_bar_roles is None


def test_dual_source_manifest_fails_closed():
    with pytest.raises(ValueError, match="role-bound manifests"):
        DalConfig.model_validate(
            {
                "sources": {BAR: ["signal", "execution"], "execution-terms": ["terms"]},
                "future_bar_roles": {"decision": "signal", "execution": "execution"},
                "manifest": {"path": "fixture.json", "sha256": "0" * 64},
            }
        )


def test_wrong_capability_does_not_fallback(tmp_path):
    calls = []
    cfg = BatchConfig.model_construct(dal=dal())
    providers = registrations(calls)

    def key(row):
        return CoverageCell("execution-terms", date.fromisoformat(str(row["day"])), None)

    def fetch(cells):
        calls.append("wrong-capability")
        return RowFetchResult([])

    providers["execution"] = register_row_provider(
        sample_spec("execution", "execution-terms", key, fetch),
        registry=default_registry(),
        transports=("file",),
    )
    state = AdmissionState(
        config=cfg,
        providers=providers,
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        manifests={},
    )
    with pytest.raises(BatchError):
        dynamic_execution_points(
            D,
            {SYMBOL},
            cfg,
            providers,
            state,
            tmp_path / "work",
            tmp_path / "cache",
            {},
            tmp_path,
            [],
            daily_close=True,
            contract_day=True,
        )
    assert calls == []


def test_daily_futures_gate_preserves_minute_rejection():
    from types import SimpleNamespace

    from joseph_mini.batch_futures_v2 import validate_strategy
    from joseph_mini.futures_host import FuturesHost

    host = object.__new__(FuturesHost)
    host.primary_instrument = "CFFEX.IF%1"
    host.additional_instruments = ()
    config = SimpleNamespace(
        dal=SimpleNamespace(sources={"execution-terms": ["terms"]}),
        trading_gateway=SimpleNamespace(params={"bar_class": "daily"}),
    )
    validate_strategy(config, host, SimpleNamespace(clock="future-bar"), "next_close")
    with pytest.raises(BatchError, match="daily next_close requires"):
        validate_strategy(config, host, SimpleNamespace(clock="future-bar-minute"), "next_close")


def test_execution_role_rejects_late_physical_bar(tmp_path):
    calls = []
    cfg = BatchConfig.model_construct(dal=dal())
    providers = registrations(calls, execution_hour=17)
    state = AdmissionState(
        config=cfg,
        providers=providers,
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        manifests={},
    )
    with pytest.raises(BatchError, match="daily bar unavailable at close"):
        dynamic_execution_points(
            D,
            {SYMBOL},
            cfg,
            providers,
            state,
            tmp_path / "work",
            tmp_path / "cache",
            {},
            tmp_path,
            [],
            daily_close=True,
            contract_day=True,
        )


@pytest.mark.parametrize("extra", [(), ("CFFEX.IF%1",)])
def test_fixed_host_cannot_use_decision_source_as_execution(extra):
    from types import SimpleNamespace

    from joseph_mini.batch_futures_v2 import validate_strategy
    from joseph_mini.futures_host import FuturesHost

    host = object.__new__(FuturesHost)
    host.primary_instrument = SYMBOL
    host.additional_instruments = extra
    cfg = SimpleNamespace(
        dal=dal(),
        trading_gateway=SimpleNamespace(params={"bar_class": "daily"}),
    )
    with pytest.raises(BatchError, match="requires a selector"):
        validate_strategy(cfg, host, SimpleNamespace(clock=BAR), "next_close")
