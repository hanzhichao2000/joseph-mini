import pytest
from test_batch_weights import env_builder, rows

from joseph_mini.batch import BatchError, run_batch
from joseph_mini.batch_config import load_config


def test_unadmitted_execution_capability_stops_before_market_data(tmp_path, monkeypatch):
    import joseph_exec

    from joseph_mini import batch

    class Algo:
        algo_id = "sample"
        capabilities = ("missing-bars",)

    execution = joseph_exec.Execution(Algo())
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: execution)
    accessed = []
    original = batch._admit

    def admit(config, capability, *args, **kwargs):
        accessed.append(capability)
        return original(config, capability, *args, **kwargs)

    monkeypatch.setattr(batch, "_admit", admit)
    path = env_builder(tmp_path, monkeypatch)(rows())
    import batch_fixture

    provider_calls = []
    acquire = batch_fixture.FixtureProvider.acquire

    def acquire_spy(provider, cells, *, target_dir):
        provider_calls.extend(cell.capability_id for cell in cells)
        return acquire(provider, cells, target_dir=target_dir)

    monkeypatch.setattr(batch_fixture.FixtureProvider, "acquire", acquire_spy)
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    with pytest.raises(BatchError, match="sample.*missing-bars.*WeightStub"):
        run_batch(config, base_dir=tmp_path / "work", output=tmp_path / "out")
    assert accessed == ["trading_calendar"]
    assert provider_calls and set(provider_calls) == {"trading_calendar"}
