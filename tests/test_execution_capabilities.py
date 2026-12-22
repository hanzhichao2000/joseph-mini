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
        features = ("single-physical",)
        owner_needs = ()

    execution = joseph_exec.Execution(Algo())
    calls = []
    original_open = joseph_exec.open_execution

    def factory(_):
        calls.append(True)
        if len(calls) == 1:
            return execution
        return original_open("immediate")

    monkeypatch.setattr(joseph_exec, "open_execution", factory)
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
    assert accessed == ["trading-calendar"]
    assert provider_calls and set(provider_calls) == {"trading-calendar"}
    assert len(calls) == 1


def test_replay_uses_the_execution_instance_checked_for_capabilities(tmp_path, monkeypatch):
    import joseph_exec
    from joseph_exec_immediate import Immediate

    seen = []
    created = []

    class Checked(Immediate):
        capabilities = ("example-bars",)

        def on_order(self, order, context):
            seen.append(context.data)
            super().on_order(order, context)

    def factory(_):
        algorithm = Checked() if not created else Immediate()
        created.append(algorithm)
        return joseph_exec.Execution(algorithm)

    monkeypatch.setattr(joseph_exec, "open_execution", factory)
    path = env_builder(tmp_path, monkeypatch)(rows())
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    run_batch(config, base_dir=tmp_path / "work", output=tmp_path / "out")
    assert len(created) == 1
    assert seen and all(view is not None for view in seen)


def test_later_unadmitted_strategy_prevents_all_market_acquisition(tmp_path, monkeypatch):
    import joseph_exec
    import yaml
    from joseph_exec_immediate import Immediate

    from joseph_mini import batch

    class Missing(Immediate):
        algo_id = "missing"
        capabilities = ("missing-bars",)

    created = []

    def factory(_):
        algo = Immediate() if not created else Missing()
        created.append(algo)
        return joseph_exec.Execution(algo)

    monkeypatch.setattr(joseph_exec, "open_execution", factory)
    path = env_builder(tmp_path, monkeypatch)(rows())
    data = yaml.safe_load(path.read_text())
    data["strategies"].append(dict(data["strategies"][0], id="strategy-2"))
    path.write_text(yaml.safe_dump(data))
    admissions = []
    original = batch._admit

    def admit(config, capability, *args, **kwargs):
        admissions.append(capability)
        return original(config, capability, *args, **kwargs)

    monkeypatch.setattr(batch, "_admit", admit)
    import batch_fixture

    acquisitions = []
    acquire = batch_fixture.FixtureProvider.acquire

    def acquire_spy(provider, cells, *, target_dir):
        acquisitions.extend(cell.capability_id for cell in cells)
        return acquire(provider, cells, target_dir=target_dir)

    monkeypatch.setattr(batch_fixture.FixtureProvider, "acquire", acquire_spy)
    config = load_config(path, start="2025-01-02", end="2025-01-03")
    with pytest.raises(BatchError, match="missing.*missing-bars.*WeightStub"):
        run_batch(config, base_dir=tmp_path / "work", output=tmp_path / "out")
    assert len(created) == 2
    assert admissions == ["trading-calendar", "trading-calendar"]
    assert acquisitions and set(acquisitions) == {"trading-calendar"}
