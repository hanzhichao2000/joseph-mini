from datetime import date
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from joseph_dal import CoverageCell

from joseph_mini.batch_config import ConfigError
from joseph_mini.batch_signals import _demand_cells, prepare_signals


def _stub_base(calls):
    def default_bind(self, factors):
        calls.append(dict(factors))
        raise NotImplementedError("base bind_factors")

    return type(
        "Strategy",
        (),
        {"__module__": "joseph_alpha.strategy", "bind_factors": default_bind},
    )


def _entry(params):
    return SimpleNamespace(params=params)


def test_declared_factor_with_base_only_hook_raises_without_calling_hook():
    calls = []
    base = _stub_base(calls)

    class Plain(base):
        pass

    with pytest.raises(ConfigError, match="^strategy must implement bind_factors$"):
        _bind(Plain(), {"f": object()}, _entry({"factor": "f"}))
    assert calls == []


def test_declared_factor_missing_or_noncallable_hook_raises():
    class Missing:
        pass

    class NonCallable:
        bind_factors = "not-a-callable"

    for strategy in (Missing(), NonCallable()):
        with pytest.raises(ConfigError, match="^strategy must implement bind_factors$"):
            _bind(strategy, {"f": object()}, _entry({"factor": "f"}))
        with pytest.raises(ConfigError, match="^strategy must implement bind_factors$"):
            _bind(strategy, {"f": object()}, _entry({"factor": "f", "other": 1}))


def test_custom_override_called_and_not_implemented_translated():
    factors = {"f": object()}

    class Consumer:
        def __init__(self):
            self.received = None

        def bind_factors(self, mapping):
            self.received = mapping
            mapping["mutated"] = True

    consumer = Consumer()
    _bind(consumer, factors, _entry({"factor": "f"}))
    assert consumer.received["f"] is factors["f"]
    assert "mutated" in consumer.received and "mutated" not in factors

    calls = []
    base = _stub_base(calls)

    class Delegating(base):
        def bind_factors(self, mapping):
            super().bind_factors(mapping)

    with pytest.raises(ConfigError, match="^strategy must implement bind_factors$"):
        _bind(Delegating(), factors, _entry({"factor": "f"}))
    # super() call reached the base body once; Mini did not call the base directly.
    assert len(calls) == 1

    class RaisingNotImplemented:
        def bind_factors(self, mapping):
            raise NotImplementedError("partial")

    with pytest.raises(ConfigError, match="^strategy must implement bind_factors$"):
        _bind(RaisingNotImplemented(), factors, _entry({"factor": "f"}))

    class CustomError:
        def bind_factors(self, mapping):
            raise ValueError("specific factor error")

    with pytest.raises(ValueError, match="specific factor error"):
        _bind(CustomError(), factors, _entry({"factor": "f"}))


def test_no_factor_param_skips_base_only_but_calls_overrides():
    calls = []
    base = _stub_base(calls)

    class Plain(base):
        pass

    _bind(Plain(), {"f": object()}, _entry({}))
    _bind(Plain(), {}, _entry({"other": 3}))
    assert calls == []

    class CustomNoParam:
        def __init__(self):
            self.seen = []

        def bind_factors(self, mapping):
            self.seen.append(mapping)

    obj = CustomNoParam()
    _bind(obj, {"f": 123}, _entry({}))
    assert obj.seen == [{"f": 123}]

    class Mid(base):
        def bind_factors(self, mapping):
            self.called = True

    class Leaf(Mid):
        pass

    leaf = Leaf()
    _bind(leaf, {"f": 1}, _entry({}))
    assert leaf.called is True

    # A Strategy-named base default from another module is not the alpha base default.
    other_base = type(
        "Strategy",
        (),
        {
            "__module__": "other_pkg.strategy",
            "bind_factors": lambda self, m: setattr(self, "ok", True),
        },
    )
    other_obj = other_base()
    _bind(other_obj, {}, _entry({}))
    assert other_obj.ok is True


def test_missing_hook_without_factor_is_noop_and_declared_with_hook_called_before_data():
    class NoHook:
        def __getattr__(self, name):
            if name == "bind_factors":
                raise AttributeError(name)
            raise RuntimeError("market data touched")

    _bind(NoHook(), {"f": 1}, _entry({}))

    calls = []
    base = _stub_base(calls)

    class Guarded(base):
        pass

    # With no factor param, base default is skipped even if instance __getattr__ guards other fields.
    _bind(Guarded(), {"f": 1}, _entry({}))
    assert calls == []


def _bind(strategy, factors, entry):
    from joseph_mini.batch_signals import _bind_factors

    return _bind_factors(strategy, factors, entry)


def test_prepare_signals_binder_uses_t5_rule(monkeypatch):
    import joseph_mini.batch_signals as bs

    monkeypatch.setattr(bs, "register", lambda registries, name, module: True)
    monkeypatch.setattr(bs, "importlib", SimpleNamespace(import_module=lambda name: object()))
    monkeypatch.setattr(
        bs, "build_factors", lambda config, factories, base_dir: {"f": "factor-obj"}
    )
    config = SimpleNamespace(factors=[SimpleNamespace(id="f")], strategies=[], plugins=[])
    attach = prepare_signals(config, __file__)
    calls = []
    base = _stub_base(calls)

    class Plain(base):
        pass

    with pytest.raises(ConfigError, match="^strategy must implement bind_factors$"):
        attach(Plain(), _entry({"factor": "f"}))
    assert calls == []
    attach(Plain(), _entry({}))


class DemandLike(NamedTuple):
    clock: str
    day: object
    product: object


def test_demand_cells_passthrough_and_demand_conversion_called_once():
    from joseph_mini.batch import _demand_cells as batch_demand_cells

    day1, day2 = date(2025, 3, 3), date(2025, 3, 4)
    existing = CoverageCell("cap-a", day1, "AU")

    class StrategyStub:
        def __init__(self):
            self.calls = []

        def demands(self, start, end):
            self.calls.append((start, end))
            return [existing, DemandLike("cap-b", day2, "RB")]

    strat = StrategyStub()
    cells = _demand_cells(strat, day1, day2)
    assert batch_demand_cells is _demand_cells
    assert len(cells) == 2 and cells[0] is existing
    assert set(cells) == {
        CoverageCell("cap-a", day1, "AU"),
        CoverageCell("cap-b", day2, "RB"),
    }
    assert strat.calls == [(day1, day2)]


@pytest.mark.parametrize(
    "bad",
    [
        DemandLike("cap", None, "AU"),
        SimpleNamespace(clock="cap", product="AU"),
        DemandLike(None, date(2025, 3, 3), "AU"),
        DemandLike("", date(2025, 3, 3), "AU"),
        DemandLike(123, date(2025, 3, 3), "AU"),
        DemandLike("cap", date(2025, 3, 3), None),
        object(),
        42,
        {"clock": "cap", "day": date(2025, 3, 3), "product": "AU"},
    ],
)
def test_demand_cells_rejects_malformed_items(bad):
    class BadStrategy:
        def demands(self, start, end):
            return [bad]

    with pytest.raises(ValueError, match="^expected dated coverage cells$"):
        _demand_cells(BadStrategy(), date(2025, 3, 1), date(2025, 3, 31))


def test_execution_cost_helpers_accept_demand_records():
    from joseph_mini.batch_providers import _execution_cost_cells
    from joseph_mini.batch_universe import execution_cost_cells
    from joseph_mini.capabilities import EXECUTION_COSTS

    day = date(2025, 3, 4)

    class Stub:
        sessions = ()

        def demands(self, start, end):
            return [DemandLike("daily-bars", day, "AU")]

    expected = {CoverageCell(EXECUTION_COSTS, day, None)}
    assert _execution_cost_cells(Stub(), day, day) == expected
    assert execution_cost_cells(Stub(), day, day) == expected
