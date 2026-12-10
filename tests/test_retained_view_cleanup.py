import gc
import weakref

import joseph_exec
import pytest
from joseph_exec_immediate import Immediate
from test_batch_weights import env_builder, rows, run

from joseph_mini import batch
from joseph_mini.batch import BatchError
from joseph_mini.trading.day_engine import TradingDayEngine


def test_retained_exception_releases_host_views_but_traceback_retains_context(
    tmp_path, monkeypatch
):
    """A retained algorithm traceback owns its context until the error itself is released."""

    class WeakView:
        def __init__(self, view):
            self.view = view

        def __getattr__(self, name):
            return getattr(self.view, name)

    original_view = batch._ParsedWindow.view_at
    monkeypatch.setattr(
        batch._ParsedWindow, "view_at", lambda *a, **k: WeakView(original_view(*a, **k))
    )
    refs = []
    engines = []
    day_maps = []
    translated_maps = []
    original_set = TradingDayEngine.set_decision_views
    original_ordered = batch._ordered_weight_days

    def set_views(engine, views):
        if not engines:
            engines.append(engine)
        if views:
            translated_maps.append(views)
        original_set(engine, views)

    def ordered(*args, **kwargs):
        generator = original_ordered(*args, **kwargs)
        try:
            for value in generator:
                if isinstance(value, tuple):
                    day_maps.append(value[1])
                yield value
        finally:
            generator.close()

    class Failing(Immediate):
        capabilities = ("example-bars",)

        def on_order(self, order, context):
            refs.append(weakref.ref(context.data))
            raise RuntimeError("retained probe failure")

    monkeypatch.setattr(TradingDayEngine, "set_decision_views", set_views)
    monkeypatch.setattr(batch, "_ordered_weight_days", ordered)
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Failing()))
    try:
        run(tmp_path, env_builder(tmp_path, monkeypatch)(rows()))
    except BatchError as caught:
        error = caught
    else:
        pytest.fail("expected BatchError")
    assert isinstance(error.__cause__, RuntimeError)
    assert error.__traceback__ is not None and error.__cause__.__traceback__ is not None
    assert engines and engines[0]._decision_views == {}
    assert day_maps and all(not mapping for mapping in day_maps)
    assert translated_maps and all(not mapping for mapping in translated_maps)
    assert refs and refs[0]() is not None
    del error
    gc.collect()
    assert refs[0]() is None


def test_install_failure_clears_all_view_mappings(tmp_path, monkeypatch):
    engines, translated, day_maps = [], [], []
    original_set = TradingDayEngine.set_decision_views
    original_ordered = batch._ordered_weight_days

    def set_views(engine, views):
        if not engines:
            engines.append(engine)
        original_set(engine, views)
        if views:
            translated.append(views)
            raise RuntimeError("installation failure")

    def ordered(*args, **kwargs):
        generator = original_ordered(*args, **kwargs)
        try:
            for value in generator:
                if isinstance(value, tuple):
                    day_maps.append(value[1])
                yield value
        finally:
            generator.close()

    class Probe(Immediate):
        capabilities = ("example-bars",)

    monkeypatch.setattr(TradingDayEngine, "set_decision_views", set_views)
    monkeypatch.setattr(batch, "_ordered_weight_days", ordered)
    monkeypatch.setattr(joseph_exec, "open_execution", lambda _: joseph_exec.Execution(Probe()))
    with pytest.raises(BatchError, match="replay failed"):
        run(tmp_path, env_builder(tmp_path, monkeypatch)(rows()))
    assert engines and engines[0]._decision_views == {}
    assert translated and all(not mapping for mapping in translated)
    assert day_maps and all(not mapping for mapping in day_maps)
