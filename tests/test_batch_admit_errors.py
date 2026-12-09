import json
from datetime import date

import pytest
from joseph_dal.coverage import CoverageCell
from joseph_dal.preflight import GapError

from joseph_mini import batch
from joseph_mini.batch import BatchError
from joseph_mini.batch_config import load_config


def _config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "plugins": ["example_plugin"],
                "start": "2025-01-02",
                "end": "2025-01-03",
                "portfolio": {
                    "accounts": [{"initial_capital": 200000, "kind": "virtual"}],
                    "allocation": "equal_notional",
                },
                "strategies": [{"klass": "Example", "params": {"quantity": 2}}],
                "dal": {"sources": {"bars": ["example"]}},
            }
        )
    )
    return load_config(path)


def _admit(config, tmp_path):
    return batch._admit(
        config,
        "bars",
        [CoverageCell("bars", date(2025, 1, 2), "X")],
        {},
        work_dir=tmp_path,
        cache=None,
        manifests={},
    )


def test_data_access_error_names_the_underlying_cause(tmp_path, monkeypatch):
    dal_error = type("DalValueError", (ValueError,), {"__module__": "joseph_dal.preflight"})

    def conflict(*args, **kwargs):
        raise dal_error("cache overlap conflict: a-old z-new")

    monkeypatch.setattr(batch, "select_preflight", conflict)
    with pytest.raises(
        BatchError, match=r"data access failed for bars: .*cache overlap conflict: a-old z-new"
    ):
        _admit(_config(tmp_path), tmp_path)


@pytest.mark.parametrize(
    ("error", "name", "secret"),
    [
        (
            OSError("[Errno 2] No such file or directory: /secret/path/receipt.json"),
            "OSError",
            "/secret/path",
        ),
        (RuntimeError("token=SENTINEL"), "RuntimeError", "SENTINEL"),
    ],
)
def test_untrusted_exception_text_is_hidden(tmp_path, monkeypatch, error, name, secret):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(batch, "select_preflight", fail)
    with pytest.raises(BatchError) as caught:
        _admit(_config(tmp_path), tmp_path)
    assert name in str(caught.value)
    assert secret not in str(caught.value)
    assert "receipt.json" not in str(caught.value)
    assert caught.value.__cause__ is error


def test_gap_error_keeps_the_coverage_summary(tmp_path, monkeypatch):
    def gap(*args, **kwargs):
        raise GapError(frozenset({CoverageCell("bars", date(2025, 1, 2), "X")}))

    monkeypatch.setattr(batch, "select_preflight", gap)
    with pytest.raises(
        BatchError, match=r"insufficient coverage for bars: 1 missing cells on 2025-01-02"
    ):
        _admit(_config(tmp_path), tmp_path)
