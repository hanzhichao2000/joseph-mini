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
                "portfolios": [{"id": "equal", "klass": "EqualNotional"}],
                "accounts": [{"id": "main", "initial_capital": 200000}],
                "strategies": [
                    {
                        "id": "strategy-1",
                        "portfolio": "equal",
                        "accounts": ["main"],
                        "klass": "Example",
                        "params": {"quantity": 2},
                    }
                ],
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


def test_data_access_error_names_a_designed_dal_diagnostic(tmp_path, monkeypatch):
    # A real DAL ValueError raised inside joseph_dal (builtins class, DAL frame):
    # its message is designed for the command boundary and must reach the CLI.
    from joseph_dal.coverage import Coverage, coverage_gaps

    def conflict(*args, **kwargs):
        coverage_gaps(
            {CoverageCell("bars", date(2025, 1, 2), "X")},
            [Coverage("other", "1", frozenset(), True)],
            source="src",
            schema_version="1",
        )

    monkeypatch.setattr(batch, "select_preflight", conflict)
    with pytest.raises(
        BatchError, match=r"data access failed for bars: .*coverage source or schema mismatch"
    ):
        _admit(_config(tmp_path), tmp_path)


def test_builtin_value_error_outside_the_dal_layer_is_reduced_to_its_type(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("SENTINEL raised in test code, not a DAL diagnostic")

    monkeypatch.setattr(batch, "select_preflight", fail)
    with pytest.raises(BatchError) as caught:
        _admit(_config(tmp_path), tmp_path)
    assert "ValueError" in str(caught.value)
    assert "SENTINEL" not in str(caught.value)


def test_first_party_dal_exception_messages_are_shown_as_designed(tmp_path, monkeypatch):
    # DAL wraps filesystem errors into its own RevisionVerificationError whose
    # message names the local file; that is the user's own path and is shown.
    from pathlib import Path

    from joseph_dal.verify import admit_receipt_file

    def fail(*args, **kwargs):
        admit_receipt_file(Path(tmp_path / "missing-root"), "receipt.json")

    monkeypatch.setattr(batch, "select_preflight", fail)
    with pytest.raises(BatchError) as caught:
        _admit(_config(tmp_path), tmp_path)
    assert "cannot open revision receipt" in str(caught.value)
    assert str(tmp_path) in str(caught.value)


@pytest.mark.parametrize(
    ("error", "name", "secret"),
    [
        (RuntimeError("token=SENTINEL"), "RuntimeError", "SENTINEL"),
        (
            OSError("[Errno 2] No such file or directory: /secret/path/receipt.json"),
            "OSError",
            "/secret/path",
        ),
    ],
)
def test_exception_text_outside_the_dal_layer_is_hidden(tmp_path, monkeypatch, error, name, secret):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(batch, "select_preflight", fail)
    with pytest.raises(BatchError) as caught:
        _admit(_config(tmp_path), tmp_path)
    assert name in str(caught.value)
    assert secret not in str(caught.value)
    assert caught.value.__cause__ is error


def test_gap_error_keeps_the_coverage_summary(tmp_path, monkeypatch):
    def gap(*args, **kwargs):
        raise GapError(frozenset({CoverageCell("bars", date(2025, 1, 2), "X")}))

    monkeypatch.setattr(batch, "select_preflight", gap)
    with pytest.raises(
        BatchError, match=r"insufficient coverage for bars: 1 missing cells on 2025-01-02"
    ):
        _admit(_config(tmp_path), tmp_path)
