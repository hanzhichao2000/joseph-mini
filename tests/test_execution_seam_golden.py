import json
from pathlib import Path

from execution_golden import capture, digest


def test_execution_seam_golden(tmp_path, monkeypatch):
    fixture = Path(__file__).parent / "fixtures" / "execution_seam_golden.json"
    actual = capture(tmp_path, monkeypatch)
    assert actual == json.loads(fixture.read_text())


def test_run_record_hash_ignores_attached_algorithm_owner_and_interpreter(tmp_path):
    def record(**changes):
        document = {
            "configuration": {
                "gateway": "NaiveBarGateway",
                "execution": "immediate",
                "order_owner": "mini-reference",
            },
            "versions": {"python": "3.13.18", "joseph-mini": "0.6.1"},
        }
        for key, value in changes.items():
            section, field = key.split(".")
            document[section][field] = value
        path = tmp_path / "run.json"
        path.write_text(json.dumps(document))
        return digest(tmp_path)["run.json"]

    baseline = record()
    assert record(**{"configuration.execution": "another"}) == baseline
    assert record(**{"configuration.order_owner": "another"}) == baseline
    assert record(**{"configuration.required_execution_features": ["split"]}) == baseline
    assert record(**{"versions.python": "3.12.16"}) == baseline
    assert record(**{"versions.joseph-mini": "0.6.2"}) != baseline
    assert record(**{"configuration.gateway": "another"}) != baseline


def test_run_record_version_list_is_not_extended():
    from joseph_mini.batch_results import _PACKAGES

    assert _PACKAGES == (
        "joseph-mini",
        "joseph-dal",
        "joseph-api",
        "joseph-alpha",
        "joseph-trading-gw",
        "joseph-trading-gw-bar",
        "pyarrow",
    )


def test_run_record_hash_keeps_futures_receipt_version(tmp_path):
    def record(version):
        path = tmp_path / "run.json"
        path.write_text(
            json.dumps(
                {
                    "strategies": [
                        {
                            "universe": [
                                {
                                    "rule": {"name": "%1", "version": version},
                                    "receipt": {"plugin_version": version},
                                }
                            ]
                        }
                    ]
                }
            )
        )
        return digest(tmp_path)["run.json"]

    assert record("0.1.0") != record("0.4.2")
