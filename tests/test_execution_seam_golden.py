import json
from pathlib import Path

from execution_golden import capture


def test_execution_seam_golden(tmp_path, monkeypatch):
    fixture = Path(__file__).parent / "fixtures" / "execution_seam_golden.json"
    actual = capture(tmp_path, monkeypatch)
    assert actual == json.loads(fixture.read_text())
