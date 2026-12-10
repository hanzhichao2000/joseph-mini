import json
import os
from pathlib import Path

from execution_golden import capture


def test_execution_seam_golden(tmp_path, monkeypatch):
    fixture = Path(__file__).parent / "fixtures" / "execution_seam_golden.json"
    actual = capture(tmp_path, monkeypatch)
    if os.environ.get("JOSEPH_UPDATE_GOLDEN") == "1":
        fixture.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
    else:
        assert actual == json.loads(fixture.read_text())
