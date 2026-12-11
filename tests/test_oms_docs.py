import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from joseph_mini.oms import load_vector_suite, verify_vector_digests

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "joseph_mini" / "oms"
README = PACKAGE / "README.md"
CONTRACT = PACKAGE / "order-owner-protocol.md"


def test_readme_examples(tmp_path: Path) -> None:
    blocks = re.findall(
        r"^```(python|sh)\n(.*?)^```\s*$", README.read_text(), re.MULTILINE | re.DOTALL
    )
    assert {language for language, _ in blocks} == {"python", "sh"}
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    env.pop("PYTHONPATH", None)
    for language, block in blocks:
        command = [sys.executable, "-c", block] if language == "python" else ["sh", "-c", block]
        result = subprocess.run(
            command, cwd=tmp_path, env=env, capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip()
        assert (
            "compatible" in result.stdout if language == "python" else "verified" in result.stdout
        )


def test_contract_contents() -> None:
    text = CONTRACT.read_text()
    assert len(text.splitlines()) <= 200
    for term in (
        "LogicalOrder",
        "PhysicalOrder",
        "OrderOwner",
        "PlanningPort",
        "CheckedSessionPort",
        "joseph_oms.owners",
        "288,000",
        "720,000",
        "432,000",
        "1,152,000",
        "deadline-cancel",
        "gap-fill",
        "stepping",
        "baseline.json",
        "extensions.json",
    ):
        assert term in text
    assert "available-to-close" in text.lower()
    rows = re.findall(
        r"^\|\s*`?([a-zA-Z0-9_]+)`?\s*\|\s*`?([0-9a-f]{64})`?\s*\|\s*$", text, re.MULTILINE
    )
    documented = dict(rows)
    assert len(documented) == len(rows), "duplicate case names"
    expected = {}
    for name in ("baseline", "extensions"):
        suite = load_vector_suite(name)
        verify_vector_digests(suite)
        expected.update(suite["digests"])
    assert documented == expected


@pytest.mark.parametrize("path", [README, CONTRACT])
def test_public_boundary(path: Path) -> None:
    text = path.read_text()
    markers = (ROOT / "keywords" / "public-boundary.txt").read_text().splitlines()
    for marker in markers:
        if marker and not marker.startswith("#"):
            assert marker not in text
