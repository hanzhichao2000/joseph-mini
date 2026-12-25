import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
SECTION = "## Order owner contract\n"


def oms_section() -> str:
    text = README.read_text()
    assert text.count(SECTION) == 1
    body = text.split(SECTION, 1)[1]
    return re.split(r"^## ", body, maxsplit=1, flags=re.MULTILINE)[0]


def test_readme_examples(tmp_path: Path) -> None:
    blocks = re.findall(r"^```(python|sh)\n(.*?)^```\s*$", oms_section(), re.MULTILINE | re.DOTALL)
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


def test_public_boundary() -> None:
    text = README.read_text()
    markers = (ROOT / "keywords" / "public-boundary.txt").read_text().splitlines()
    for marker in markers:
        if marker and not marker.startswith("#"):
            assert marker not in text
