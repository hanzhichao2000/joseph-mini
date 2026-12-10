import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def check_execution_imports(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value]
        else:
            continue
        assert not any(name.startswith("joseph_exec_") for name in names), path


def test_no_execution_plugin_imports():
    for path in (ROOT / "src" / "joseph_mini").rglob("*.py"):
        check_execution_imports(path)


@pytest.mark.parametrize("source", ["import joseph_exec_plugin\n", 'name = "joseph_exec_plugin"\n'])
def test_guard_detects_plugin_references(tmp_path, source):
    path = tmp_path / "mutant.py"
    path.write_text(source)
    with pytest.raises(AssertionError):
        check_execution_imports(path)
