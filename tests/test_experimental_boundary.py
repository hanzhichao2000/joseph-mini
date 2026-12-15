import ast
from pathlib import Path


def test_other_modules_do_not_import_experimental():
    root = Path(__file__).resolve().parents[1] / "src" / "joseph_mini"
    for path in root.rglob("*.py"):
        if "experimental" in path.relative_to(root).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                assert all(
                    alias.name != "joseph_mini.experimental"
                    and not alias.name.startswith("joseph_mini.experimental.")
                    for alias in node.names
                ), path
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert module != "joseph_mini.experimental" and not module.startswith(
                    "joseph_mini.experimental."
                ), path
                if node.level == 0 and module == "joseph_mini":
                    assert all(alias.name != "experimental" for alias in node.names), path
                if node.level:
                    package = list(path.relative_to(root).parts[:-1])
                    package = package[: len(package) - node.level + 1]
                    resolved = ".".join(["joseph_mini", *package, module]).rstrip(".")
                    assert resolved != "joseph_mini.experimental" and not resolved.startswith(
                        "joseph_mini.experimental."
                    ), path
                    if resolved == "joseph_mini":
                        assert all(alias.name != "experimental" for alias in node.names), path
