import ast
from pathlib import Path

import pytest


def _is_type_only_policy_import(tree, node):
    if (
        not isinstance(node, ast.ImportFrom)
        or node.level
        or node.module != "joseph_mini.experimental.hard_risk"
        or [alias.name for alias in node.names] != ["HardRiskPolicy"]
    ):
        return False
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    child = node
    while child in parents:
        parent = parents[child]
        if (
            isinstance(parent, ast.If)
            and isinstance(parent.test, ast.Name)
            and parent.test.id == "TYPE_CHECKING"
            and child in parent.body
        ):
            return True
        child = parent
    return False


def _check_experimental_boundary(path, root):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if _is_type_only_policy_import(tree, node):
            continue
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


def test_other_modules_do_not_import_experimental():
    root = Path(__file__).resolve().parents[1] / "src" / "joseph_mini"
    for path in root.rglob("*.py"):
        if "experimental" not in path.relative_to(root).parts:
            _check_experimental_boundary(path, root)


def test_boundary_allows_only_the_deferred_policy_protocol(tmp_path):
    root = tmp_path / "joseph_mini"
    path = root / "trading" / "reference_owner.py"
    path.parent.mkdir(parents=True)
    path.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from joseph_mini.experimental.hard_risk import HardRiskPolicy\n"
    )
    _check_experimental_boundary(path, root)

    for imported in ("HardRiskPolicy", "DefaultHardRiskPolicy"):
        path.write_text(
            "from typing import TYPE_CHECKING\n"
            + (
                f"from joseph_mini.experimental.hard_risk import {imported}\n"
                if imported == "HardRiskPolicy"
                else "if TYPE_CHECKING:\n"
                f"    from joseph_mini.experimental.hard_risk import {imported}\n"
            )
        )
        with pytest.raises(AssertionError):
            _check_experimental_boundary(path, root)
