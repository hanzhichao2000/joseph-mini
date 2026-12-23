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


PURE_MODULES = (
    "signal_evaluation.py",
    "factor_evaluation.py",
    "strategy_evaluation.py",
)


def _scoped_imports(tree):
    found = []

    def walk(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append((node, scope))
        for child in ast.iter_child_nodes(node):
            walk(child, scope)

    walk(tree, ())
    return found


def _is_pandas_import(node):
    if isinstance(node, ast.Import):
        return any(
            alias.name == "pandas" or alias.name.startswith("pandas.") for alias in node.names
        )
    return (
        node.level == 0
        and bool(node.module)
        and (node.module == "pandas" or node.module.startswith("pandas."))
    )


def test_new_pure_modules_import_hygiene():
    root = Path(__file__).resolve().parents[1] / "src" / "joseph_mini" / "experimental"
    lazy_allowed = 0
    for name in PURE_MODULES:
        path = root / name
        tree = ast.parse(path.read_text(), filename=str(path))
        for node, scope in _scoped_imports(tree):
            assert not _is_pandas_import(node), f"pandas import in {name}"
            targets = []
            if isinstance(node, ast.Import):
                targets = [(alias.name, "") for alias in node.names]
            elif node.level == 0 and node.module and node.module != "__future__":
                targets = [(node.module, alias.name) for alias in node.names]
            for module, imported_name in targets:
                if module != "joseph_mini" and not module.startswith("joseph_mini."):
                    continue
                is_experimental = (
                    module == "joseph_mini.experimental"
                    or module.startswith("joseph_mini.experimental.")
                    or (module == "joseph_mini" and imported_name == "experimental")
                )
                if is_experimental:
                    continue
                allowed = (
                    name == "strategy_evaluation.py"
                    and scope == ("evaluate_batch_result",)
                    and isinstance(node, ast.ImportFrom)
                    and node.level == 0
                    and node.module == "joseph_mini.batch_results"
                    and [a.name for a in node.names] == ["read_results"]
                )
                assert allowed, f"forbidden joseph_mini import in {name}: {module}"
                lazy_allowed += 1
    assert lazy_allowed == 1


def test_performance_published_batch_import_is_type_checking_only():
    path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "joseph_mini"
        / "experimental"
        / "performance.py"
    )
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        assert not (
            isinstance(node, ast.ImportFrom) and node.module == "joseph_mini.batch_results"
        ), "PublishedBatch must be imported only under TYPE_CHECKING"
