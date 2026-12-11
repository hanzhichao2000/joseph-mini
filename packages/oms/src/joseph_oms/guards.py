import ast
import importlib.util
import re


def _names(text: str, package: str, *, constants: bool) -> list[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = importlib.util.resolve_name("." * node.level + module, package)
            if module:
                names.append(module)
            for alias in node.names:
                names.extend((alias.name, f"{module}.{alias.name}"))
        elif (
            constants
            and isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*", node.value)
        ):
            names.append(node.value)
    return names


def owner_package_import_violations(text: str, package: str = "joseph_oms") -> list[str]:
    return [
        name
        for name in _names(text, package, constants=True)
        if name.startswith("joseph" + "_")
        and name.split(".")[0] not in {"joseph_oms", "joseph_api"}
    ]


def owner_plugin_import_violations(text: str, package: str) -> list[str]:
    hosts = tuple("joseph" + "_" + suffix for suffix in ("exec", "trading_gw"))
    return [
        name
        for name in _names(text, package, constants=False)
        if name.split(".")[0] in hosts or name.startswith(tuple(host + "_" for host in hosts))
    ]
