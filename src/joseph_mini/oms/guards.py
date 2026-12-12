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
            for alias in node.names:
                if alias.name == "*":
                    names.append(module)
                else:
                    names.append(alias.name)
                    if module:
                        names.append(f"{module}.{alias.name}")
        elif (
            constants
            and isinstance(node, ast.Call)
            and (
                isinstance(node.func, ast.Name)
                and node.func.id in {"import_module", "__import__"}
                or isinstance(node.func, ast.Attribute)
                and node.func.attr in {"import_module", "__import__"}
            )
        ):
            for arg in (*node.args, *(keyword.value for keyword in node.keywords)):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    names.append(arg.value)
        elif (
            constants
            and isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value != "joseph_oms.owners"
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*", node.value)
        ):
            names.append(node.value)
    return names


def owner_package_import_violations(text: str, package: str = "joseph_mini.oms") -> list[str]:
    return [
        name
        for name in _names(text, package, constants=True)
        if name.startswith("joseph" + "_")
        and not any(
            name == allowed or name.startswith(allowed + ".")
            for allowed in ("joseph_api", "joseph_mini.oms")
        )
    ]


def owner_plugin_import_violations(text: str, package: str) -> list[str]:
    hosts = tuple("joseph" + "_" + suffix for suffix in ("exec", "trading_gw"))
    return [
        name
        for name in _names(text, package, constants=True)
        if name.split(".")[0] in hosts or name.startswith(tuple(host + "_" for host in hosts))
    ]
