from pathlib import Path

import pytest

from joseph_mini.oms.guards import owner_package_import_violations, owner_plugin_import_violations


@pytest.mark.parametrize(
    "source",
    [
        "import joseph_mini",
        "from joseph_mini import batch",
        "from joseph_mini import *",
        'importlib.import_module("joseph_oms.owners")',
        '__import__("joseph_oms.owners")',
        'builtins.__import__("joseph_oms.owners")',
        "from joseph_mini.trading import oms",
        "from ..trading import oms",
        "from .. import batch",
        "from joseph_dal import x",
        "import joseph_exec",
        "import joseph_trading_gw",
        "import joseph_oms_example",
        "from . import joseph_oms_example",
        "from joseph_oms_example.plugin import build",
        'x = "joseph_oms_example"',
        'x = "joseph_oms_example.plugin"',
        "from joseph_api import joseph_dal",
        "from .nested import joseph_oms_example",
    ],
)
def test_forbidden_owner_imports(source):
    assert owner_package_import_violations(source)


@pytest.mark.parametrize(
    "source",
    [
        "import joseph_exec_immediate",
        "from joseph_trading_gw_bar import BarGateway",
        "import joseph_exec",
        "import joseph_trading_gw",
        "from . import joseph_exec_immediate",
        "from joseph_api import joseph_trading_gw_bar",
        'importlib.import_module("joseph_exec_immediate")',
        'importlib.import_module("joseph_trading_gw_bar")',
        '__import__("joseph_exec_plugin")',
        'importlib.import_module("joseph_exec")',
        'importlib.import_module("joseph_trading_gw")',
        'x = "joseph_exec_immediate.algo"',
        'x = "joseph_trading_gw_bar.fill_synthesis"',
    ],
)
def test_forbidden_plugin_imports(source):
    assert owner_plugin_import_violations(source, "joseph_oms_test")


@pytest.mark.parametrize(
    "source",
    [
        "from joseph_api.execution import OrderCommand",
        "from joseph_mini import oms",
        'GROUP = "joseph_oms.owners"',
        "from joseph_mini.oms.protocols import OrderOwner",
        "from .protocols import OrderOwner",
        'x = "hello"',
    ],
)
def test_allowed_imports(source):
    assert not owner_package_import_violations(source)


def test_boundary():
    root = Path(__file__).resolve().parents[1] / "src" / "joseph_mini" / "oms"
    for path in root.rglob("*.py"):
        package = ".".join(("joseph_mini", "oms", *path.relative_to(root).parent.parts))
        assert not owner_package_import_violations(path.read_text(), package), path


@pytest.mark.parametrize(
    "source",
    [
        'x = "NaiveBarGateway"',
        'x = "immediate"',
        'x = "joseph_oms.owners"',
        "from joseph_api.execution import OrderCommand",
    ],
)
def test_allowed_plugin_imports(source):
    assert not owner_plugin_import_violations(source, "joseph_oms_test")
