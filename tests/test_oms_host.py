import sys

import pytest

from joseph_mini.oms.host import OrderOwnerError, discover_order_owners, open_order_owner
from joseph_mini.oms.protocols import CheckedSessionPort, OrderOwner, PlanningPort


class FakePlanner:
    algo_id = "algo"
    features = ("single-physical",)
    owner_needs = ()

    def plan(self, order, *, trigger, at, state=None, remainder=None):
        pass


class IncompleteSession:
    def submit(self, command):
        pass

    def cancel(self, order_id):
        pass


class IncompletePlanner:
    algo_id = "algo"
    features = ()
    owner_needs = ()


class FakeSession:
    def submit(self, command):
        pass

    def cancel(self, order_id):
        pass

    def reports(self):
        return iter(())


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    dist = tmp_path / "fake_owner_plugin-0.0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: fake-owner-plugin\nVersion: 0.0.1\n"
    )
    (dist / "entry_points.txt").write_text("[joseph_oms.owners]\nfake = fake_owner_plugin:build\n")
    (tmp_path / "fake_owner_plugin.py").write_text("""class FakeOwner:
    owner_id = "fake"
    features = ("bar",)
    admitted_gateways = ("NaiveBarGateway",)
    def __init__(self, session, planner): self.session, self.planner = session, planner
    def submit_logical(self, *args, **kwargs): pass
    def submit_physical(self, *args, **kwargs): pass
    def cancel_order(self, *args, **kwargs): pass
    def step(self, *args, **kwargs): pass
    def snapshot(self): pass
    def logical_status(self, *args): pass
    def has_open_order(self, *args): pass
    def checkpoint(self): pass
    def restore(self, checkpoint): pass
def build(session, planner=None, **inputs): return FakeOwner(session, planner)
""")
    with monkeypatch.context() as patch:
        patch.syspath_prepend(str(tmp_path))
        sys.modules.pop("fake_owner_plugin", None)
        yield tmp_path
        sys.modules.pop("fake_owner_plugin", None)


def test_discover_and_open(plugin):
    session = FakeSession()
    assert {"fake", "mini-reference"} <= set(discover_order_owners())
    owner = open_order_owner("fake", session=session)
    assert isinstance(owner, OrderOwner)
    assert owner.session is session and owner.planner is None
    planner = FakePlanner()
    owner = open_order_owner("fake", session=session, planner=planner)
    assert owner.session is session and owner.planner is planner
    with pytest.raises(OrderOwnerError, match="unknown order owner.*fake"):
        open_order_owner("nope", session=session)


def test_duplicate(plugin):
    dist = plugin / "other-0.0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: other\nVersion: 0.0.1\n")
    (dist / "entry_points.txt").write_text("[joseph_oms.owners]\nfake = fake_owner_plugin:build\n")
    with pytest.raises(OrderOwnerError, match="duplicate"):
        discover_order_owners()


def test_invalid_ports(plugin):
    session = IncompleteSession()
    planner = IncompletePlanner()
    assert not isinstance(session, CheckedSessionPort)
    assert not isinstance(planner, PlanningPort)
    with pytest.raises(OrderOwnerError, match="CheckedSessionPort"):
        open_order_owner("fake", session=session)
    with pytest.raises(OrderOwnerError, match="PlanningPort"):
        open_order_owner("fake", session=FakeSession(), planner=planner)


@pytest.mark.parametrize(
    "attribute,value", [("features", ("nope",)), ("admitted_gateways", ("",)), ("step", None)]
)
def test_invalid_owner(plugin, monkeypatch, attribute, value):
    import fake_owner_plugin

    monkeypatch.setattr(fake_owner_plugin.FakeOwner, attribute, value)
    if attribute == "step":
        assert not isinstance(fake_owner_plugin.FakeOwner(FakeSession(), None), OrderOwner)
    with pytest.raises(OrderOwnerError, match="fake"):
        open_order_owner("fake", session=FakeSession())


def test_non_callable(plugin, monkeypatch):
    import fake_owner_plugin

    monkeypatch.setattr(fake_owner_plugin, "build", 3)
    with pytest.raises(OrderOwnerError, match="callable"):
        discover_order_owners()
