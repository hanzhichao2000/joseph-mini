from importlib.metadata import PackageNotFoundError, distribution

import pytest
from joseph_dal.futures_universe import FuturesUniverseFilter
from joseph_dal.universe_filter import activate_filters


def test_futures_uses_builtin_dal_without_retired_distribution():
    with pytest.raises(PackageNotFoundError):
        distribution("joseph-dal-universe-futures")

    assert type(activate_filters(["futures"])["futures"]) is FuturesUniverseFilter
