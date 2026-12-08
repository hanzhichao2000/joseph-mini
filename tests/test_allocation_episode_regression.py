from test_batch_universe_wiring import (
    _activate_selector_fixture,
    _selector_config,
    _selector_data_with_null_on,
)
from test_batch_weights import env_builder, run


def test_roll_closes_then_opens_without_releasing_episode(tmp_path, monkeypatch):
    build = env_builder(tmp_path, monkeypatch)
    _activate_selector_fixture(monkeypatch)
    data = _selector_data_with_null_on(None)
    for row in data["contract-observation"]:
        if row["day"] == "2025-01-02":
            row["open_interest"]["value"] = 3000 if row["symbol"].endswith("2503") else 1000
    config = _selector_config(build, data)
    result = run(tmp_path, config)
    fills = result.instances["strategy-1"].tables["fills"].to_pylist()
    day_fills = [row for row in fills if row["trading_date"].isoformat() == "2025-01-03"]
    assert [(row["symbol"], row["offset"]) for row in day_fills][:2] == [
        ("CFFEX.IF2502", "CLOSE"),
        ("CFFEX.IF2503", "OPEN"),
    ]
    allocations = result.instances["strategy-1"].tables["allocations"].to_pylist()
    assert (
        next(row for row in allocations if row["decision_id"] == "2025-01-03#0")["share"]
        == 3_000_000
    )
