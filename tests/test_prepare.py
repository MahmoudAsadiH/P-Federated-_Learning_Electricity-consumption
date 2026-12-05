import numpy as np
import pandas as pd

from conftest import EMPTY_HOUSE, PER_TYPE
from fedload.data.grid import year_grid
from fedload.data.prepare import prepare
from fedload.data.store import household_path, read_household, read_overview


def test_overview_lists_the_chosen_households(prepared):
    config, overview = prepared
    assert len(overview) == 8 * 4
    assert overview["household_id"].is_unique
    counts = overview.groupby("role").size()
    assert counts.to_dict() == {"federation": 16, "new": 8, "development": 8}
    assert (overview.groupby("type").size() == 4).all()
    on_disk = read_overview(config.processed_dir)
    assert on_disk["household_id"].tolist() == overview["household_id"].tolist()
    assert on_disk["role"].tolist() == overview["role"].tolist()
    assert len(read_overview(config.processed_dir, role="new")) == 8


def test_one_file_per_chosen_household(prepared):
    config, overview = prepared
    files = sorted((config.processed_dir / "households").glob("*.parquet"))
    expected = sorted(household_path(config.processed_dir, i) for i in overview["household_id"])
    assert files == expected


def test_household_file_holds_the_regular_year(prepared):
    config, overview = prepared
    grid = year_grid(config.year)
    for household_id in overview["household_id"]:
        frame = read_household(config.processed_dir, household_id)
        assert list(frame.columns) == ["timestamp", "offtake_kwh", "injection_kwh", "net_load_kw"]
        assert len(frame) == 366 * 96
        assert (pd.DatetimeIndex(frame["timestamp"]) == grid).all()
        assert not frame.isna().any().any()
        np.testing.assert_allclose(
            frame["net_load_kw"], (frame["offtake_kwh"] - frame["injection_kwh"]) * 4, rtol=1e-6
        )


def test_quality_table_covers_all_households(prepared):
    config, _ = prepared
    quality = pd.read_csv(config.processed_dir / "quality.csv")
    assert len(quality) == 8 * PER_TYPE
    assert quality["household_id"].is_unique
    assert quality.loc[quality["household_id"] != EMPTY_HOUSE, "eligible"].all()


def test_household_that_breaks_a_rule_is_left_out(prepared):
    config, overview = prepared
    quality = pd.read_csv(config.processed_dir / "quality.csv").set_index("household_id")
    assert not quality.loc[EMPTY_HOUSE, "eligible"]
    assert "inactive_period" in quality.loc[EMPTY_HOUSE, "excluded_for"]
    assert quality.loc[EMPTY_HOUSE, "longest_inactive_days"] == 21
    assert EMPTY_HOUSE not in overview["household_id"].tolist()
    assert not household_path(config.processed_dir, EMPTY_HOUSE).exists()
    # the other four households of that type are all in use
    same_type = quality.index[quality["type"] == quality.loc[EMPTY_HOUSE, "type"]]
    chosen = set(overview["household_id"]) & set(same_type)
    assert chosen == set(same_type) - {EMPTY_HOUSE}


def test_files_of_an_earlier_run_are_removed(prepared):
    config, overview = prepared
    stale = household_path(config.processed_dir, 9999)
    stale.write_bytes(b"old")
    again = prepare(config)
    assert not stale.exists()
    assert again["household_id"].tolist() == overview["household_id"].tolist()
