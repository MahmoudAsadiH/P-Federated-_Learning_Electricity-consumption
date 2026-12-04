from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_readings
from fedload.config import Selection, load_data_config
from fedload.data.grid import year_grid
from fedload.data.prepare import prepare
from fedload.data.sources import HOUSEHOLD_TYPES
from fedload.data.store import household_path, read_household, read_overview

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"
PER_TYPE = 5


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """A small dataset: five random households for each of the eight types."""
    root = tmp_path_factory.mktemp("data")
    config = replace(
        load_data_config(CONFIG),
        interim_dir=root / "interim",
        processed_dir=root / "processed",
        selection=Selection(seed=1, federation=2, new=1, development=1),
    )
    readings_dir = config.interim_dir / "readings"
    readings_dir.mkdir(parents=True)
    for number, htype in enumerate(HOUSEHOLD_TYPES):
        ids = range(number * 300 + 1, number * 300 + PER_TYPE + 1)
        readings = make_readings(ids, seed=number, solar=htype.solar)
        readings.to_parquet(readings_dir / f"{htype.key}.parquet", index=False)
    overview = prepare(config)
    return config, overview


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
    assert quality["eligible"].all()


def test_files_of_an_earlier_run_are_removed(prepared):
    config, overview = prepared
    stale = household_path(config.processed_dir, 9999)
    stale.write_bytes(b"old")
    again = prepare(config)
    assert not stale.exists()
    assert again["household_id"].tolist() == overview["household_id"].tolist()
