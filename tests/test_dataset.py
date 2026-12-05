"""Checks on the prepared Fluvius dataset itself.

These tests need the output of ``fedload-data prepare`` and are skipped when it
is not there.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from fedload.config import load_data_config
from fedload.data.grid import clock_change_slots, year_grid
from fedload.data.sources import HOUSEHOLD_TYPES, HOUSEHOLDS_PER_TYPE, QUARTERS_PER_DAY
from fedload.data.store import OVERVIEW_FILE, QUALITY_FILE, read_household, read_overview
from fedload.data.windows import HouseholdData

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_data_config(ROOT / "configs" / "data.yaml")
PROCESSED = ROOT / CONFIG.processed_dir
READINGS = ROOT / CONFIG.interim_dir / "readings"

pytestmark = pytest.mark.dataset

if not (PROCESSED / OVERVIEW_FILE).exists():
    pytest.skip("prepared dataset not found, run 'fedload-data prepare'", allow_module_level=True)


@pytest.fixture(scope="module")
def overview() -> pd.DataFrame:
    return read_overview(PROCESSED)


@pytest.fixture(scope="module")
def series(overview) -> dict[int, pd.DataFrame]:
    return {int(i): read_household(PROCESSED, i) for i in overview["household_id"]}


def test_number_of_households_per_role_and_type(overview):
    counts = overview.groupby(["type", "role"]).size().unstack("role")
    assert sorted(counts.index) == sorted(t.key for t in HOUSEHOLD_TYPES)
    assert (counts["federation"] == 20).all()
    assert (counts["new"] == 5).all()
    assert (counts["development"] == 2).all()
    assert (overview["role"] == "federation").sum() == 160
    assert (overview["role"] == "new").sum() == 40
    assert (overview["role"] == "development").sum() == 16


def test_no_household_is_used_twice(overview):
    assert overview["household_id"].is_unique


def test_type_of_a_household_matches_its_file_of_origin(overview):
    # every raw file holds a block of 300 meter ids: 1-300 solar only, 301-600 no solar, ...
    blocks = ["pv", "base", "hp_pv", "hp", "ev_pv", "ev", "hp_ev_pv", "hp_ev"]
    expected = [blocks[(i - 1) // HOUSEHOLDS_PER_TYPE] for i in overview["household_id"]]
    assert overview["type"].tolist() == expected


def test_one_file_per_household_and_no_others(overview):
    files = {p.name for p in (PROCESSED / "households").glob("*.parquet")}
    assert files == {f"household_{i:04d}.parquet" for i in overview["household_id"]}


def test_every_household_has_35136_values_without_gaps_or_duplicates(series):
    grid = year_grid(CONFIG.year)
    assert len(grid) == 35_136 == 366 * QUARTERS_PER_DAY
    for household_id, frame in series.items():
        stamps = pd.DatetimeIndex(frame["timestamp"])
        assert len(frame) == 35_136, household_id
        assert stamps.is_unique, household_id
        assert (stamps == grid).all(), household_id


def test_values_are_the_readings_of_the_meter(overview, series):
    """The household files against the readings as they were read from the CSV files."""
    if not READINGS.exists():
        pytest.skip("ingested readings not found, run 'fedload-data ingest'")
    missing, repeated = clock_change_slots(CONFIG.year, CONFIG.timezone)
    quarter = pd.Timedelta(minutes=15)
    before, after = missing[0] - quarter, missing[-1] + quarter
    steps = np.arange(1, len(missing) + 1) / (len(missing) + 1)
    for key, chosen in overview.groupby("type"):
        ids = chosen["household_id"].tolist()
        readings = pq.read_table(
            READINGS / f"{key}.parquet", filters=[("household_id", "in", ids)]
        ).to_pandas()
        assert sorted(readings["household_id"].unique()) == sorted(ids)
        for household_id, own in readings.groupby("household_id"):
            frame = series[int(household_id)].set_index("timestamp")
            twice = own["local_time"].isin(repeated)
            once = own[~twice].set_index("local_time")
            # 35,136 readings: 4 quarter-hours are missing in March and 4 occur twice in October
            assert len(own) == 35_136 and len(once) == 35_128, household_id
            assert once.index.is_unique, household_id
            for column in ("offtake_kwh", "injection_kwh"):
                # an ordinary quarter-hour holds the reading with the same local time
                kept = frame.loc[once.index, column].to_numpy()
                assert (kept == once[column].to_numpy()).all(), household_id
                # the hour that occurs twice in October holds the mean of its two readings
                mean = own[twice].groupby("local_time")[column].mean()
                np.testing.assert_allclose(
                    frame.loc[repeated, column], mean.loc[repeated], atol=1e-6, err_msg=key
                )
                # the hour that does not exist in March lies on the line between its neighbours
                start, end = once.loc[before, column], once.loc[after, column]
                np.testing.assert_allclose(
                    frame.loc[missing, column], start + (end - start) * steps, atol=1e-6
                )


def test_values_are_complete_and_consistent(series):
    for household_id, frame in series.items():
        values = frame[["offtake_kwh", "injection_kwh", "net_load_kw"]].to_numpy()
        assert np.isfinite(values).all(), household_id
        assert (frame["offtake_kwh"] >= 0).all(), household_id
        assert (frame["injection_kwh"] >= 0).all(), household_id
        np.testing.assert_allclose(
            frame["net_load_kw"],
            (frame["offtake_kwh"] - frame["injection_kwh"]) * 4,
            rtol=1e-6,
            err_msg=str(household_id),
        )
        # sanity bound: 30 kW is more than a normal residential connection can carry
        assert frame["net_load_kw"].abs().max() < 30, household_id


def test_solar_label_agrees_with_the_readings(overview, series):
    for row in overview.itertuples():
        monthly = (
            series[row.household_id]
            .groupby(series[row.household_id]["timestamp"].dt.month)["injection_kwh"]
            .sum()
        )
        if row.solar:
            assert (monthly > 0).all(), row.household_id
        else:
            assert monthly.sum() == 0, row.household_id


def test_chosen_households_pass_the_exclusion_rules(overview):
    rules = CONFIG.exclusion
    assert (overview["annual_offtake_kwh"] >= rules.annual_offtake_below_kwh).all()
    assert (overview["longest_inactive_days"] < rules.inactive_days_in_a_row).all()
    assert (overview["longest_flat_days"] < rules.flat_days_in_a_row).all()


def test_quality_table_lists_all_meters():
    quality = pd.read_csv(PROCESSED / QUALITY_FILE)
    assert len(quality) == 8 * HOUSEHOLDS_PER_TYPE
    assert quality["household_id"].is_unique
    assert (quality.groupby("type")["eligible"].sum() >= 27).all()


def test_split_gives_the_agreed_periods_for_every_household(series):
    test_days = pd.date_range("2024-11-15", "2024-12-31", freq="D")
    for household_id, frame in series.items():
        data = HouseholdData.from_frame(frame, CONFIG.split)
        sizes = {name: len(samples) for name, samples in data.samples.items()}
        assert sizes == {"train": 267, "validation": 45, "test": 47}, household_id
        assert (data.samples["test"].days == test_days).all(), household_id
        assert data.samples["train"].days[-1] == pd.Timestamp("2024-09-30"), household_id
        # the scaling only looks at the readings up to 30 September
        training = frame.loc[frame["timestamp"] < "2024-10-01", "net_load_kw"].to_numpy(np.float64)
        assert len(training) == 274 * QUARTERS_PER_DAY, household_id
        assert data.scaler.mean == pytest.approx(training.mean(), abs=1e-9), household_id
        assert data.scaler.std == pytest.approx(training.std(), rel=1e-9), household_id
