import numpy as np
import pandas as pd
import pytest

from conftest import TIMEZONE, YEAR
from fedload.data.grid import (
    clock_change_slots,
    expected_counts,
    find_irregular,
    to_regular_grid,
    year_grid,
)
from fedload.data.ingest import DataError

SLOTS_2024 = 366 * 96


def test_year_grid_has_96_slots_per_day():
    grid = year_grid(YEAR)
    assert len(grid) == SLOTS_2024 == 35_136
    assert grid[0] == pd.Timestamp("2024-01-01 00:00")
    assert grid[-1] == pd.Timestamp("2024-12-31 23:45")
    assert (pd.Series(grid).dt.date.value_counts() == 96).all()


def test_clock_change_slots_2024():
    missing, repeated = clock_change_slots(YEAR, TIMEZONE)
    assert list(missing) == list(pd.date_range("2024-03-31 02:00", periods=4, freq="15min"))
    assert list(repeated) == list(pd.date_range("2024-10-27 02:00", periods=4, freq="15min"))


def test_a_complete_meter_has_as_many_readings_as_grid_slots():
    counts = expected_counts(YEAR, TIMEZONE)
    assert counts.sum() == SLOTS_2024
    assert set(counts.unique()) == {0, 1, 2}


def test_regular_grid_is_complete(readings):
    grid = to_regular_grid(readings, YEAR, TIMEZONE)
    assert list(grid.household_ids) == [11, 12, 13]
    assert grid.offtake_kwh.shape == (3, SLOTS_2024)
    assert grid.injection_kwh.shape == (3, SLOTS_2024)
    assert grid.n_days == 366
    assert np.isfinite(grid.offtake_kwh).all() and np.isfinite(grid.injection_kwh).all()


def test_missing_hour_in_march_is_interpolated(readings):
    one = readings[readings["household_id"] == 11].set_index("local_time")
    before = one.loc["2024-03-31 01:45", "offtake_kwh"]
    after = one.loc["2024-03-31 03:00", "offtake_kwh"]
    grid = to_regular_grid(readings, YEAR, TIMEZONE)
    filled = grid.frame(11).set_index("timestamp").loc["2024-03-31 02:00":"2024-03-31 02:45"]
    expected = before + (after - before) * np.arange(1, 5) / 5
    np.testing.assert_allclose(filled["offtake_kwh"], expected, rtol=1e-5)


def test_repeated_hour_in_october_is_averaged(readings):
    one = readings[readings["household_id"] == 12]
    twice = one[one["local_time"] == pd.Timestamp("2024-10-27 02:30")]
    assert len(twice) == 2
    grid = to_regular_grid(readings, YEAR, TIMEZONE)
    value = grid.frame(12).set_index("timestamp").loc["2024-10-27 02:30"]
    assert value["offtake_kwh"] == pytest.approx(twice["offtake_kwh"].mean(), rel=1e-5)
    assert value["injection_kwh"] == pytest.approx(twice["injection_kwh"].mean(), rel=1e-5)


def test_ordinary_days_are_not_changed(readings):
    grid = to_regular_grid(readings, YEAR, TIMEZONE)
    day = grid.frame(13).set_index("timestamp").loc["2024-06-15"]
    one = readings[readings["household_id"] == 13].set_index("local_time").loc["2024-06-15"]
    assert len(day) == 96
    np.testing.assert_array_equal(day["offtake_kwh"].to_numpy(), one["offtake_kwh"].to_numpy())


def test_net_load_is_offtake_minus_injection_in_kw(readings):
    grid = to_regular_grid(readings, YEAR, TIMEZONE)
    net = grid.net_load_kw()
    np.testing.assert_allclose(net, (grid.offtake_kwh - grid.injection_kwh) * 4.0)
    assert (net < 0).any()  # solar households inject


def test_gap_is_an_error(readings):
    broken = readings.drop(index=readings.index[1000])
    irregular = find_irregular(broken, YEAR, TIMEZONE)
    assert len(irregular) == 1
    assert irregular.loc[0, "household_id"] == 11
    assert irregular.loc[0, "found"] == 0 and irregular.loc[0, "expected"] == 1
    with pytest.raises(DataError):
        to_regular_grid(broken, YEAR, TIMEZONE)


def test_duplicate_outside_the_repeated_hour_is_an_error(readings):
    broken = pd.concat([readings, readings.iloc[[5000]]], ignore_index=True)
    irregular = find_irregular(broken, YEAR, TIMEZONE)
    assert irregular["found"].tolist() == [2]
    with pytest.raises(DataError):
        to_regular_grid(broken, YEAR, TIMEZONE)


def test_reading_from_another_year_is_an_error(readings):
    stray = readings.iloc[[0]].assign(local_time=pd.Timestamp("2025-01-01 00:00"))
    with pytest.raises(DataError):
        to_regular_grid(pd.concat([readings, stray], ignore_index=True), YEAR, TIMEZONE)


def test_reading_without_a_value_is_an_error(readings):
    broken = readings.copy()
    days = broken["local_time"].between("2024-06-10 00:00", "2024-06-12 23:45")
    broken.loc[days & (broken["household_id"] == 11), "offtake_kwh"] = np.nan
    with pytest.raises(DataError, match="without a value"):
        to_regular_grid(broken, YEAR, TIMEZONE)


def test_missing_value_in_the_repeated_hour_is_an_error(readings):
    broken = readings.copy()
    twice = (broken["household_id"] == 12) & (
        broken["local_time"] == pd.Timestamp("2024-10-27 02:30")
    )
    broken.loc[broken.index[twice][0], "injection_kwh"] = np.nan
    with pytest.raises(DataError, match="without a value"):
        to_regular_grid(broken, YEAR, TIMEZONE)
