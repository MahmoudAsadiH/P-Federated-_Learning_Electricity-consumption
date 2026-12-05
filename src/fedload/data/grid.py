"""Put the meter readings on a regular local-time grid of 96 quarter-hours per day.

The readings are stamped with local wall-clock time, so the two days on which
the clock changes do not have 96 values:

* last Sunday of March: the hour 02:00-03:00 does not exist (92 values);
* last Sunday of October: the hour 02:00-03:00 occurs twice (100 values).

The forecasting task works with calendar days of 96 values, so both days are
brought to 96 slots: the missing hour is filled by linear interpolation between
its neighbours and the two readings of each repeated quarter-hour are averaged.
Every household then has 366 x 96 = 35,136 values for 2024.

Any other gap or duplicate is treated as an error, and so is a reading without
a value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fedload.data.ingest import DataError
from fedload.data.sources import QUARTERS_PER_DAY

FREQ = "15min"
VALUE_COLUMNS = ("offtake_kwh", "injection_kwh")


def year_grid(year: int) -> pd.DatetimeIndex:
    """All quarter-hour slots of a year in naive local time (96 per day)."""
    return pd.date_range(f"{year}-01-01 00:00", f"{year}-12-31 23:45", freq=FREQ)


def clock_change_slots(year: int, timezone: str) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Local slots that do not exist and local slots that occur twice in ``year``."""
    start = pd.Timestamp(f"{year}-01-01", tz=timezone).tz_convert("UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz=timezone).tz_convert("UTC")
    real = pd.date_range(start, end, freq=FREQ, inclusive="left")
    local = real.tz_convert(timezone).tz_localize(None)
    repeated = local[local.duplicated()]
    missing = year_grid(year).difference(local)
    return missing, repeated


def expected_counts(year: int, timezone: str) -> pd.Series:
    """How many readings a complete meter has for every slot of the grid."""
    missing, repeated = clock_change_slots(year, timezone)
    counts = pd.Series(1, index=year_grid(year), dtype="int64")
    counts[missing] = 0
    counts[repeated] = 2
    return counts


@dataclass
class RegularGrid:
    """Readings of several households on the regular grid (households x slots)."""

    household_ids: np.ndarray
    times: pd.DatetimeIndex
    offtake_kwh: np.ndarray
    injection_kwh: np.ndarray

    def __post_init__(self) -> None:
        shape = (len(self.household_ids), len(self.times))
        if self.offtake_kwh.shape != shape or self.injection_kwh.shape != shape:
            raise ValueError("value arrays must be households x slots")

    @property
    def n_days(self) -> int:
        return len(self.times) // QUARTERS_PER_DAY

    def net_load_kw(self) -> np.ndarray:
        """Average net power per quarter-hour in kW (offtake minus injection)."""
        return (self.offtake_kwh - self.injection_kwh) * 4.0

    def frame(self, household_id: int) -> pd.DataFrame:
        """The series of one household as a table."""
        row = int(np.flatnonzero(self.household_ids == household_id)[0])
        offtake, injection = self.offtake_kwh[row], self.injection_kwh[row]
        return pd.DataFrame(
            {
                "timestamp": self.times,
                "offtake_kwh": offtake,
                "injection_kwh": injection,
                "net_load_kw": (offtake - injection) * 4.0,
            }
        )


def find_irregular(readings: pd.DataFrame, year: int, timezone: str) -> pd.DataFrame:
    """Slots where a household has more or fewer readings than a complete meter.

    Returns a table with ``household_id``, ``local_time``, ``found`` and
    ``expected``; it is empty when every meter is complete.
    """
    expected = expected_counts(year, timezone)
    outside = ~readings["local_time"].isin(expected.index)
    counts = (
        readings.loc[~outside]
        .groupby(["household_id", "local_time"], observed=True)
        .size()
        .unstack("local_time", fill_value=0)
        .reindex(columns=expected.index, fill_value=0)
    )
    rows, cols = np.nonzero(counts.to_numpy() != expected.to_numpy())
    found = pd.DataFrame(
        {
            "household_id": counts.index.to_numpy()[rows],
            "local_time": expected.index[cols],
            "found": counts.to_numpy()[rows, cols],
            "expected": expected.to_numpy()[cols],
        }
    )
    stray = readings.loc[outside, ["household_id", "local_time"]].assign(found=1, expected=0)
    return pd.concat([found, stray], ignore_index=True)


def to_regular_grid(readings: pd.DataFrame, year: int, timezone: str) -> RegularGrid:
    """Bring the readings of one or more households onto the regular grid.

    ``readings`` has the columns ``household_id``, ``local_time``,
    ``offtake_kwh`` and ``injection_kwh``.
    """
    irregular = find_irregular(readings, year, timezone)
    if len(irregular):
        households = sorted(irregular["household_id"].unique().tolist())
        raise DataError(
            f"{len(irregular)} unexpected gaps or duplicates in households {households[:10]}"
        )
    # only the missing hour in March may be filled in below, never a reading that has no value
    without_value = ~np.isfinite(readings[list(VALUE_COLUMNS)].to_numpy(dtype=np.float64)).all(
        axis=1
    )
    if without_value.any():
        households = sorted(readings.loc[without_value, "household_id"].unique().tolist())
        raise DataError(
            f"{int(without_value.sum())} readings without a value in households {households[:10]}"
        )
    grid = year_grid(year)
    # the repeated hour in October: mean of the two readings of each quarter-hour
    merged = readings.groupby(["household_id", "local_time"], observed=True)[
        list(VALUE_COLUMNS)
    ].mean()
    arrays = {}
    for column in VALUE_COLUMNS:
        wide = merged[column].unstack("local_time").reindex(columns=grid)
        # the missing hour in March: linear interpolation between 01:45 and 03:00
        wide = wide.interpolate(axis=1, method="linear", limit_area="inside")
        if wide.isna().to_numpy().any():
            raise DataError(f"{column}: values missing after regularisation")
        arrays[column] = wide.to_numpy(dtype=np.float32)
        ids = wide.index.to_numpy()
    return RegularGrid(ids, grid, arrays["offtake_kwh"], arrays["injection_kwh"])
