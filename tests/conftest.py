import numpy as np
import pandas as pd
import pytest

from fedload.data.grid import RegularGrid, year_grid

YEAR = 2024
TIMEZONE = "Europe/Brussels"


def local_stamps(year: int = YEAR, timezone: str = TIMEZONE) -> pd.DatetimeIndex:
    """Naive local stamps of every real quarter-hour of a year, as Fluvius delivers them."""
    start = pd.Timestamp(f"{year}-01-01", tz=timezone).tz_convert("UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz=timezone).tz_convert("UTC")
    real = pd.date_range(start, end, freq="15min", inclusive="left")
    return real.tz_convert(timezone).tz_localize(None)


def make_readings(household_ids, seed: int = 0, solar: bool = False) -> pd.DataFrame:
    """Random but complete readings for a few households."""
    rng = np.random.default_rng(seed)
    stamps = local_stamps()
    frames = []
    for household_id in household_ids:
        offtake = rng.uniform(0.0, 0.5, size=len(stamps)).astype(np.float32)
        injection = np.zeros(len(stamps), dtype=np.float32)
        if solar:
            injection = rng.uniform(0.0, 0.3, size=len(stamps)).astype(np.float32)
        frames.append(
            pd.DataFrame(
                {
                    "household_id": np.int16(household_id),
                    "local_time": stamps,
                    "offtake_kwh": offtake,
                    "injection_kwh": injection,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def readings() -> pd.DataFrame:
    return make_readings([11, 12, 13], seed=1, solar=True)


def make_grid(household_ids, seed: int = 0, solar: bool = False) -> RegularGrid:
    """Random households that are already on the regular grid."""
    rng = np.random.default_rng(seed)
    times = year_grid(YEAR)
    shape = (len(household_ids), len(times))
    offtake = rng.uniform(0.01, 0.5, size=shape).astype(np.float32)
    injection = np.zeros(shape, dtype=np.float32)
    if solar:
        injection = rng.uniform(0.0, 0.3, size=shape).astype(np.float32)
    return RegularGrid(np.asarray(household_ids), times, offtake, injection)
