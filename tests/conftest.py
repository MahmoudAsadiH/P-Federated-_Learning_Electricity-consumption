from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fedload.config import Selection, load_data_config
from fedload.data.grid import RegularGrid, year_grid
from fedload.data.prepare import prepare
from fedload.data.sources import HOUSEHOLD_TYPES

CONFIG_FILE = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"
PER_TYPE = 5
EMPTY_HOUSE = 3  # household of the prepared dataset that stood empty for three weeks

YEAR = 2024
TIMEZONE = "Europe/Brussels"


def local_stamps(year: int = YEAR, timezone: str = TIMEZONE) -> pd.DatetimeIndex:
    """Naive local stamps of every real quarter-hour of a year, as Fluvius delivers them."""
    start = pd.Timestamp(f"{year}-01-01", tz=timezone).tz_convert("UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz=timezone).tz_convert("UTC")
    real = pd.date_range(start, end, freq="15min", inclusive="left")
    return real.tz_convert(timezone).tz_localize(None)


def make_readings(household_ids, seed: int = 0, solar: bool = False, empty=()) -> pd.DataFrame:
    """Random but complete readings for a few households.

    The households in ``empty`` use nothing for three weeks in February.
    """
    rng = np.random.default_rng(seed)
    stamps = local_stamps()
    frames = []
    for household_id in household_ids:
        offtake = rng.uniform(0.0, 0.5, size=len(stamps)).astype(np.float32)
        if household_id in empty:
            offtake[(stamps >= "2024-02-05") & (stamps < "2024-02-26")] = 0.0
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


@pytest.fixture(scope="session")
def prepared(tmp_path_factory):
    """A small prepared dataset: five random households for each of the eight types.

    Returns the configuration that points to it and the overview of the chosen
    households (per type 2 for the federation, 1 new and 1 for development).
    One household of the first type stood empty for a while and is left out.
    """
    root = tmp_path_factory.mktemp("data")
    config = replace(
        load_data_config(CONFIG_FILE),
        interim_dir=root / "interim",
        processed_dir=root / "processed",
        selection=Selection(seed=1, federation=2, new=1, development=1),
    )
    readings_dir = config.interim_dir / "readings"
    readings_dir.mkdir(parents=True)
    for number, htype in enumerate(HOUSEHOLD_TYPES):
        ids = range(number * 300 + 1, number * 300 + PER_TYPE + 1)
        frame = make_readings(ids, seed=number, solar=htype.solar, empty=[EMPTY_HOUSE])
        frame.to_parquet(readings_dir / f"{htype.key}.parquet", index=False)
    overview = prepare(config)
    return config, overview
