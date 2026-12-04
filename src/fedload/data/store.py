"""The prepared dataset on disk: one parquet file per household and two tables.

``households.csv``  the chosen households with their type and role
``quality.csv``     all households of the raw data with the outcome of the exclusion rules
``households/``     ``household_<id>.parquet`` with the columns timestamp, offtake_kwh,
                    injection_kwh and net_load_kw (96 rows per day, local time)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fedload.data.grid import RegularGrid

OVERVIEW_FILE = "households.csv"
QUALITY_FILE = "quality.csv"
HOUSEHOLD_DIR = "households"


def household_path(processed_dir: Path, household_id: int) -> Path:
    return Path(processed_dir) / HOUSEHOLD_DIR / f"household_{int(household_id):04d}.parquet"


def write_household(processed_dir: Path, grid: RegularGrid, household_id: int) -> Path:
    path = household_path(processed_dir, household_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.frame(household_id).to_parquet(path, index=False, compression="zstd")
    return path


def read_household(processed_dir: Path, household_id: int) -> pd.DataFrame:
    """The year of one household."""
    return pd.read_parquet(household_path(processed_dir, household_id))


def read_overview(processed_dir: Path, role: str | None = None) -> pd.DataFrame:
    """The chosen households, optionally only those with one role."""
    overview = pd.read_csv(Path(processed_dir) / OVERVIEW_FILE)
    if role is not None:
        overview = overview[overview["role"] == role].reset_index(drop=True)
    return overview
