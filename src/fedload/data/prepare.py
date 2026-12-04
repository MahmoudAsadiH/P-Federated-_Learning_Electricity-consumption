"""Turn the ingested readings into the dataset of the project."""

from __future__ import annotations

import logging

import pandas as pd

from fedload.config import DataConfig
from fedload.data.grid import to_regular_grid
from fedload.data.quality import assess
from fedload.data.selection import select_households
from fedload.data.sources import HOUSEHOLD_TYPES
from fedload.data.store import (
    HOUSEHOLD_DIR,
    OVERVIEW_FILE,
    QUALITY_FILE,
    write_household,
)

log = logging.getLogger(__name__)


def prepare(config: DataConfig) -> pd.DataFrame:
    """Check all households, choose the ones to use and write one file for each.

    Returns the overview of the chosen households.
    """
    readings_dir = config.interim_dir / "readings"
    household_dir = config.processed_dir / HOUSEHOLD_DIR
    household_dir.mkdir(parents=True, exist_ok=True)
    for old_file in household_dir.glob("household_*.parquet"):
        old_file.unlink()

    quality, chosen = [], []
    for htype in HOUSEHOLD_TYPES:
        readings = pd.read_parquet(readings_dir / f"{htype.key}.parquet")
        grid = to_regular_grid(readings, config.year, config.timezone)
        summary = assess(grid, htype, config.exclusion)
        selected = select_households(summary, config.selection)
        for household_id in selected["household_id"]:
            write_household(config.processed_dir, grid, household_id)
        quality.append(summary)
        chosen.append(selected)
        log.info(
            "%s: %d households, %d usable, %d chosen",
            htype.key,
            len(summary),
            int(summary["eligible"].sum()),
            len(selected),
        )

    overview = pd.concat(chosen, ignore_index=True).drop(columns=["excluded_for", "eligible"])
    pd.concat(quality, ignore_index=True).to_csv(
        config.processed_dir / QUALITY_FILE, index=False, float_format="%.4f"
    )
    overview.to_csv(config.processed_dir / OVERVIEW_FILE, index=False, float_format="%.4f")
    return overview
