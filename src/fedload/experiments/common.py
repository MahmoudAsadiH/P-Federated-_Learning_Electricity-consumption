"""What the experiments share: the households of a role, the errors of a model
and a record of the machine a run was made on."""

from __future__ import annotations

import platform
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy
import torch
from torch import nn

from fedload.config import DataConfig
from fedload.data.store import household_path, read_overview
from fedload.data.windows import HouseholdData
from fedload.evaluation.metrics import household_metrics
from fedload.models.training import forecast_kw


@dataclass(frozen=True)
class Household:
    household_id: int
    type: str
    data: HouseholdData


def load_households(config: DataConfig, role: str) -> list[Household]:
    """The prepared households with one role, in the order of the overview."""
    households = []
    for row in read_overview(config.processed_dir, role).itertuples():
        path = household_path(config.processed_dir, row.household_id)
        data = HouseholdData.from_file(path, config.split)
        households.append(Household(int(row.household_id), str(row.type), data))
    if not households:
        raise ValueError(f"there are no households with the role {role!r}")
    return households


def forecast_metrics(household: Household, period: str, forecast: np.ndarray) -> dict[str, float]:
    """Error measures of a forecast in kW for one period of a household."""
    data = household.data
    return household_metrics(data.samples[period].target, forecast, data.naive_scale)


def model_metrics(model: nn.Module, household: Household, period: str) -> dict[str, float]:
    """Error measures of a model for one period of a household."""
    return forecast_metrics(household, period, forecast_kw(model, household.data, period))


def environment() -> dict[str, str | int]:
    """Versions and number of threads, to store next to the results.

    The same seed gives exactly the same weights only with the same versions and
    the same number of threads.
    """
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
        "threads": torch.get_num_threads(),
    }
