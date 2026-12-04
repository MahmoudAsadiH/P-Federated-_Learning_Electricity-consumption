"""Forecasts without a model: the next day is taken directly from the last 7 days.

Every function gets the history of the samples (n x 672 values in kW, oldest
first) and returns the forecast of the next day (n x 96).
"""

from __future__ import annotations

import numpy as np

from fedload.data.sources import QUARTERS_PER_DAY


def _days(history: np.ndarray) -> np.ndarray:
    return history.reshape(len(history), -1, QUARTERS_PER_DAY)


def yesterday(history: np.ndarray) -> np.ndarray:
    """The day before."""
    return _days(history)[:, -1]


def week_ago(history: np.ndarray) -> np.ndarray:
    """The same weekday one week earlier."""
    return _days(history)[:, -7]


def mean_7_days(history: np.ndarray) -> np.ndarray:
    """Mean of the last 7 days for every quarter-hour of the day."""
    return _days(history)[:, -7:].mean(axis=1)


def median_7_days(history: np.ndarray) -> np.ndarray:
    """Median of the last 7 days for every quarter-hour of the day."""
    return np.median(_days(history)[:, -7:], axis=1)


NAIVE_FORECASTS = {
    "yesterday": yesterday,
    "week_ago": week_ago,
    "mean_7_days": mean_7_days,
    "median_7_days": median_7_days,
}
