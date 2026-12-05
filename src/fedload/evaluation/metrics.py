"""Error measures for the forecast of one household.

All measures work on arrays of days x 96 quarter-hours in kW. Net load can be
zero or negative, so measures that divide by the observed value (such as MAPE)
are not used.
"""

from __future__ import annotations

import numpy as np

METRICS = ("mae", "rmse", "mase", "r2", "peak_mae")


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Mean absolute error in kW."""
    return float(np.mean(np.abs(forecast - actual)))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Root mean squared error in kW."""
    return float(np.sqrt(np.mean((forecast - actual) ** 2)))


def mase(actual: np.ndarray, forecast: np.ndarray, scale: float) -> float:
    """MAE divided by the MAE of a seasonal naive forecast in the training period.

    ``scale`` is the training-period MAE of "the same quarter-hour one week
    earlier" of the same household. A value below 1 means the forecast is better
    than that naive forecast was on the training data.
    """
    return mae(actual, forecast) / scale if scale > 0 else float("nan")


def r2(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Part of the variation in the observed load that the forecast explains.

    1 is a perfect forecast, 0 is as good as always predicting the mean of the
    period and a worse forecast gives a negative value. A constant load has no
    variation to explain; the result is then NaN.
    """
    residual = float(np.sum((actual - forecast) ** 2))
    total = float(np.sum((actual - np.mean(actual)) ** 2))
    # for a constant load only a rounding error is left in ``total``
    if total <= 1e-12 * float(np.sum(np.square(actual))):
        return float("nan")
    return 1.0 - residual / total


def peak_mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Mean absolute error of the highest value of the day, in kW."""
    return float(np.mean(np.abs(forecast.max(axis=1) - actual.max(axis=1))))


def household_metrics(actual: np.ndarray, forecast: np.ndarray, scale: float) -> dict[str, float]:
    """All measures for one household; ``scale`` is the scale of the MASE."""
    actual = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    if actual.ndim != 2 or actual.shape != forecast.shape:
        raise ValueError("actual and forecast must both be days x quarter-hours")
    return {
        "mae": mae(actual, forecast),
        "rmse": rmse(actual, forecast),
        "mase": mase(actual, forecast, scale),
        "r2": r2(actual, forecast),
        "peak_mae": peak_mae(actual, forecast),
    }
