import numpy as np
import pandas as pd
import pytest

from fedload.evaluation.metrics import METRICS, household_metrics, mae, mase, peak_mae, r2, rmse
from fedload.evaluation.summary import by_type, overall, share_better

ACTUAL = np.array([[1.0, 2.0, 3.0, 2.0], [0.0, -1.0, 1.0, 0.0]])
FORECAST = np.array([[1.0, 1.0, 5.0, 2.0], [0.0, 1.0, 0.0, 0.0]])
# errors: [[0, -1, 2, 0], [0, 2, -1, 0]]


def test_mae_and_rmse():
    assert mae(ACTUAL, FORECAST) == pytest.approx(6 / 8)
    assert rmse(ACTUAL, FORECAST) == pytest.approx(np.sqrt(10 / 8))
    assert mae(ACTUAL, ACTUAL) == 0
    assert rmse(ACTUAL, ACTUAL) == 0


def test_measures_work_with_negative_and_zero_load():
    actual = np.array([[-2.0, 0.0, 0.0, -1.0]])
    forecast = np.array([[-1.0, 0.5, 0.0, -1.0]])
    assert mae(actual, forecast) == pytest.approx(1.5 / 4)
    assert np.isfinite(list(household_metrics(actual, forecast, scale=0.5).values())).all()


def test_mase_divides_by_the_naive_error_of_the_training_period():
    assert mase(ACTUAL, FORECAST, scale=0.5) == pytest.approx(1.5)
    assert mase(ACTUAL, FORECAST, scale=1.5) == pytest.approx(0.5)
    assert np.isnan(mase(ACTUAL, FORECAST, scale=0.0))


def test_r2():
    assert r2(ACTUAL, ACTUAL) == 1.0
    # always predicting the mean of the period gives 0
    assert r2(ACTUAL, np.full_like(ACTUAL, ACTUAL.mean())) == pytest.approx(0.0)
    assert r2(ACTUAL, FORECAST) == pytest.approx(1 - 10 / 12)
    assert r2(ACTUAL, ACTUAL + 5) < 0
    assert np.isnan(r2(np.ones((2, 4)), np.zeros((2, 4))))


def test_peak_error_compares_the_highest_value_of_each_day():
    # peaks: actual 3 and 1, forecast 5 and 1
    assert peak_mae(ACTUAL, FORECAST) == pytest.approx(1.0)
    # the moment of the peak does not matter
    assert peak_mae(ACTUAL, ACTUAL[:, ::-1]) == 0


def test_household_metrics_returns_all_measures():
    metrics = household_metrics(ACTUAL, FORECAST, scale=0.5)
    assert tuple(metrics) == METRICS
    assert metrics["mae"] == pytest.approx(0.75)
    assert metrics["mase"] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        household_metrics(ACTUAL, FORECAST[:1], scale=0.5)
    with pytest.raises(ValueError):
        household_metrics(ACTUAL.ravel(), FORECAST.ravel(), scale=0.5)


def results_table() -> pd.DataFrame:
    rows = []
    errors = {"a": [1.0, 2.0, 3.0, 6.0], "b": [2.0, 1.0, 4.0, 7.0]}
    for variant, values in errors.items():
        for household_id, value in enumerate(values, start=1):
            row = {"household_id": household_id, "type": "base" if household_id < 3 else "pv"}
            row.update({"variant": variant, **{metric: value for metric in METRICS}})
            rows.append(row)
    return pd.DataFrame(rows)


def test_summary_tables():
    results = results_table()
    table = overall(results)
    assert table.loc["a", "households"].item() == 4
    assert table.loc["a", ("mae", "mean")] == pytest.approx(3.0)
    assert table.loc["a", ("mae", "median")] == pytest.approx(2.5)
    assert table.loc["b", ("rmse", "mean")] == pytest.approx(3.5)
    per_type = by_type(results)
    assert per_type.loc["base", "a"] == pytest.approx(1.5)
    assert per_type.loc["pv", "b"] == pytest.approx(5.5)
    assert share_better(results, "a", "b") == pytest.approx(0.75)
    assert share_better(results, "b", "a") == pytest.approx(0.25)
