import numpy as np
import pytest

from fedload.data.store import household_path
from fedload.data.windows import HouseholdData
from fedload.evaluation.metrics import METRICS, household_metrics
from fedload.experiments.naive import evaluate_naive
from fedload.models.naive import NAIVE_FORECASTS, mean_7_days, median_7_days, week_ago, yesterday

# two samples; day k of the history has the value k at every quarter-hour
HISTORY = np.stack(
    [
        np.repeat(np.arange(1.0, 8.0), 96),
        np.repeat([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0], 96),
    ]
)


def test_shape_of_every_naive_forecast():
    for forecast in NAIVE_FORECASTS.values():
        assert forecast(HISTORY).shape == (2, 96)


def test_yesterday_and_week_ago():
    assert (yesterday(HISTORY)[0] == 7).all() and (yesterday(HISTORY)[1] == 4).all()
    assert (week_ago(HISTORY)[0] == 1).all() and (week_ago(HISTORY)[1] == 10).all()


def test_mean_and_median_of_the_week():
    assert (mean_7_days(HISTORY)[0] == 4).all() and (mean_7_days(HISTORY)[1] == 2).all()
    # the median is not pulled up by one unusual day
    assert (median_7_days(HISTORY)[0] == 4).all() and (median_7_days(HISTORY)[1] == 0).all()


def test_forecast_keeps_the_quarter_hour_of_the_day():
    history = np.tile(np.arange(96.0), 7)[None, :]
    for forecast in NAIVE_FORECASTS.values():
        assert forecast(history)[0].tolist() == list(range(96))


def test_naive_scale_is_the_weekly_naive_error_in_the_training_period(prepared):
    config, overview = prepared
    household_id = overview["household_id"].iloc[0]
    data = HouseholdData.from_file(household_path(config.processed_dir, household_id), config.split)
    train = data.samples["train"]
    expected = np.abs(train.target.astype(np.float64) - week_ago(train.history)).mean()
    assert data.naive_scale == pytest.approx(expected, rel=1e-12)
    assert data.naive_scale > 0


def test_evaluate_naive_gives_one_row_per_household_and_forecast(prepared):
    config, overview = prepared
    results = evaluate_naive(config, role="federation", period="test")
    federation = overview[overview["role"] == "federation"]
    assert len(results) == len(federation) * len(NAIVE_FORECASTS)
    assert set(results["household_id"]) == set(federation["household_id"])
    assert set(results["variant"]) == set(NAIVE_FORECASTS)
    assert np.isfinite(results[list(METRICS)].to_numpy()).all()
    # random data has no pattern: averaging 7 days is better than copying one day
    mean_mae = results.groupby("variant")["mae"].mean()
    assert mean_mae["mean_7_days"] < mean_mae["yesterday"]


def test_evaluate_naive_uses_the_requested_period_and_the_training_scale(prepared):
    config, overview = prepared
    household_id = overview.loc[overview["role"] == "federation", "household_id"].iloc[0]
    data = HouseholdData.from_file(household_path(config.processed_dir, household_id), config.split)

    def weekly(period: str):
        results = evaluate_naive(config, role="federation", period=period)
        return results[results["variant"] == "week_ago"].set_index("household_id")

    test, train = weekly("test"), weekly("train")
    samples = data.samples["test"]
    expected = household_metrics(samples.target, week_ago(samples.history), data.naive_scale)
    for metric in METRICS:
        assert test.loc[household_id, metric] == pytest.approx(expected[metric])
    assert not np.allclose(test["mae"], train["mae"])
    # the scale of the MASE is the error of this forecast in the training period
    np.testing.assert_allclose(train["mase"], 1.0, rtol=1e-6)
    assert not np.allclose(test["mase"], 1.0, rtol=1e-6)
