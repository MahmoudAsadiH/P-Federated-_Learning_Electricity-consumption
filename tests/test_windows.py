from datetime import date

import numpy as np
import pandas as pd
import pytest

from conftest import make_grid
from fedload.config import Split
from fedload.data.calendar import CALENDAR_FEATURES
from fedload.data.windows import (
    HISTORY_SIZE,
    INPUT_SIZE,
    OUTPUT_SIZE,
    HouseholdData,
    Scaler,
    make_samples,
)

SPLIT = Split(date(2024, 9, 30), date(2024, 11, 14), date(2024, 12, 31))


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_grid([5], seed=3, solar=True).frame(5)


@pytest.fixture(scope="module")
def counting_frame() -> pd.DataFrame:
    """A year in which the net load is simply the number of the quarter-hour."""
    frame = make_grid([5]).frame(5)
    frame["net_load_kw"] = np.arange(len(frame), dtype=np.float32)
    return frame


def test_one_sample_per_day_after_the_first_week(counting_frame):
    samples = make_samples(counting_frame)
    assert len(samples) == 366 - 7
    assert samples.days[0] == pd.Timestamp("2024-01-08")
    assert samples.days[-1] == pd.Timestamp("2024-12-31")
    assert samples.history.shape == (359, HISTORY_SIZE) == (359, 672)
    assert samples.target.shape == (359, OUTPUT_SIZE) == (359, 96)
    assert samples.calendar.shape == (359, len(CALENDAR_FEATURES))


def test_history_is_the_week_before_and_target_the_day_itself(counting_frame):
    samples = make_samples(counting_frame)
    # first sample: 8 January, which starts at quarter-hour number 7 * 96
    assert samples.history[0].tolist() == list(range(672))
    assert samples.target[0].tolist() == list(range(672, 768))
    # the history always ends just before the target starts
    assert (samples.history[:, -1] + 1 == samples.target[:, 0]).all()
    assert (samples.target[1:, 0] - samples.target[:-1, 0] == 96).all()


def test_periods_follow_the_split_dates(frame):
    data = HouseholdData.from_frame(frame, SPLIT)
    train, validation, test = (data.samples[name] for name in ("train", "validation", "test"))
    assert (len(train), len(validation), len(test)) == (267, 45, 47)
    assert train.days[0] == pd.Timestamp("2024-01-08")
    assert train.days[-1] == pd.Timestamp("2024-09-30")
    assert validation.days[0] == pd.Timestamp("2024-10-01")
    assert validation.days[-1] == pd.Timestamp("2024-11-14")
    assert test.days[0] == pd.Timestamp("2024-11-15")
    assert test.days[-1] == pd.Timestamp("2024-12-31")
    every_day = train.days.append([validation.days, test.days])
    assert every_day.is_unique and every_day.is_monotonic_increasing


def test_scaler_only_looks_at_the_training_period(frame):
    data = HouseholdData.from_frame(frame, SPLIT)
    in_train = frame["timestamp"] < pd.Timestamp("2024-10-01")
    train_values = frame.loc[in_train, "net_load_kw"].to_numpy(dtype=np.float64)
    assert data.scaler.mean == pytest.approx(train_values.mean())
    assert data.scaler.std == pytest.approx(train_values.std())

    changed = frame.copy()
    changed.loc[~in_train, "net_load_kw"] += 100.0
    assert HouseholdData.from_frame(changed, SPLIT).scaler == data.scaler


def test_inputs_and_targets_are_scaled(frame):
    data = HouseholdData.from_frame(frame, SPLIT)
    inputs, targets = data.inputs("train"), data.targets("train")
    assert inputs.shape == (267, INPUT_SIZE) and inputs.dtype == np.float32
    assert targets.shape == (267, OUTPUT_SIZE) and targets.dtype == np.float32
    samples = data.samples["train"]
    np.testing.assert_allclose(
        inputs[:, :HISTORY_SIZE], (samples.history - data.scaler.mean) / data.scaler.std, atol=1e-5
    )
    assert (inputs[:, HISTORY_SIZE:] == samples.calendar).all()
    np.testing.assert_allclose(data.scaler.unscale(targets), samples.target, atol=1e-5)
    # scaled training targets are roughly centred
    assert abs(float(targets.mean())) < 0.1


def test_scaler_of_a_constant_series_does_not_divide_by_zero():
    scaler = Scaler.fit(np.full(100, 0.25))
    assert scaler.std == 1.0
    np.testing.assert_allclose(scaler.scale(np.array([0.25, 1.25])), [0.0, 1.0])


def test_series_must_hold_whole_days(frame):
    with pytest.raises(ValueError, match="whole days"):
        make_samples(frame.iloc[:-1])
    with pytest.raises(ValueError, match="whole days"):
        make_samples(frame.iloc[4:100])
    with pytest.raises(ValueError, match="quarter-hour"):
        make_samples(pd.concat([frame.iloc[:96], frame.iloc[192:288]]))
    with pytest.raises(ValueError, match="at least 8 days"):
        make_samples(frame.iloc[: 7 * 96])
