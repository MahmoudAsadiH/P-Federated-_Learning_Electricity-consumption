import numpy as np
import pandas as pd

from fedload.data.calendar import (
    CALENDAR_FEATURES,
    calendar_features,
    is_public_holiday,
    is_school_holiday,
)

YEAR_DAYS = pd.date_range("2024-01-01", "2024-12-31", freq="D")


def column(features: np.ndarray, name: str) -> np.ndarray:
    return features[:, CALENDAR_FEATURES.index(name)]


def test_shape_and_weekday():
    features = calendar_features(YEAR_DAYS)
    assert features.shape == (366, len(CALENDAR_FEATURES))
    assert features.dtype == np.float32
    # exactly one weekday per day; 1 January 2024 is a Monday
    assert (features[:, :7].sum(axis=1) == 1).all()
    assert column(features, "mon")[0] == 1
    assert column(features, "sun")[6] == 1
    assert column(features, "sat").sum() == 52


def test_public_holidays_of_2024():
    holidays = YEAR_DAYS[is_public_holiday(YEAR_DAYS)]
    assert len(holidays) == 10
    for day in ("2024-04-01", "2024-05-09", "2024-11-01", "2024-11-11", "2024-12-25"):
        assert pd.Timestamp(day) in holidays
    assert pd.Timestamp("2024-12-26") not in holidays


def test_school_holidays_in_the_test_period():
    days = pd.date_range("2024-11-15", "2024-12-31", freq="D")
    holiday = is_school_holiday(days)
    # the Christmas holiday starts on Monday 23 December
    assert holiday.sum() == 9
    assert not holiday[days < pd.Timestamp("2024-12-23")].any()
    assert is_school_holiday(pd.DatetimeIndex(["2024-07-15", "2024-10-30"])).all()
    assert not is_school_holiday(pd.DatetimeIndex(["2024-09-02", "2024-10-25"])).any()


def test_end_of_the_year_is_close_to_its_start():
    features = calendar_features(pd.DatetimeIndex(["2024-01-01", "2024-07-01", "2024-12-31"]))
    position = features[:, -2:]
    np.testing.assert_allclose(np.linalg.norm(position, axis=1), 1.0, rtol=1e-6)
    assert np.linalg.norm(position[0] - position[2]) < 0.02
    assert np.linalg.norm(position[0] - position[1]) > 1.9


def test_time_of_day_in_the_stamp_is_ignored():
    stamps = pd.DatetimeIndex(["2024-12-25 00:00", "2024-12-25 18:45"])
    features = calendar_features(stamps)
    assert (features[0] == features[1]).all()
    assert column(features, "public_holiday").tolist() == [1, 1]
