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
    assert [str(day.date()) for day in holidays] == [
        "2024-01-01",  # New Year
        "2024-04-01",  # Easter Monday
        "2024-05-01",  # Labour Day
        "2024-05-09",  # Ascension Day
        "2024-05-20",  # Whit Monday
        "2024-07-21",  # National Day
        "2024-08-15",  # Assumption
        "2024-11-01",  # All Saints
        "2024-11-11",  # Armistice Day
        "2024-12-25",  # Christmas
    ]


def test_school_holidays_of_2024():
    periods = [
        ("2024-01-01", "2024-01-07"),  # end of the Christmas holiday
        ("2024-02-12", "2024-02-18"),
        ("2024-04-01", "2024-04-14"),
        ("2024-05-10", "2024-05-10"),  # Friday after Ascension Day
        ("2024-07-01", "2024-08-31"),
        ("2024-10-28", "2024-11-03"),
        ("2024-12-23", "2024-12-31"),
    ]
    expected = pd.DatetimeIndex([])
    for first, last in periods:
        expected = expected.union(pd.date_range(first, last, freq="D"))
    assert len(expected) == 107
    assert YEAR_DAYS[is_school_holiday(YEAR_DAYS)].equals(expected)


def test_school_holidays_in_the_test_period():
    days = pd.date_range("2024-11-15", "2024-12-31", freq="D")
    holiday = is_school_holiday(days)
    # the Christmas holiday starts on Monday 23 December
    assert holiday.sum() == 9
    assert not holiday[days < pd.Timestamp("2024-12-23")].any()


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
