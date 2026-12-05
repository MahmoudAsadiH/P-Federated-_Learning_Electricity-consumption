"""Calendar features of a day: weekday, holidays and the time of the year.

The households of the dataset are in Flanders, so the Belgian public holidays
and the school holidays of the Flemish Community are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Belgian public holidays.
PUBLIC_HOLIDAYS = {
    2024: (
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
    ),
}

# School holidays in Flanders (first and last day), together with the Friday
# after Ascension Day, on which all schools are closed as well.
SCHOOL_HOLIDAYS = {
    2024: (
        ("2024-01-01", "2024-01-07"),  # Christmas holiday 2023-2024
        ("2024-02-12", "2024-02-18"),  # spring half-term
        ("2024-04-01", "2024-04-14"),  # Easter holiday
        ("2024-05-10", "2024-05-10"),  # day after Ascension Day
        ("2024-07-01", "2024-08-31"),  # summer holiday
        ("2024-10-28", "2024-11-03"),  # autumn half-term
        ("2024-12-23", "2024-12-31"),  # Christmas holiday 2024-2025
    ),
}

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
CALENDAR_FEATURES = (*WEEKDAYS, "public_holiday", "school_holiday", "year_sin", "year_cos")


def is_public_holiday(days: pd.DatetimeIndex) -> np.ndarray:
    holidays = pd.DatetimeIndex([day for year in set(days.year) for day in PUBLIC_HOLIDAYS[year]])
    return days.normalize().isin(holidays)


def is_school_holiday(days: pd.DatetimeIndex) -> np.ndarray:
    days = days.normalize()
    result = np.zeros(len(days), dtype=bool)
    for year in set(days.year):
        for first, last in SCHOOL_HOLIDAYS[year]:
            result |= (days >= pd.Timestamp(first)) & (days <= pd.Timestamp(last))
    return result


def calendar_features(days: pd.DatetimeIndex) -> np.ndarray:
    """One row per day with the columns named in ``CALENDAR_FEATURES``.

    The weekday is one-hot encoded. The time of the year is given as a point on
    a circle, so that the end of December lies next to the start of January.
    """
    days = pd.DatetimeIndex(days)
    features = np.zeros((len(days), len(CALENDAR_FEATURES)), dtype=np.float32)
    features[np.arange(len(days)), days.day_of_week] = 1.0
    features[:, 7] = is_public_holiday(days)
    features[:, 8] = is_school_holiday(days)
    days_in_year = np.where(days.is_leap_year, 366, 365)
    angle = 2 * np.pi * (days.day_of_year - 1) / days_in_year
    features[:, 9] = np.sin(angle)
    features[:, 10] = np.cos(angle)
    return features
