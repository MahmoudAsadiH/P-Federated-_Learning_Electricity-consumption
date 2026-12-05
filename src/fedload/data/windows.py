"""Forecast samples of one household and the scaling that stays on the client.

One sample belongs to one day: the input is the net load of the 7 days before
(672 quarter-hours) together with the calendar features of the day itself, the
target is the net load of that day (96 quarter-hours). A sample belongs to the
train, validation or test period when its day lies in that period; its history
may reach back into the period before.

The scaling uses the mean and the standard deviation of the household's own
readings in the training period. These two numbers are computed on the client
and never leave it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from fedload.config import Split
from fedload.data.calendar import CALENDAR_FEATURES, calendar_features
from fedload.data.sources import QUARTERS_PER_DAY

HISTORY_DAYS = 7
HISTORY_SIZE = HISTORY_DAYS * QUARTERS_PER_DAY
INPUT_SIZE = HISTORY_SIZE + len(CALENDAR_FEATURES)
OUTPUT_SIZE = QUARTERS_PER_DAY
PERIODS = ("train", "validation", "test")


@dataclass(frozen=True)
class DaySamples:
    """Samples of one household in kW, one row per day that is forecast."""

    days: pd.DatetimeIndex
    history: np.ndarray  # (n, 672) the 7 days before, oldest value first
    calendar: np.ndarray  # (n, number of calendar features) for the day itself
    target: np.ndarray  # (n, 96)

    def __len__(self) -> int:
        return len(self.days)

    def between(self, first: date, last: date) -> DaySamples:
        """The samples whose day lies in ``first`` .. ``last`` (both included)."""
        keep = np.asarray((self.days >= pd.Timestamp(first)) & (self.days <= pd.Timestamp(last)))
        return DaySamples(
            self.days[keep], self.history[keep], self.calendar[keep], self.target[keep]
        )


def daily_values(frame: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """The days in a household table and its net load as a matrix of days x 96."""
    stamps = pd.DatetimeIndex(frame["timestamp"])
    step = pd.Timedelta(minutes=15)
    if len(stamps) % QUARTERS_PER_DAY or stamps[0] != stamps[0].normalize():
        raise ValueError("the series must hold whole days that start at midnight")
    if len(stamps) > 1 and not (stamps[1:] - stamps[:-1] == step).all():
        raise ValueError("the series must have one value per quarter-hour")
    values = frame["net_load_kw"].to_numpy(dtype=np.float32)
    return stamps[::QUARTERS_PER_DAY], values.reshape(-1, QUARTERS_PER_DAY)


def make_samples(frame: pd.DataFrame, history_days: int = HISTORY_DAYS) -> DaySamples:
    """All samples that can be made from the table of one household."""
    days, daily = daily_values(frame)
    count = len(days) - history_days
    if count < 1:
        raise ValueError(f"at least {history_days + 1} days are needed to make a sample")
    history = np.stack([daily[i : i + history_days].reshape(-1) for i in range(count)])
    forecast_days = days[history_days:]
    return DaySamples(
        forecast_days, history, calendar_features(forecast_days), daily[history_days:].copy()
    )


@dataclass(frozen=True)
class Scaler:
    """Mean and standard deviation of the net load of one household, in kW."""

    mean: float
    std: float

    @classmethod
    def fit(cls, values: np.ndarray) -> Scaler:
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("the scaling needs at least one reading and no missing values")
        mean, std = float(values.mean()), float(values.std())
        # a constant series is only shifted, not divided by (almost) zero
        return cls(mean, std if std > 1e-6 else 1.0)

    def scale(self, values: np.ndarray) -> np.ndarray:
        return ((np.asarray(values) - self.mean) / self.std).astype(np.float32)

    def unscale(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values) * self.std + self.mean).astype(np.float32)


@dataclass(frozen=True)
class HouseholdData:
    """What a client works with: its samples per period and its own scaling."""

    samples: dict[str, DaySamples]
    scaler: Scaler

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, split: Split) -> HouseholdData:
        stamps = pd.DatetimeIndex(frame["timestamp"])
        if stamps[-1].date() < split.test_end:
            raise ValueError(
                f"the readings stop on {stamps[-1].date()}, before the end of the test period"
            )
        periods = split.periods(stamps[0].date())
        train_end = pd.Timestamp(periods["train"][1]) + pd.Timedelta(days=1)
        scaler = Scaler.fit(frame.loc[np.asarray(stamps < train_end), "net_load_kw"].to_numpy())
        samples = make_samples(frame)
        return cls({name: samples.between(*periods[name]) for name in PERIODS}, scaler)

    @classmethod
    def from_file(cls, path: Path | str, split: Split) -> HouseholdData:
        return cls.from_frame(pd.read_parquet(path), split)

    @property
    def naive_scale(self) -> float:
        """Training-period MAE of "the same quarter-hour one week earlier", in kW.

        This is the number the MASE divides by.
        """
        train = self.samples["train"]
        week_ago = train.history[:, :QUARTERS_PER_DAY]
        # in double precision, so that the result does not depend on how numpy sums float32
        return float(np.abs(train.target.astype(np.float64) - week_ago).mean())

    def inputs(self, period: str) -> np.ndarray:
        """Model input: scaled history followed by the calendar features."""
        samples = self.samples[period]
        return np.concatenate([self.scaler.scale(samples.history), samples.calendar], axis=1)

    def targets(self, period: str) -> np.ndarray:
        """Scaled net load of the days that are forecast."""
        return self.scaler.scale(self.samples[period].target)
