"""Loading of the YAML configuration files."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import yaml

DEFAULT_DATA_CONFIG = Path("configs/data.yaml")


@dataclass(frozen=True)
class Split:
    """Last day of the train, validation and test period."""

    train_end: date
    validation_end: date
    test_end: date

    def __post_init__(self) -> None:
        if not self.train_end < self.validation_end < self.test_end:
            raise ValueError("split dates must be in chronological order")

    def periods(self, first_day: date) -> dict[str, tuple[date, date]]:
        """First and last day of every period, for data that starts on ``first_day``."""
        one_day = timedelta(days=1)
        return {
            "train": (first_day, self.train_end),
            "validation": (self.train_end + one_day, self.validation_end),
            "test": (self.validation_end + one_day, self.test_end),
        }


@dataclass(frozen=True)
class ExclusionRules:
    """Limits that decide whether a household is left out of the project."""

    annual_offtake_below_kwh: float = 500.0
    inactive_day_below_kwh: float = 0.2
    inactive_days_in_a_row: int = 14
    flat_days_in_a_row: int = 7
    solar_months_with_injection: int = 12
    injection_without_solar_kwh: float = 0.0


@dataclass(frozen=True)
class Selection:
    """Number of households per type for every role and the seed of the draw."""

    seed: int = 2024
    federation: int = 20
    new: int = 5
    development: int = 2


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    year: int
    timezone: str
    split: Split
    exclusion: ExclusionRules = field(default_factory=ExclusionRules)
    selection: Selection = field(default_factory=Selection)


def load_data_config(path: Path | str = DEFAULT_DATA_CONFIG) -> DataConfig:
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    split = Split(**{key: date.fromisoformat(str(value)) for key, value in raw["split"].items()})
    return DataConfig(
        raw_dir=Path(raw["raw_dir"]),
        interim_dir=Path(raw["interim_dir"]),
        processed_dir=Path(raw["processed_dir"]),
        year=int(raw["year"]),
        timezone=str(raw["timezone"]),
        split=split,
        exclusion=ExclusionRules(**raw.get("exclusion", {})),
        selection=Selection(**raw.get("selection", {})),
    )
