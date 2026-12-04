"""Loading of the YAML configuration files."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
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


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    year: int
    timezone: str
    split: Split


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
    )
