from datetime import date
from pathlib import Path

import pytest

from fedload.config import Split, load_data_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


def test_data_config_has_the_agreed_test_period():
    config = load_data_config(CONFIG)
    assert config.year == 2024
    assert config.timezone == "Europe/Brussels"
    # the test period of the project is 15 November - 31 December 2024
    assert config.split.validation_end == date(2024, 11, 14)
    assert config.split.test_end == date(2024, 12, 31)
    assert config.split.train_end < config.split.validation_end


def test_split_dates_must_be_ordered():
    with pytest.raises(ValueError):
        Split(date(2024, 11, 14), date(2024, 9, 30), date(2024, 12, 31))


def test_data_config_has_the_agreed_number_of_households():
    selection = load_data_config(CONFIG).selection
    # 8 household types: 160 in the federation, 40 new households, 16 for development
    assert 8 * selection.federation == 160
    assert 8 * selection.new == 40
    assert 8 * selection.development == 16
