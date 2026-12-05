from datetime import date
from pathlib import Path

import pytest

from fedload.config import ExclusionRules, Split, load_data_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


def test_data_config_has_the_agreed_test_period():
    config = load_data_config(CONFIG)
    assert config.year == 2024
    assert config.timezone == "Europe/Brussels"
    # training until 30 September, validation until 14 November,
    # the test period of the project is 15 November - 31 December 2024
    assert config.split.train_end == date(2024, 9, 30)
    assert config.split.validation_end == date(2024, 11, 14)
    assert config.split.test_end == date(2024, 12, 31)


def test_split_dates_must_be_ordered():
    with pytest.raises(ValueError):
        Split(date(2024, 11, 14), date(2024, 9, 30), date(2024, 12, 31))


def test_data_config_has_the_agreed_number_of_households():
    selection = load_data_config(CONFIG).selection
    # 8 household types: 160 in the federation, 40 new households, 16 for development
    assert 8 * selection.federation == 160
    assert 8 * selection.new == 40
    assert 8 * selection.development == 16
    assert selection.seed == 2024


def test_data_config_has_the_documented_exclusion_limits():
    assert load_data_config(CONFIG).exclusion == ExclusionRules(
        annual_offtake_below_kwh=500,
        inactive_day_below_kwh=0.2,
        inactive_days_in_a_row=14,
        flat_days_in_a_row=7,
        solar_months_with_injection=12,
        injection_without_solar_kwh=0.0,
    )
