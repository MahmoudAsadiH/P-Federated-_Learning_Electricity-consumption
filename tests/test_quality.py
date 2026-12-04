import numpy as np
import pandas as pd

from conftest import make_grid
from fedload.config import ExclusionRules
from fedload.data.quality import assess, longest_run
from fedload.data.sources import TYPE_BY_KEY

RULES = ExclusionRules()
DAY = 96


def days(grid, first: str, last: str) -> np.ndarray:
    """Positions on the grid of all quarter-hours from day ``first`` up to day ``last``."""
    end = pd.Timestamp(last) + pd.Timedelta(days=1)
    return np.flatnonzero((grid.times >= pd.Timestamp(first)) & (grid.times < end))


def reasons(grid, type_key: str) -> dict[int, str]:
    summary = assess(grid, TYPE_BY_KEY[type_key], RULES)
    assert (summary["eligible"] == (summary["excluded_for"] == "")).all()
    return dict(zip(summary["household_id"], summary["excluded_for"], strict=True))


def test_longest_run():
    mask = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1, 1],
            [0, 1, 1, 0, 1, 0],
        ],
        dtype=bool,
    )
    assert longest_run(mask).tolist() == [0, 6, 3, 2]


def test_normal_households_are_usable():
    assert reasons(make_grid([1, 2, 3]), "base") == {1: "", 2: "", 3: ""}
    assert reasons(make_grid([4, 5], solar=True), "hp_pv") == {4: "", 5: ""}


def test_summary_numbers():
    grid = make_grid([1, 2], solar=True)
    summary = assess(grid, TYPE_BY_KEY["ev_pv"], RULES).set_index("household_id")
    assert summary["type"].tolist() == ["ev_pv", "ev_pv"]
    assert summary["solar"].all() and summary["ev"].all() and not summary["heat_pump"].any()
    np.testing.assert_allclose(
        summary["annual_offtake_kwh"], grid.offtake_kwh.sum(axis=1, dtype=np.float64)
    )
    np.testing.assert_allclose(
        summary["annual_injection_kwh"], grid.injection_kwh.sum(axis=1, dtype=np.float64)
    )
    assert (summary["months_with_injection"] == 12).all()
    assert (summary["longest_inactive_days"] == 0).all()
    np.testing.assert_allclose(summary["share_negative"], (grid.net_load_kw() < 0).mean(axis=1))


def test_house_that_is_hardly_used():
    grid = make_grid([1, 2])
    grid.offtake_kwh[1] *= 0.05  # about 450 kWh in the year
    assert reasons(grid, "base") == {1: "", 2: "low_offtake"}


def test_empty_house():
    grid = make_grid([1, 2, 3])
    # almost nothing for 14 days, but the value still moves
    grid.offtake_kwh[0, days(grid, "2024-05-06", "2024-05-19")] = np.tile(
        np.float32([0.0001, 0.0002]), 14 * DAY // 2
    )
    # 13 such days are still accepted
    grid.offtake_kwh[1, days(grid, "2024-05-06", "2024-05-18")] = np.tile(
        np.float32([0.0001, 0.0002]), 13 * DAY // 2
    )
    assert reasons(grid, "base") == {1: "inactive_period", 2: "", 3: ""}


def test_flat_week():
    grid = make_grid([1, 2])
    # a constant 0.2 kW for a week: the house uses power, but nothing happens
    grid.offtake_kwh[0, days(grid, "2024-08-05", "2024-08-11")] = 0.05
    # six days of the same value are accepted
    grid.offtake_kwh[1, days(grid, "2024-08-05", "2024-08-10")] = 0.05
    assert reasons(grid, "base") == {1: "flat_period", 2: ""}


def test_house_without_any_use_breaks_two_rules():
    grid = make_grid([1])
    grid.offtake_kwh[0, days(grid, "2024-02-01", "2024-02-29")] = 0.0
    assert reasons(grid, "hp") == {1: "inactive_period;flat_period"}


def test_solar_panels_installed_during_the_year():
    grid = make_grid([1, 2], solar=True)
    grid.injection_kwh[0, days(grid, "2024-01-01", "2024-03-31")] = 0.0
    summary = assess(grid, TYPE_BY_KEY["pv"], RULES).set_index("household_id")
    assert summary["months_with_injection"].tolist() == [9, 12]
    assert summary["excluded_for"].tolist() == ["solar_not_all_year", ""]


def test_injection_without_solar_label():
    grid = make_grid([1, 2])
    grid.injection_kwh[0, days(grid, "2024-06-01", "2024-06-30")] = 0.1
    assert reasons(grid, "ev") == {1: "injection_without_solar", 2: ""}
