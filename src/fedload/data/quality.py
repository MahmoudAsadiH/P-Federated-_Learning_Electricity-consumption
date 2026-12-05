"""Numbers that describe the year of a household and the rules that exclude households.

The type of a household (solar panels, heat pump, electric vehicle) is one fixed
label for the whole year, but the readings do not always agree with it. Some
homes with a solar label have months without any injection (panels added,
removed or out of use during the year, or a very small installation), a few
inject without a solar label and some houses stand empty for weeks. These
households are left out, because their series does not show one household type
for the whole year.

An empty house with solar panels cannot be recognised this way: its panels keep
injecting, so its days never look inactive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fedload.config import ExclusionRules
from fedload.data.grid import RegularGrid
from fedload.data.sources import QUARTERS_PER_DAY, HouseholdType


def longest_run(mask: np.ndarray) -> np.ndarray:
    """Length of the longest run of True values in every row of a 2-D array."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.zeros((mask.shape[0], mask.shape[1] + 1), dtype=bool)
    padded[:, 1:] = mask
    position = np.arange(padded.shape[1], dtype=np.int32)
    last_false = np.maximum.accumulate(np.where(padded, 0, position), axis=1)
    return (position - last_false).max(axis=1)


def summarise(grid: RegularGrid, htype: HouseholdType, rules: ExclusionRules) -> pd.DataFrame:
    """One row per household with yearly totals and the numbers the rules look at."""
    shape = (len(grid.household_ids), grid.n_days, QUARTERS_PER_DAY)
    offtake_day = grid.offtake_kwh.reshape(shape).sum(axis=2, dtype=np.float64)
    injection_day = grid.injection_kwh.reshape(shape).sum(axis=2, dtype=np.float64)
    month_of_day = grid.times[::QUARTERS_PER_DAY].month.to_numpy()
    months_with_injection = np.zeros(shape[0], dtype=int)
    for month in range(1, 13):
        months_with_injection += injection_day[:, month_of_day == month].sum(axis=1) > 0
    inactive_day = offtake_day + injection_day < rules.inactive_day_below_kwh
    net = grid.net_load_kw()
    flat_quarters = longest_run(net[:, 1:] == net[:, :-1]) + 1
    return pd.DataFrame(
        {
            "household_id": grid.household_ids.astype(int),
            "type": htype.key,
            "solar": htype.solar,
            "heat_pump": htype.heat_pump,
            "ev": htype.ev,
            "annual_offtake_kwh": offtake_day.sum(axis=1),
            "annual_injection_kwh": injection_day.sum(axis=1),
            "months_with_injection": months_with_injection,
            "longest_inactive_days": longest_run(inactive_day),
            "longest_flat_days": flat_quarters / QUARTERS_PER_DAY,
            "mean_net_load_kw": net.mean(axis=1, dtype=np.float64),
            "min_net_load_kw": net.min(axis=1),
            "max_net_load_kw": net.max(axis=1),
            "share_negative": (net < 0).mean(axis=1),
        }
    )


def exclusion_reasons(summary: pd.DataFrame, rules: ExclusionRules) -> pd.Series:
    """The rules every household breaks, joined with ';' (empty for a usable household)."""
    solar = summary["solar"].astype(bool)
    broken_rules = {
        "low_offtake": summary["annual_offtake_kwh"] < rules.annual_offtake_below_kwh,
        "inactive_period": summary["longest_inactive_days"] >= rules.inactive_days_in_a_row,
        "flat_period": summary["longest_flat_days"] >= rules.flat_days_in_a_row,
        "solar_not_all_year": solar
        & (summary["months_with_injection"] < rules.solar_months_with_injection),
        "injection_without_solar": ~solar
        & (summary["annual_injection_kwh"] > rules.injection_without_solar_kwh),
    }
    reasons = pd.Series("", index=summary.index, dtype=object)
    for name, broken in broken_rules.items():
        reasons = reasons.where(~broken, reasons + ";" + name)
    return reasons.str.lstrip(";")


def assess(grid: RegularGrid, htype: HouseholdType, rules: ExclusionRules) -> pd.DataFrame:
    """Summary of every household with the columns ``excluded_for`` and ``eligible``."""
    summary = summarise(grid, htype, rules)
    summary["excluded_for"] = exclusion_reasons(summary, rules)
    summary["eligible"] = summary["excluded_for"] == ""
    return summary
