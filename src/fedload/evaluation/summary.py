"""Tables that summarise the results of several households.

A results table has one row per household and variant, with the columns
``household_id``, ``type``, ``variant`` and the measures of
``fedload.evaluation.metrics``.
"""

from __future__ import annotations

import pandas as pd

from fedload.evaluation.metrics import METRICS


def overall(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and median over the households of every measure, per variant."""
    table = results.groupby("variant", sort=False)[list(METRICS)].agg(["mean", "median"])
    table.insert(0, ("households", ""), results.groupby("variant", sort=False).size())
    return table


def by_type(results: pd.DataFrame, metric: str = "mae") -> pd.DataFrame:
    """Mean of one measure per household type (rows) and variant (columns)."""
    return results.pivot_table(
        index="type", columns="variant", values=metric, aggfunc="mean", sort=False
    )


def share_better(results: pd.DataFrame, variant: str, reference: str, metric: str = "mae") -> float:
    """Part of the households for which ``variant`` has a lower error than ``reference``."""
    wide = results.pivot(index="household_id", columns="variant", values=metric)
    return float((wide[variant] < wide[reference]).mean())
