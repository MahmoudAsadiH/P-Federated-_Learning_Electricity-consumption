"""Tables that summarise the results of several households.

A results table has one row per household and variant, with the columns
``household_id``, ``type``, ``variant`` and the measures of
``fedload.evaluation.metrics``.

A measure that is not a number for one household (a forecast that went wrong,
for example) is not left out silently: the mean and the median of that variant
become NaN as well, so the tables never describe fewer households than they
say.
"""

from __future__ import annotations

import pandas as pd

from fedload.evaluation.metrics import METRICS


def mean(values: pd.Series) -> float:
    return values.mean(skipna=False)


def median(values: pd.Series) -> float:
    return values.median(skipna=False)


def overall(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and median over the households of every measure, per variant."""
    table = results.groupby("variant", sort=False)[list(METRICS)].agg([mean, median])
    table.insert(0, ("households", ""), results.groupby("variant", sort=False).size())
    return table


def by_type(results: pd.DataFrame, metric: str = "mae") -> pd.DataFrame:
    """Mean of one measure per household type (rows) and variant (columns)."""
    return results.groupby(["type", "variant"], sort=False)[metric].agg(mean).unstack("variant")


def share_better(results: pd.DataFrame, variant: str, reference: str, metric: str = "mae") -> float:
    """Part of the households for which ``variant`` has a lower error than ``reference``.

    An equal error does not count as lower. Both variants need a value for every
    household in the table.
    """
    wide = results.pivot(index="household_id", columns="variant", values=metric)
    pair = wide[[variant, reference]]
    if pair.isna().to_numpy().any():
        raise ValueError(f"{metric} of {variant} or {reference} is missing for some households")
    return float((pair[variant] < pair[reference]).mean())
