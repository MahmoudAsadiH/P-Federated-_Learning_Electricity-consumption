"""Choice of the households that are used in the project.

The same number of usable households is taken from every household type: some
for the federation, some that are kept apart as "new" households and a few for
choosing the forecasting model.

The order in which households are taken is pseudo-random but fixed: they are
sorted on a hash of the seed and their id. The choice does not depend on the
version of a library, and a household keeps its place when other households
are excluded.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import pandas as pd

from fedload.config import Selection
from fedload.data.ingest import DataError

ROLES = ("federation", "new", "development")


def selection_order(household_ids: Iterable[int], seed: int) -> list[int]:
    """The households in the order in which they are taken."""

    def position(household_id: int) -> str:
        return hashlib.sha256(f"{seed}:{household_id}".encode()).hexdigest()

    return sorted((int(household_id) for household_id in household_ids), key=position)


def select_households(summary: pd.DataFrame, selection: Selection) -> pd.DataFrame:
    """The chosen households of every type in ``summary`` with their ``role``.

    ``summary`` comes from ``fedload.data.quality.assess``; only households
    marked as eligible can be chosen.
    """
    roles = [role for role in ROLES for _ in range(getattr(selection, role))]
    chosen = []
    for type_key in summary["type"].unique():
        usable = summary[(summary["type"] == type_key) & summary["eligible"]]
        order = selection_order(usable["household_id"], selection.seed)
        if len(order) < len(roles):
            raise DataError(
                f"type '{type_key}': {len(order)} usable households, {len(roles)} needed"
            )
        picked = usable.set_index("household_id").loc[order[: len(roles)]].reset_index()
        picked.insert(1, "role", roles)
        chosen.append(picked)
    return pd.concat(chosen, ignore_index=True)
