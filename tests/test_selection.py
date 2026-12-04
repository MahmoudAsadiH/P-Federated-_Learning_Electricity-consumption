import pandas as pd
import pytest

from fedload.config import Selection
from fedload.data.ingest import DataError
from fedload.data.selection import select_households, selection_order

SELECTION = Selection(seed=7, federation=4, new=2, development=1)


def summary_table(per_type: int = 12, excluded=()) -> pd.DataFrame:
    rows = []
    for offset, type_key in ((0, "base"), (300, "pv")):
        for household_id in range(offset + 1, offset + per_type + 1):
            rows.append(
                {
                    "household_id": household_id,
                    "type": type_key,
                    "annual_offtake_kwh": 3000.0 + household_id,
                    "eligible": household_id not in excluded,
                }
            )
    return pd.DataFrame(rows)


def test_order_is_fixed_and_depends_on_the_seed():
    ids = list(range(1, 301))
    order = selection_order(ids, seed=2024)
    assert sorted(order) == ids
    assert order != ids
    assert order == selection_order(reversed(ids), seed=2024)
    assert order != selection_order(ids, seed=2025)


def test_a_household_keeps_its_place_when_others_drop_out():
    ids = list(range(1, 301))
    order = selection_order(ids, seed=2024)
    without = selection_order([i for i in ids if i % 10], seed=2024)
    assert without == [i for i in order if i % 10]


def test_every_type_gets_the_same_roles():
    chosen = select_households(summary_table(), SELECTION)
    counts = chosen.groupby(["type", "role"]).size().unstack("role")
    assert counts["federation"].tolist() == [4, 4]
    assert counts["new"].tolist() == [2, 2]
    assert counts["development"].tolist() == [1, 1]
    assert chosen["household_id"].is_unique
    assert set(chosen.loc[chosen["type"] == "pv", "household_id"]) <= set(range(301, 313))
    # the other columns of the summary come along
    assert (chosen["annual_offtake_kwh"] == 3000.0 + chosen["household_id"]).all()


def test_same_choice_every_time():
    first = select_households(summary_table(), SELECTION)
    second = select_households(summary_table().sample(frac=1.0, random_state=3), SELECTION)
    assert first.sort_values("household_id")["role"].tolist() == (
        second.sort_values("household_id")["role"].tolist()
    )
    assert sorted(first["household_id"]) == sorted(second["household_id"])


def test_excluded_households_are_never_chosen():
    excluded = {1, 2, 3, 301, 305}
    chosen = select_households(summary_table(excluded=excluded), SELECTION)
    assert not set(chosen["household_id"]) & excluded
    assert len(chosen) == 14


def test_too_few_usable_households():
    with pytest.raises(DataError, match="pv"):
        select_households(summary_table(excluded=set(range(301, 308))), SELECTION)
