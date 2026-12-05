import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest
import yaml

from fedload.data.calendar import CALENDAR_FEATURES
from fedload.experiments import model_selection
from fedload.experiments.common import load_households, model_metrics
from fedload.experiments.model_selection import (
    LEARNING_RATES,
    LEVEL,
    MODES,
    SEEDS,
    START,
    STEPS,
    YEAR,
    Step,
    Trainer,
    choose,
    clearly_better,
    columns_of,
    kept_errors,
    lowest,
    naive_results,
    report,
    search,
    summarise,
    train_and_score,
    wilcoxon_p,
)
from fedload.experiments.naive import evaluate_naive
from fedload.models.network import KINDS, NetworkConfig
from fedload.models.reference import train_central, train_local
from fedload.models.settings import Setting, load_settings
from fedload.models.training import TrainConfig

QUICK = Setting(NetworkConfig(hidden=(8,)), TrainConfig(epochs=2, patience=2))


# ---------------------------------------------------------------- the rule that chooses

# errors of eight households
BASE = np.array([0.40, 0.20, 0.31, 0.90, 0.55, 0.12, 0.25, 0.60])
# a lower mean, but only through the fourth household: the others are a little worse
ONE_HOUSEHOLD = BASE + 0.002 * np.arange(1, 9)
ONE_HOUSEHOLD[3] = 0.40


def test_p_value_is_small_when_every_household_has_a_lower_error():
    first = [0.40, 0.20, 0.31, 0.90, 0.55, 0.12]
    second = [value + 0.01 * (number + 1) for number, value in enumerate(first)]
    # six households and all of them lower: one of the 2 ** 6 ways to give the signs
    assert wilcoxon_p(first, second) == pytest.approx(1 / 64)
    assert wilcoxon_p(second, first) == pytest.approx(1.0)


def test_p_value_looks_at_the_size_of_the_differences_too():
    lower = [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30]
    # two households are worse: with small differences this matters less than with large ones
    small = np.array(lower) + [0.10, 0.11, 0.12, 0.13, 0.14, 0.15, -0.01, -0.02]
    large = np.array(lower) + [0.10, 0.11, 0.12, 0.13, 0.14, 0.15, -0.16, -0.17]
    assert wilcoxon_p(lower, small) < wilcoxon_p(lower, large)
    # the ranks 1 and 2 are negative, together 3. Five of the 2 ** 8 ways to give the signs
    # have a negative sum of at most 3: none, 1, 2, 3 and 1 with 2
    assert wilcoxon_p(lower, small) == pytest.approx(5 / 256)


def test_households_with_the_same_error_are_left_out_of_the_test():
    first = [0.40, 0.20, 0.30, 0.90, 0.50, 0.10, 0.70, 0.80]
    second = [0.40, 0.20, 0.31, 0.92, 0.53, 0.14, 0.75, 0.86]  # two the same, six higher
    assert wilcoxon_p(first, second) == pytest.approx(1 / 64)
    assert wilcoxon_p(first, first) == 1.0
    with pytest.raises(ValueError, match="per household"):
        wilcoxon_p(first, second[:-1])


def test_clearly_better_needs_the_households_and_not_only_the_mean():
    assert clearly_better(BASE - 0.001, BASE)  # a little lower, but for every household
    assert not clearly_better(BASE, BASE - 0.001)
    assert ONE_HOUSEHOLD.mean() < BASE.mean()
    assert not clearly_better(ONE_HOUSEHOLD, BASE)
    assert not clearly_better(BASE, BASE)


def test_clear_difference_is_the_two_sided_test_at_five_percent():
    assert LEVEL == 0.05
    five = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    assert not clearly_better(five - 0.1, five)  # one-sided 1/32, two-sided 1/16
    six = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    assert clearly_better(six - 0.1, six)  # one-sided 1/64, two-sided 1/32


def test_best_candidate_is_kept_when_it_is_clearly_better_than_the_simpler_ones():
    scores = {"simple": BASE, "middle": BASE - 0.01, "complex": BASE - 0.02}
    assert lowest(scores) == "complex"
    assert choose(scores) == "complex"


def test_simpler_candidate_is_kept_when_the_best_is_not_clearly_better():
    best = BASE - 0.02
    scores = {
        "simple": BASE,  # clearly worse than the best
        # a little worse than the best on average, but better for three households
        "middle": best + 0.001 * np.array([1, -2, 3, -4, 5, -6, 7, 8]),
        "complex": best,
    }
    assert lowest(scores) == "complex"
    assert choose(scores) == "middle"
    assert choose(scores, simplest_first=False) == "complex"


def test_first_candidate_is_kept_when_nothing_is_clearly_better():
    scores = {"simple": BASE, "complex": ONE_HOUSEHOLD}
    assert lowest(scores) == "complex"
    assert choose(scores) == "simple"


def test_candidate_after_the_best_one_is_never_kept():
    scores = {"simple": BASE, "best": BASE - 0.02, "more complex": BASE - 0.019}
    assert choose(scores) == "best"


def test_without_the_preference_for_simple_the_lowest_mean_wins():
    scores = {"first": [0.40, 0.50, 0.42], "second": [0.43, 0.44, 0.43]}
    assert choose(scores, simplest_first=False) == "second"
    assert choose({"first": [0.4, 0.4], "second": [0.4, 0.4]}, simplest_first=False) == "first"


def test_choosing_needs_a_candidate():
    with pytest.raises(ValueError):
        choose({})
    with pytest.raises(ValueError):
        lowest({})


# ---------------------------------------------------------------- settings and steps


def test_columns_of_a_setting_name_what_the_search_changes():
    setting = START.changed(kind="cnn", hidden=(16, 8), drop_features=("year_sin", "year_cos"))
    columns = columns_of(setting)
    assert columns["kind"] == "cnn" and columns["hidden"] == "16+8"
    assert columns["drop_features"] == "year_sin+year_cos"
    changed_by_steps = {
        name for step in STEPS for changes in step.candidates.values() for name in changes
    }
    assert changed_by_steps | {"learning_rate"} == set(columns)


def test_every_candidate_of_every_step_is_a_valid_setting():
    for step in STEPS:
        settings = [START.changed(**changes) for changes in step.candidates.values()]
        assert len(set(settings)) == len(settings), step.name  # no candidate twice


def test_steps_cover_what_has_to_be_decided():
    steps = {step.name: step for step in STEPS}
    assert list(steps) == ["target and loss", "network", "calendar features", "regularisation"]

    first = [START.changed(**changes) for changes in steps["target and loss"].candidates.values()]
    assert {setting.network.baseline for setting in first} == {
        "none",
        "mean_7_days",
        "median_7_days",
    }
    assert {setting.training.loss for setting in first} == {"l1", "huber", "mse"}
    assert len(first) == 9
    assert not steps["target and loss"].simplest_first

    networks = [
        START.changed(**changes).network for changes in steps["network"].candidates.values()
    ]
    assert {network.kind for network in networks} == set(KINDS)
    assert networks[0].hidden == ()  # the linear model is the simplest candidate
    assert START.network in networks

    features = [
        changes["drop_features"] for changes in steps["calendar features"].candidates.values()
    ]
    assert features[0] == CALENDAR_FEATURES and features[-1] == ()
    assert [len(dropped) for dropped in features] == sorted(map(len, features), reverse=True)

    regularisation = list(steps["regularisation"].candidates.values())
    assert regularisation[0] == {"weight_decay": 0.0, "dropout": 0.0}
    assert all(step.simplest_first for step in STEPS[1:])


def test_candidates_outside_the_plan_are_references():
    steps = {step.name: step for step in STEPS}
    # a linear model has no layer before the output layer; the plan names calendar features
    assert steps["network"].reference == ("linear",)
    assert steps["calendar features"].reference == ("none",)
    assert steps["target and loss"].reference == () and steps["regularisation"].reference == ()


def test_step_checks_its_references():
    candidates = {"small": {"hidden": (8,)}, "large": {"hidden": (64,)}}
    assert Step("size", candidates, reference=("small",)).reference == ("small",)
    with pytest.raises(ValueError, match="tiny"):
        Step("size", candidates, reference=("tiny",))
    with pytest.raises(ValueError, match="can be kept"):
        Step("size", candidates, reference=("small", "large"))


def test_search_uses_three_seeds_and_a_range_of_learning_rates():
    assert len(SEEDS) == 3 and len(set(SEEDS)) == 3
    assert (
        list(LEARNING_RATES) == sorted(LEARNING_RATES)
        and START.training.learning_rate in LEARNING_RATES
    )
    assert MODES == ("local", "central")


# ---------------------------------------------------------------- training one setting


@pytest.fixture(scope="module")
def households(prepared):
    config, _ = prepared
    return load_households(config, "development")


def test_local_training_gives_every_household_its_own_model(households):
    rows = pd.DataFrame(train_and_score(households, QUICK, "local", seed=1))
    assert len(rows) == len(households) * 2
    assert set(rows["period"]) == {"validation", "test"}
    assert list(rows["household_id"].unique()) == [
        household.household_id for household in households
    ]

    training = replace(QUICK.training, seed=1)
    model, result = train_local(households[3].data, QUICK.network, training)
    row = rows[(rows["household_id"] == households[3].household_id) & (rows["period"] == "test")]
    assert row["mae"].item() == model_metrics(model, households[3], "test")["mae"]
    assert row["epochs"].item() == result.best_epoch
    assert rows["seconds"].nunique() == 1  # the time of the whole run


def test_central_training_gives_all_households_the_same_model(households):
    rows = pd.DataFrame(train_and_score(households, QUICK, "central", seed=1))
    assert len(rows) == len(households) * 2
    assert rows["epochs"].nunique() == 1

    training = replace(QUICK.training, seed=1)
    model, _ = train_central([household.data for household in households], QUICK.network, training)
    for household in (households[0], households[-1]):
        row = rows[
            (rows["household_id"] == household.household_id) & (rows["period"] == "validation")
        ]
        assert row["mae"].item() == model_metrics(model, household, "validation")["mae"]


def test_runs_repeat_with_the_seed_and_differ_between_seeds_and_modes(households):
    def errors(mode, seed):
        return [row["mae"] for row in train_and_score(households, QUICK, mode, seed)]

    assert errors("local", 1) == errors("local", 1)
    assert errors("local", 1) != errors("local", 2)
    assert errors("local", 1) != errors("central", 1)
    with pytest.raises(ValueError, match="mode"):
        train_and_score(households, QUICK, "federated", 1)


def test_naive_results_are_those_of_the_naive_experiment(prepared, households):
    config, _ = prepared
    naive = naive_results(households)
    assert len(naive) == len(households) * 2 * 4
    for period in ("validation", "test"):
        expected = evaluate_naive(config, "development", period)
        ours = naive[naive["period"] == period]
        merged = ours.merge(
            expected, left_on=["household_id", "forecast"], right_on=["household_id", "variant"]
        )
        assert len(merged) == len(expected)
        np.testing.assert_array_equal(merged["mae_x"], merged["mae_y"])


# ---------------------------------------------------------------- numbers of a setting


def seed_table(validation, test, epochs=4, seconds=2.0):
    """Rows of one seed for two households (1 and 2)."""
    rows = []
    for household_id, value in zip((1, 2), validation, strict=True):
        rows.append({"household_id": household_id, "period": "validation", "mae": value})
    for household_id, value in zip((1, 2), test, strict=True):
        rows.append({"household_id": household_id, "period": "test", "mae": value})
    return pd.DataFrame(rows).assign(epochs=epochs, seconds=seconds)


NAIVE = pd.Series(
    [0.50, 1.00, 0.60, 1.20],
    index=pd.MultiIndex.from_tuples(
        [("validation", 2), ("validation", 1), ("test", 2), ("test", 1)],
        names=["period", "household_id"],
    ),
)


def test_summary_of_a_setting_over_its_seeds():
    per_seed = {
        0: seed_table(validation=(0.90, 0.50), test=(1.30, 0.50), epochs=4, seconds=2.0),
        1: seed_table(validation=(0.70, 0.50), test=(1.10, 0.70), epochs=8, seconds=4.0),
    }
    numbers = summarise(per_seed, NAIVE)
    # mean over the households per seed: 0.70 and 0.60 in the validation period
    assert numbers["validation_mae"] == pytest.approx(0.65)
    assert numbers["validation_min"] == pytest.approx(0.60)
    assert numbers["validation_max"] == pytest.approx(0.70)
    assert numbers["test_mae"] == pytest.approx(0.90)
    # household 1: 0.80 against 1.00 (better), household 2: 0.50 against 0.50 (equal is not better)
    assert numbers["validation_better"] == 0.5
    # household 1: 1.20 against 1.20 (not better), household 2: 0.60 against 0.60 (not better)
    assert numbers["test_better"] == 0.0
    assert numbers["epochs"] == 6.0
    assert numbers["seconds"] == 3.0
    # per household in the validation period, mean over the seeds
    assert numbers["household_scores"].to_dict() == pytest.approx({1: 0.80, 2: 0.50})


def test_model_that_stayed_the_naive_forecast_is_not_counted_as_better():
    naive = NAIVE.copy()
    # household 1 differs from the naive forecast by rounding only, household 2 is really lower
    per_seed = {
        0: seed_table(
            validation=(naive["validation", 1] - 1e-7, naive["validation", 2] - 1e-4),
            test=(naive["test", 1] + 1e-7, naive["test", 2] - 1e-4),
        )
    }
    numbers = summarise(per_seed, naive)
    assert numbers["validation_better"] == 0.5
    assert numbers["test_better"] == 0.5


def test_summary_needs_the_reference_for_every_household():
    per_seed = {0: seed_table(validation=(0.9, 0.5), test=(1.3, 0.5))}
    with pytest.raises(ValueError, match="missing"):
        summarise(per_seed, NAIVE.drop(("test", 2)))


# ---------------------------------------------------------------- the search

HOUSEHOLDS = tuple(range(1, 9))


def invented_error(setting: Setting, mode: str, household: int) -> float:
    """An error that depends on the setting in a known way, instead of real training.

    Every household likes a correction on the median, the absolute error and
    a dense network with 64 units. The linear model and the network without
    calendar features are better still. Local training likes the lowest
    learning rate, central training the highest and dropout of 0.3. Leaving
    out the time of the year lowers the mean error, but only through household
    8: for the other households it is a little worse.
    """
    network, training = setting.network, setting.training
    error = 1.0 + 0.1 * household + (2.0 if mode == "central" else 0.0)
    error -= 0.20 * (network.baseline == "median_7_days")
    error -= 0.01 * (training.loss == "l1")
    error -= 0.10 * (network.kind == "mlp" and network.hidden == (64,))
    error -= 0.15 * (network.hidden == ())
    error -= 0.08 * (network.drop_features == CALENDAR_FEATURES)
    if network.drop_features == YEAR:
        error += -0.5 if household == 8 else 0.002
    if mode == "local":
        error -= 0.05 * (training.learning_rate == min(LEARNING_RATES))
    else:
        error -= 0.05 * (training.learning_rate == max(LEARNING_RATES))
        error -= 0.03 * (network.dropout == 0.3)
    return error


class InventedTraining:
    def __init__(self):
        self.asked = []
        self.done = {}

    def __call__(self, tasks):
        self.asked.append(list(tasks))
        result = {}
        for setting, mode, seed in tasks:
            result[setting, mode, seed] = [
                {
                    "household_id": household,
                    "type": "pv" if household % 2 else "base",
                    "period": period,
                    "mae": invented_error(setting, mode, household) + 0.004 * seed,
                    "epochs": 5,
                    "seconds": 1.0,
                }
                for household in HOUSEHOLDS
                for period in ("validation", "test")
            ]
        self.done.update(result)
        return result


# the naive forecast lies between the errors of local and of central training
REFERENCE = pd.DataFrame(
    [
        {
            "household_id": household,
            "type": "pv" if household % 2 else "base",
            "period": period,
            "mae": 1.9,
        }
        for household in HOUSEHOLDS
        for period in ("validation", "test")
    ]
)

MEDIAN_L1 = "correction on the 7-day median, absolute error"


@pytest.fixture(scope="module")
def invented():
    """The whole search with invented errors: training, the two tables and the kept settings."""
    train = InventedTraining()
    return train, *search(train, REFERENCE)


def test_search_keeps_one_network_for_both_ways_of_training(invented):
    _, summary, choices, kept = invented

    network = NetworkConfig(
        hidden=(64,),
        baseline="median_7_days",
        dropout=0.3,
        drop_features=("school_holiday", "year_sin", "year_cos"),
    )
    assert kept["local"].network == kept["central"].network == network
    # only the learning rate differs between the ways of training
    assert kept["local"].training == replace(START.training, learning_rate=min(LEARNING_RATES))
    assert kept["central"].training == replace(START.training, learning_rate=max(LEARNING_RATES))

    kept_candidates = choices[choices["kept"]].set_index("step")["candidate"].to_dict()
    assert kept_candidates == {
        "target and loss": MEDIAN_L1,
        "network": "dense 64",
        # leaving out the time of the year has the lowest mean, but not clearly: the first stays
        "calendar features": "weekday, public holiday",
        # dropout helps central training only; that is enough for the mean of the two
        "regularisation": "dropout 0.3",
    }


def test_references_are_never_kept_however_good_they_are(invented):
    _, _, choices, kept = invented
    references = choices[choices["reference"]].set_index("step")
    assert references["candidate"].to_dict() == {"network": "linear", "calendar features": "none"}
    assert not references["kept"].any()
    for step, row in references.iterrows():
        others = choices[(choices["step"] == step) & ~choices["reference"]]
        assert row["validation_mae"] < others["validation_mae"].min()
        # the best candidate that can be kept is not better than the reference
        assert row["p_value"] > 0.5
    assert kept["local"].network.hidden == (64,)


def test_tables_of_the_search(invented):
    _, summary, choices, _ = invented

    # one row per step, candidate, way of training and learning rate
    assert list(summary["step"].unique()) == [step.name for step in STEPS]
    by_candidate = summary.groupby(["step", "mode", "candidate"])
    assert (by_candidate.size() == len(LEARNING_RATES)).all()
    assert (by_candidate["best_rate"].sum() == 1).all()
    # one candidate is kept per step, with one learning rate for every way of training
    assert (summary.groupby(["step", "mode"])["kept"].sum() == 1).all()
    assert summary[summary["kept"]]["best_rate"].all()
    assert (summary[summary["kept"]].groupby("step")["candidate"].nunique() == 1).all()
    best = summary[summary["best_rate"]]
    assert set(best.loc[best["mode"] == "local", "learning_rate"]) == {min(LEARNING_RATES)}
    assert set(best.loc[best["mode"] == "central", "learning_rate"]) == {max(LEARNING_RATES)}

    # one row per step and candidate
    assert len(choices) == sum(len(step.candidates) for step in STEPS)
    assert (choices.groupby("step")["kept"].sum() == 1).all()
    row = choices[choices["candidate"] == MEDIAN_L1].iloc[0]
    assert row["local_learning_rate"] == min(LEARNING_RATES)
    assert row["central_learning_rate"] == max(LEARNING_RATES)
    # mean over the households of 1 + 0.1 * household is 1.45; the seeds add 0.004 on average
    assert row["local_validation_mae"] == pytest.approx(1.45 - 0.20 - 0.01 - 0.05 + 0.004)
    assert row["central_test_mae"] == pytest.approx(3.45 - 0.20 - 0.01 - 0.05 + 0.004)
    assert row["validation_mae"] == pytest.approx(
        (row["local_validation_mae"] + row["central_validation_mae"]) / 2
    )
    assert row["test_mae"] == pytest.approx((row["local_test_mae"] + row["central_test_mae"]) / 2)
    assert row["weights"] == 683 * 128 + 128 + 128 * 96 + 96
    assert row["local_test_better"] == 1.0 and row["central_test_better"] == 0.0


def test_p_value_compares_every_candidate_with_the_best_one_of_its_step(invented):
    _, _, choices, _ = invented
    for step in STEPS:
        part = choices[choices["step"] == step.name].set_index("candidate")
        selectable = part[~part["reference"]]
        best = selectable["validation_mae"].idxmin()
        assert part["p_value"].isna().sum() == 1 and np.isnan(part.loc[best, "p_value"])

    network = choices[choices["step"] == "network"].set_index("candidate")
    # dense 64 is better for all eight households: one of the 2 ** 8 ways to give the signs
    assert network.loc["dense 32", "p_value"] == pytest.approx(1 / 256)
    features = choices[choices["step"] == "calendar features"].set_index("candidate")
    # lower for household 8 only, by more than the others lose
    assert features.loc["weekday, public and school holiday", "kept"] == np.False_
    assert np.isnan(features.loc["weekday, public and school holiday", "p_value"])
    assert features.loc["weekday, public holiday", "p_value"] > LEVEL / 2


def test_search_builds_every_step_on_what_was_kept_before(invented):
    train = invented[0]
    assert len(train.asked) == len(STEPS)

    def settings(step):
        return {setting for setting, _, _ in train.asked[step]}

    # the second step tries networks on top of the target and loss of the first step
    assert {setting.network.baseline for setting in settings(1)} == {"median_7_days"}
    assert {setting.training.loss for setting in settings(1)} == {"l1"}
    # the later steps keep the network of the second step
    assert {setting.network.hidden for setting in settings(2)} == {(64,)}
    assert {setting.network.hidden for setting in settings(3)} == {(64,)}
    assert {setting.network.drop_features for setting in settings(3)} == {("school_holiday", *YEAR)}
    # every setting is trained in both ways, with every seed and every learning rate
    first = train.asked[0]
    assert len(first) == len(set(first)) == 9 * len(LEARNING_RATES) * len(SEEDS) * len(MODES)
    assert {seed for _, _, seed in first} == set(SEEDS)
    assert {mode for _, mode, _ in first} == set(MODES)
    assert {setting.training.learning_rate for setting, _, _ in first} == set(LEARNING_RATES)


def test_dropout_is_not_tried_for_a_linear_model():
    steps = (
        Step("network", {"linear": {"hidden": ()}}),
        Step(
            "regularisation",
            {"none": {"dropout": 0.0}, "dropout 0.1": {"dropout": 0.1}},
        ),
    )
    train = InventedTraining()
    _, choices, kept = search(train, REFERENCE, steps)
    assert {setting.network.dropout for setting, _, _ in train.asked[1]} == {0.0}
    assert list(choices["candidate"]) == ["linear", "none"]
    assert kept["local"].network.hidden == ()


def test_search_with_other_steps_seeds_and_rates():
    steps = (Step("size", {"small": {"hidden": (8,)}, "large": {"hidden": (64,)}}),)
    summary, choices, kept = search(
        InventedTraining(),
        REFERENCE,
        steps,
        QUICK,
        modes=("central",),
        seeds=(0, 1),
        learning_rates=(1e-3,),
    )
    assert len(summary) == 2 and set(summary["mode"]) == {"central"}
    assert kept == {"central": QUICK.changed(hidden=(64,), learning_rate=1e-3)}
    assert summary.loc[summary["kept"], "weights"].item() == 683 * 64 + 64 + 64 * 96 + 96
    assert summary["validation_min"].tolist() == pytest.approx([3.44, 3.34])
    assert summary["validation_max"].tolist() == pytest.approx([3.444, 3.344])
    assert list(choices["kept"]) == [False, True]
    assert "local_learning_rate" not in choices and "central_learning_rate" in choices
    assert choices["validation_mae"].tolist() == pytest.approx([3.442, 3.342])


def test_search_counts_the_households_that_beat_the_reference(invented):
    summary = invented[1]
    # the invented errors of local training lie below the reference of 1.9, the others above
    assert (summary.loc[summary["mode"] == "local", "validation_better"] == 1.0).all()
    assert (summary.loc[summary["mode"] == "central", "test_better"] == 0.0).all()


def test_errors_of_the_kept_settings_per_household(invented):
    train, _, _, kept = invented
    errors = kept_errors(train.done, kept, REFERENCE)
    assert list(errors.columns) == ["household_id", "type", "period", "naive", "local", "central"]
    # the rows are those of the reference forecast, in its order
    assert errors[["household_id", "type", "period"]].equals(
        REFERENCE[["household_id", "type", "period"]]
    )
    assert (errors["naive"] == 1.9).all()
    for mode in MODES:
        expected = [
            invented_error(kept[mode], mode, household) + 0.004
            for household in errors["household_id"]
        ]
        assert errors[mode].tolist() == pytest.approx(expected)


# ---------------------------------------------------------------- running it


def test_trainer_trains_every_task_once(prepared, monkeypatch):
    config, _ = prepared
    calls = []
    real_run = model_selection._run

    def counting_run(task):
        calls.append(task)
        return real_run(task)

    monkeypatch.setattr(model_selection, "_run", counting_run)
    trainer = Trainer(config, "development")
    first, second = (QUICK, "local", 0), (QUICK, "central", 0)
    results = trainer([first, second, first])
    assert calls == [first, second]
    assert list(results) == [first, second]
    again = trainer([second, (QUICK, "central", 1)])
    assert calls == [first, second, (QUICK, "central", 1)]
    assert again[second] is results[second]
    trainer.close()


def test_several_processes_give_the_same_result_as_one(prepared):
    config, _ = prepared
    tasks = [(QUICK, mode, seed) for mode in MODES for seed in (0, 1)]

    def errors(workers):
        trainer = Trainer(config, "development", workers)
        try:
            return [[row["mae"] for row in rows] for rows in trainer(tasks).values()]
        finally:
            trainer.close()

    assert errors(1) == errors(2)


def test_main_writes_the_tables_and_the_chosen_settings(prepared, tmp_path, monkeypatch, capsys):
    config, _ = prepared
    config_file = tmp_path / "data.yaml"
    plain = {
        "raw_dir": str(config.raw_dir),
        "interim_dir": str(config.interim_dir),
        "processed_dir": str(config.processed_dir),
        "year": config.year,
        "timezone": config.timezone,
        "split": {name: str(day) for name, day in asdict(config.split).items()},
        "selection": asdict(config.selection),
    }
    config_file.write_text(yaml.safe_dump(plain), encoding="utf-8")
    steps = (
        Step(
            "target",
            {"day": {"baseline": "none"}, "median": {"baseline": "median_7_days"}},
            simplest_first=False,
        ),
        Step(
            "network",
            {"linear": {"hidden": ()}, "dense 8": {"hidden": (8,)}, "dense 16": {"hidden": (16,)}},
            reference=("linear",),
        ),
    )
    monkeypatch.setattr(model_selection, "STEPS", steps)
    monkeypatch.setattr(model_selection, "START", QUICK)
    monkeypatch.setattr(model_selection, "SEEDS", (0, 1))
    monkeypatch.setattr(model_selection, "LEARNING_RATES", (1e-3, 3e-3))

    output = tmp_path / "out"
    model_selection.main(["--config", str(config_file), "--output-dir", str(output)])

    summary = pd.read_csv(output / "summary.csv")
    assert len(summary) == (2 + 3) * 2 * 2  # candidates x learning rates x ways of training
    assert "setting" not in summary and "household_scores" not in summary
    assert summary["kept"].sum() == 4

    choices = pd.read_csv(output / "choices.csv")
    assert list(choices["candidate"]) == ["day", "median", "linear", "dense 8", "dense 16"]
    assert choices["kept"].sum() == 2 and choices["reference"].sum() == 1
    assert not choices.loc[choices["candidate"] == "linear", "kept"].item()
    assert choices["p_value"].isna().sum() == 2  # the best candidate of every step

    runs = pd.read_csv(output / "runs.csv")
    households = 8
    assert set(runs["seed"]) == {0, 1} and set(runs["mode"]) == set(MODES)
    assert (
        runs.groupby(["mode", "seed", "hidden", "baseline", "learning_rate"], dropna=False).size()
        == households * 2
    ).all()

    naive = pd.read_csv(output / "naive.csv")
    assert len(naive) == households * 2 * 4

    chosen = load_settings(output / "chosen.yaml")
    assert set(chosen) == set(MODES)
    assert chosen["local"].network == chosen["central"].network
    kept_network = choices[choices["kept"] & (choices["step"] == "network")].iloc[0]
    assert (
        chosen["local"].network.hidden
        == {"dense 8": (8,), "dense 16": (16,)}[kept_network["candidate"]]
    )
    for mode in MODES:
        rate = chosen[mode].training.learning_rate
        assert rate == pytest.approx(kept_network[f"{mode}_learning_rate"])
        kept = summary[(summary["mode"] == mode) & summary["kept"] & (summary["step"] == "network")]
        assert rate == pytest.approx(kept["learning_rate"].item())

    # the errors of the kept settings per household are the mean over the seeds of the runs
    errors = pd.read_csv(output / "households.csv")
    assert len(errors) == households * 2
    median = naive[naive["forecast"] == "median_7_days"]
    assert errors["naive"].tolist() == median["mae"].tolist()
    for mode in MODES:
        mine = runs[
            (runs["mode"] == mode)
            & (runs["baseline"] == chosen[mode].network.baseline)
            & (runs["hidden"] == chosen[mode].network.hidden[0])
            & np.isclose(runs["learning_rate"], chosen[mode].training.learning_rate)
        ]
        expected = mine.groupby(["household_id", "period"])["mae"].mean()
        ours = errors.set_index(["household_id", "period"])[mode]
        assert len(mine) == households * 2 * 2
        np.testing.assert_allclose(ours.sort_index(), expected.sort_index(), atol=1e-5)

    record = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    assert record["threads"] == 1 and record["seeds"] == [0, 1]
    assert record["learning_rates"] == [1e-3, 3e-3] and record["level"] == 0.05

    printed = capsys.readouterr().out
    assert "Naive forecasts" in printed and "median_7_days" in printed
    assert "\ntarget:\n" in printed and "\nnetwork:\n" in printed
    assert "Kept settings, MAE per household type in the test period" in printed
    assert f"of {households} households" in printed


def test_report_shows_every_candidate_once(invented):
    train, _, choices, kept = invented
    naive = REFERENCE.assign(forecast="median_7_days")
    text = report(choices, naive)
    assert text.count("dense 128 + 64") == 1
    assert text.count("\nregularisation:\n") == 1
    assert "Kept settings" not in text

    text = report(choices, naive, kept_errors(train.done, kept, REFERENCE))
    assert "MAE per household type in the validation period" in text
    # local training lies below the reference of 1.9 for every household, central training above
    assert text.count("local: mean") == 2
    assert text.count("lower for 8 and the same for 0 of 8 households") == 2
    assert text.count("central: mean") == 2
    assert text.count("lower for 0 and the same for 0 of 8 households") == 2


def test_report_counts_a_model_that_is_the_naive_forecast_as_the_same(invented):
    _, _, choices, _ = invented
    naive = REFERENCE.assign(forecast="median_7_days")
    errors = REFERENCE.drop(columns="mae").assign(naive=1.9, local=1.9)
    errors.loc[errors["household_id"] == 1, "local"] = 1.9 - 1e-7  # rounding
    errors.loc[errors["household_id"] == 2, "local"] = 1.8
    errors.loc[errors["household_id"] == 3, "local"] = 2.0
    text = report(choices, naive, errors)
    assert text.count("lower for 1 and the same for 6 of 8 households") == 2
