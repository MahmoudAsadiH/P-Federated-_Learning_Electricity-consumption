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
    MODES,
    SEEDS,
    START,
    STEPS,
    Step,
    Trainer,
    choose,
    clearly_better,
    columns_of,
    naive_results,
    report,
    search,
    summarise,
    train_and_score,
)
from fedload.experiments.naive import evaluate_naive
from fedload.models.network import KINDS, NetworkConfig
from fedload.models.reference import train_central, train_local
from fedload.models.settings import Setting, load_settings
from fedload.models.training import TrainConfig

QUICK = Setting(NetworkConfig(hidden=(8,)), TrainConfig(epochs=2, patience=2))


# ---------------------------------------------------------------- the rule that chooses


def test_clearly_better_needs_every_seed_to_be_better():
    assert clearly_better([0.40, 0.41, 0.42], [0.43, 0.44, 0.45])
    assert not clearly_better([0.40, 0.41, 0.44], [0.43, 0.44, 0.45])  # one seed overlaps
    assert not clearly_better([0.40, 0.41, 0.43], [0.43, 0.44, 0.45])  # equal is not better
    assert not clearly_better([0.43, 0.44, 0.45], [0.40, 0.41, 0.42])


def test_best_candidate_is_kept_when_it_is_clearly_better_than_the_simpler_ones():
    scores = {
        "simple": [0.50, 0.51, 0.52],
        "middle": [0.45, 0.46, 0.47],
        "complex": [0.40, 0.41, 0.42],
    }
    assert choose(scores) == "complex"


def test_simpler_candidate_is_kept_when_the_best_is_not_clearly_better():
    scores = {
        "simple": [0.50, 0.51, 0.52],  # clearly worse than the best
        "middle": [0.41, 0.42, 0.43],  # overlaps with the best
        "complex": [0.40, 0.41, 0.42],
    }
    assert choose(scores) == "middle"
    assert choose(scores, simplest_first=False) == "complex"


def test_first_candidate_is_kept_when_nothing_is_clearly_better():
    scores = {"simple": [0.41, 0.45, 0.42], "complex": [0.40, 0.44, 0.41]}
    assert choose(scores) == "simple"


def test_candidate_after_the_best_one_is_never_kept():
    scores = {
        "simple": [0.50, 0.51, 0.52],
        "best": [0.40, 0.41, 0.42],
        "more complex": [0.401, 0.411, 0.421],
    }
    assert choose(scores) == "best"


def test_without_the_preference_for_simple_the_lowest_mean_wins():
    scores = {"first": [0.40, 0.50, 0.42], "second": [0.43, 0.44, 0.43]}
    assert choose(scores, simplest_first=False) == "second"
    assert choose({"first": [0.4, 0.4], "second": [0.4, 0.4]}, simplest_first=False) == "first"


def test_choosing_needs_a_candidate():
    with pytest.raises(ValueError):
        choose({})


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
    assert numbers["seed_scores"] == pytest.approx((0.70, 0.60))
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


def test_summary_needs_the_reference_for_every_household():
    per_seed = {0: seed_table(validation=(0.9, 0.5), test=(1.3, 0.5))}
    with pytest.raises(ValueError, match="missing"):
        summarise(per_seed, NAIVE.drop(("test", 2)))


# ---------------------------------------------------------------- the search


def invented_error(setting: Setting, mode: str) -> float:
    """An error that depends on the setting in a known way, instead of real training.

    Local training likes a correction on the median, a linear model and the
    lowest learning rate; central training likes the mean, 64 units, dropout
    and the highest learning rate.
    """
    network, training = setting.network, setting.training
    if mode == "local":
        error = 1.0
        error -= 0.20 * (network.baseline == "median_7_days")
        error -= 0.10 * (network.hidden == ())
        error -= 0.05 * (training.learning_rate == min(LEARNING_RATES))
        error += 0.02 * len(network.drop_features)
    else:
        error = 2.0
        error -= 0.20 * (network.baseline == "mean_7_days")
        error -= 0.10 * (network.hidden == (64,))
        error -= 0.05 * (training.learning_rate == max(LEARNING_RATES))
        error -= 0.03 * (network.dropout == 0.3)
        # leaving the time of the year out helps a little, but less than the seeds differ
        error -= 0.001 * (network.drop_features == ("year_sin", "year_cos"))
    return error


class InventedTraining:
    def __init__(self):
        self.asked = []

    def __call__(self, tasks):
        self.asked.append(list(tasks))
        result = {}
        for setting, mode, seed in tasks:
            error = invented_error(setting, mode) + 0.004 * seed
            result[setting, mode, seed] = [
                {
                    "household_id": household,
                    "period": period,
                    "mae": error,
                    "epochs": 5,
                    "seconds": 1.0,
                }
                for household in (1, 2)
                for period in ("validation", "test")
            ]
        return result


REFERENCE = pd.DataFrame(
    [
        {"household_id": household, "period": period, "mae": 1.5}
        for household in (1, 2)
        for period in ("validation", "test")
    ]
)


def test_search_follows_its_own_path_for_every_way_of_training():
    train = InventedTraining()
    summary, kept = search(train, REFERENCE)

    assert kept["local"].network == NetworkConfig(hidden=(), baseline="median_7_days")
    assert kept["local"].training == replace(START.training, learning_rate=min(LEARNING_RATES))
    assert kept["central"].network == NetworkConfig(
        hidden=(64,), baseline="mean_7_days", dropout=0.3, drop_features=CALENDAR_FEATURES
    )
    assert kept["central"].training == replace(START.training, learning_rate=max(LEARNING_RATES))

    # one candidate is kept per step and way of training, with one learning rate
    assert (summary.groupby(["step", "mode"])["kept"].sum() == 1).all()
    assert summary[summary["kept"]]["best_rate"].all()
    by_candidate = summary.groupby(["step", "mode", "candidate"])
    assert (by_candidate["best_rate"].sum() == 1).all()
    assert (by_candidate.size() == len(LEARNING_RATES)).all()
    assert list(summary["step"].unique()) == [step.name for step in STEPS]

    kept_rows = summary[summary["kept"]].set_index(["step", "mode"])["candidate"]
    assert kept_rows["target and loss", "local"] == "correction on the 7-day median, absolute error"
    assert kept_rows["network", "local"] == "linear"
    assert kept_rows["network", "central"] == "dense 64"
    # all features are best for local training and clearly so
    assert kept_rows["calendar features", "local"] == "all (with the time of the year)"
    # for central training the best feature set is not clearly better: the simplest is kept
    assert kept_rows["calendar features", "central"] == "none"
    assert kept_rows["regularisation", "central"] == "dropout 0.3"


def test_search_builds_every_step_on_what_was_kept_before():
    train = InventedTraining()
    search(train, REFERENCE)
    assert len(train.asked) == len(STEPS)

    def settings(step, mode):
        return {setting for setting, task_mode, _ in train.asked[step] if task_mode == mode}

    # the second step tries networks on top of the target and loss of the first step
    assert {setting.network.baseline for setting in settings(1, "local")} == {"median_7_days"}
    assert {setting.network.baseline for setting in settings(1, "central")} == {"mean_7_days"}
    # the last step keeps the network of the second step
    assert {setting.network.hidden for setting in settings(3, "local")} == {()}
    assert {setting.network.hidden for setting in settings(3, "central")} == {(64,)}
    # a linear model has no hidden layer for dropout, so dropout is not tried for it
    assert {setting.network.dropout for setting in settings(3, "local")} == {0.0}
    assert {setting.network.dropout for setting in settings(3, "central")} == {0.0, 0.1, 0.3}
    # every setting is trained with every seed and every learning rate
    first = train.asked[0]
    assert len(first) == len(set(first)) == 9 * len(LEARNING_RATES) * len(SEEDS) * len(MODES)
    assert {seed for _, _, seed in first} == set(SEEDS)
    assert {setting.training.learning_rate for setting, _, _ in first} == set(LEARNING_RATES)


def test_search_with_other_steps_seeds_and_rates():
    steps = (Step("size", {"small": {"hidden": (8,)}, "large": {"hidden": (64,)}}),)
    summary, kept = search(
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
    assert summary["validation_min"].tolist() == pytest.approx([2.0, 1.9])
    assert summary["validation_max"].tolist() == pytest.approx([2.004, 1.904])


def test_search_counts_the_households_that_beat_the_reference():
    summary, _ = search(InventedTraining(), REFERENCE)
    # the invented errors of local training lie below the reference of 1.5, the others above
    assert (summary.loc[summary["mode"] == "local", "validation_better"] == 1.0).all()
    assert (summary.loc[summary["mode"] == "central", "test_better"] == 0.0).all()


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
        Step("network", {"linear": {"hidden": ()}, "dense": {"hidden": (8,)}}),
    )
    monkeypatch.setattr(model_selection, "STEPS", steps)
    monkeypatch.setattr(model_selection, "START", QUICK)
    monkeypatch.setattr(model_selection, "SEEDS", (0, 1))
    monkeypatch.setattr(model_selection, "LEARNING_RATES", (1e-3, 3e-3))

    output = tmp_path / "out"
    model_selection.main(["--config", str(config_file), "--output-dir", str(output)])

    summary = pd.read_csv(output / "summary.csv")
    assert len(summary) == 2 * 2 * 2 * 2  # steps x candidates x learning rates x ways of training
    assert "setting" not in summary and "seed_scores" not in summary
    assert summary["kept"].sum() == 4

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
    for mode in MODES:
        kept = summary[(summary["mode"] == mode) & summary["kept"] & (summary["step"] == "network")]
        assert chosen[mode].training.learning_rate == pytest.approx(kept["learning_rate"].item())
        assert (
            chosen[mode].network.hidden == {"linear": (), "dense": (8,)}[kept["candidate"].item()]
        )

    record = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    assert record["threads"] == 1 and record["seeds"] == [0, 1]
    assert record["learning_rates"] == [1e-3, 3e-3]

    printed = capsys.readouterr().out
    assert "Naive forecasts" in printed and "median_7_days" in printed
    assert "network, central training:" in printed and "target, local training:" in printed


def test_report_shows_every_candidate_once(prepared):
    summary, _ = search(InventedTraining(), REFERENCE)
    naive = pd.DataFrame(
        [
            {"household_id": 1, "period": period, "forecast": "median_7_days", "mae": 1.5}
            for period in ("validation", "test")
        ]
    )
    text = report(summary, naive)
    assert text.count("dense 128 + 64") == 2  # once for every way of training
    assert text.count("regularisation, local training:") == 1
