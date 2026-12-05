"""Choose the forecasting model on the development households.

python -m fedload.experiments.model_selection --workers 4

The development households take no part in the federation. A setting (a
network with the way it is trained) is trained in two ways: one model per
household ("local") and one model for all development households together
("central"). Each is trained with three seeds and judged by the MAE in the
validation period. The test period of these households is reported as a check
and is not used for any choice.

One network is chosen for both ways of training, because the experiments
compare ways of training and not networks. Only the learning rate is chosen
for each way separately.

The search goes step by step. A step tries a list of candidates for one part
of the setting, every candidate with a few learning rates, and keeps one
candidate before the next step starts. The error of a candidate is the mean of
the two ways of training, each with its best learning rate.

Which candidate is kept: the one with the lowest error, unless a simpler one
is not clearly worse. The candidates of a step are listed from simple to
complex. "Clearly better" is decided household by household with the Wilcoxon
signed-rank test, the test of the experiments. A candidate can also be there as
a reference only: it is trained and reported, but never kept.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from fedload.config import DEFAULT_DATA_CONFIG, DataConfig, load_data_config
from fedload.data.calendar import CALENDAR_FEATURES
from fedload.experiments.common import (
    Household,
    environment,
    forecast_metrics,
    load_households,
    model_metrics,
)
from fedload.models.naive import NAIVE_FORECASTS
from fedload.models.network import NetworkConfig, build_model, count_parameters
from fedload.models.reference import train_central, train_local
from fedload.models.settings import Setting, dump_settings
from fedload.models.training import TrainConfig

MODES = ("local", "central")
SEEDS = (0, 1, 2)
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
PERIODS = ("validation", "test")
REFERENCE = "median_7_days"  # the naive forecast that the models are compared with
LEVEL = 0.05  # of the Wilcoxon signed-rank test, two-sided
TOLERANCE = 1e-6  # kW; two errors that differ less are the same forecast, apart from rounding


def columns_of(setting: Setting) -> dict:
    """The parts of a setting that the search changes, as columns of a table."""
    return {
        "kind": setting.network.kind,
        "hidden": "+".join(str(width) for width in setting.network.hidden),
        "dropout": setting.network.dropout,
        "baseline": setting.network.baseline,
        "drop_features": "+".join(setting.network.drop_features),
        "loss": setting.training.loss,
        "learning_rate": setting.training.learning_rate,
        "weight_decay": setting.training.weight_decay,
    }


@dataclass(frozen=True)
class Step:
    """One part of the setting with the candidates that are tried for it."""

    name: str
    candidates: Mapping[str, Mapping]  # label -> changed fields, listed from simple to complex
    simplest_first: bool = True  # keep a simpler candidate unless the best one is clearly better
    reference: tuple[str, ...] = ()  # candidates that are only there to compare with, never kept

    def __post_init__(self) -> None:
        unknown = set(self.reference) - set(self.candidates)
        if unknown:
            raise ValueError(f"step {self.name!r} has no candidates {sorted(unknown)}")
        if len(set(self.reference)) >= len(self.candidates):
            raise ValueError(f"step {self.name!r} needs a candidate that can be kept")


YEAR = ("year_sin", "year_cos")

START = Setting(NetworkConfig(), TrainConfig(epochs=200, patience=10))

STEPS = (
    Step(
        "target and loss",
        {
            f"{target}, {loss_name}": {"baseline": baseline, "loss": loss}
            for target, baseline in (
                ("the day itself", "none"),
                ("correction on the 7-day mean", "mean_7_days"),
                ("correction on the 7-day median", "median_7_days"),
            )
            for loss_name, loss in (
                ("absolute error", "l1"),
                ("Huber loss", "huber"),
                ("squared error", "mse"),
            )
        },
        simplest_first=False,
    ),
    Step(
        "network",
        {
            "linear": {"kind": "mlp", "hidden": ()},
            "dense 32": {"kind": "mlp", "hidden": (32,)},
            "dense 64": {"kind": "mlp", "hidden": (64,)},
            "dense 128": {"kind": "mlp", "hidden": (128,)},
            "dense 256": {"kind": "mlp", "hidden": (256,)},
            "dense 128 + 64": {"kind": "mlp", "hidden": (128, 64)},
            "convolutions 8": {"kind": "cnn", "hidden": (8,)},
            "convolutions 16 + 8": {"kind": "cnn", "hidden": (16, 8)},
            "LSTM by day 64": {"kind": "lstm_days", "hidden": (64,)},
            "LSTM by hour 64": {"kind": "lstm_hours", "hidden": (64,)},
        },
        # fine-tuning of the output layer alone needs a layer before it
        reference=("linear",),
    ),
    Step(
        "calendar features",
        {
            "none": {"drop_features": CALENDAR_FEATURES},
            "weekday, public holiday": {"drop_features": ("school_holiday", *YEAR)},
            "weekday, public and school holiday": {"drop_features": YEAR},
            "all (with the time of the year)": {"drop_features": ()},
        },
        # the calendar features are inputs of the model in the project plan
        reference=("none",),
    ),
    Step(
        "regularisation",
        {
            "none": {"weight_decay": 0.0, "dropout": 0.0},
            "weight decay 0.0001": {"weight_decay": 1e-4, "dropout": 0.0},
            "weight decay 0.001": {"weight_decay": 1e-3, "dropout": 0.0},
            "dropout 0.1": {"weight_decay": 0.0, "dropout": 0.1},
            "dropout 0.3": {"weight_decay": 0.0, "dropout": 0.3},
        },
    ),
)


def has_dropout_layers(network: NetworkConfig) -> bool:
    """A linear model has no hidden layer that dropout could work on."""
    return network.kind != "mlp" or bool(network.hidden)


def wilcoxon_p(first: Sequence[float], second: Sequence[float]) -> float:
    """One-sided p-value of the Wilcoxon signed-rank test that ``first`` is lower.

    ``first`` and ``second`` have one error per household, in the same order.
    Households with the same error for both say nothing about the difference
    and are left out; when no household is left the p-value is 1.
    """
    if len(first) != len(second):
        raise ValueError("both need one error per household")
    difference = np.asarray(second, dtype=float) - np.asarray(first, dtype=float)
    difference = difference[difference != 0]
    if len(difference) == 0:
        return 1.0
    return float(wilcoxon(difference, alternative="greater").pvalue)


def clearly_better(first: Sequence[float], second: Sequence[float]) -> bool:
    """The errors of ``first`` are lower than those of ``second``, household by household.

    The one-sided test at half the level is the two-sided test at the level
    with the difference in favour of ``first``.
    """
    return wilcoxon_p(first, second) < LEVEL / 2


def lowest(scores: Mapping[str, Sequence[float]]) -> str:
    """The candidate with the lowest mean error; the first one when several are equal."""
    if not scores:
        raise ValueError("there is no candidate to choose from")
    return min(scores, key=lambda label: float(np.mean(scores[label])))


def choose(scores: Mapping[str, Sequence[float]], simplest_first: bool = True) -> str:
    """The candidate to keep, from its errors per household.

    ``scores`` lists the candidates from simple to complex. The best candidate
    has the lowest mean error. With ``simplest_first`` the first candidate that
    the best one does not clearly beat is kept instead.
    """
    best = lowest(scores)
    if simplest_first:
        for label, values in scores.items():
            if label == best or not clearly_better(scores[best], values):
                return label
    return best


def train_and_score(
    households: Sequence[Household], setting: Setting, mode: str, seed: int
) -> list[dict]:
    """Train one setting in one way with one seed; one row per household and period.

    ``epochs`` is the epoch whose weights the model of the household has,
    ``seconds`` the training time of the whole run (all households).
    """
    training = replace(setting.training, seed=seed)
    if mode == "local":
        fitted = [
            train_local(household.data, setting.network, training) for household in households
        ]
        seconds = sum(result.seconds for _, result in fitted)
    elif mode == "central":
        data = [household.data for household in households]
        shared = train_central(data, setting.network, training)
        fitted = [shared] * len(households)
        seconds = shared[1].seconds
    else:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    rows = []
    for household, (model, result) in zip(households, fitted, strict=True):
        for period in PERIODS:
            rows.append(
                {
                    "household_id": household.household_id,
                    "type": household.type,
                    "period": period,
                    "epochs": result.best_epoch,
                    "seconds": seconds,
                    **model_metrics(model, household, period),
                }
            )
    return rows


def naive_results(households: Sequence[Household]) -> pd.DataFrame:
    """Errors of the naive forecasts; one row per household, forecast and period."""
    rows = []
    for household in households:
        for period in PERIODS:
            history = household.data.samples[period].history
            for name, forecast in NAIVE_FORECASTS.items():
                rows.append(
                    {
                        "household_id": household.household_id,
                        "type": household.type,
                        "period": period,
                        "forecast": name,
                        **forecast_metrics(household, period, forecast(history)),
                    }
                )
    return pd.DataFrame(rows)


Task = tuple[Setting, str, int]  # setting, mode, seed

_households: list[Household] = []  # of the process that trains


def _start_worker(config: DataConfig, role: str) -> None:
    torch.set_num_threads(1)
    _households[:] = load_households(config, role)


def _run(task: Task) -> list[dict]:
    return train_and_score(_households, *task)


class Trainer:
    """Trains settings, in several processes when asked, and remembers what it trained.

    Every process uses one thread, so the result of a seed does not depend on
    the number of processes.
    """

    def __init__(self, config: DataConfig, role: str, workers: int = 1) -> None:
        self.pool = None
        if workers > 1:
            # new processes are started clean ("spawn"), the same way on every system
            self.pool = ProcessPoolExecutor(
                workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_start_worker,
                initargs=(config, role),
            )
        else:
            _start_worker(config, role)
        self.done: dict[Task, list[dict]] = {}

    def __call__(self, tasks: Sequence[Task]) -> dict[Task, list[dict]]:
        new = [task for task in dict.fromkeys(tasks) if task not in self.done]
        results = self.pool.map(_run, new) if self.pool else map(_run, new)
        self.done.update(zip(new, results, strict=True))
        return {task: self.done[task] for task in tasks}

    def close(self) -> None:
        if self.pool:
            self.pool.shutdown()


def search(
    train: Callable[[Sequence[Task]], Mapping[Task, list[dict]]],
    reference: pd.DataFrame,
    steps: Sequence[Step] = STEPS,
    start: Setting = START,
    modes: Sequence[str] = MODES,
    seeds: Sequence[int] = SEEDS,
    learning_rates: Sequence[float] = LEARNING_RATES,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Setting]]:
    """Go through the steps and keep one candidate in each.

    ``train`` trains a list of (setting, mode, seed) and returns the rows of
    ``train_and_score`` for each. ``reference`` has the MAE of the naive
    forecast to compare with: one row per household and period.

    Returns
    - a table with one row per step, candidate, way of training and learning rate
    - a table with one row per step and candidate: its errors with the best
      learning rate of every way of training, and whether it is kept
    - the setting that is kept after the last step for every way of training;
      these differ in the learning rate only
    """
    naive = reference.set_index(["period", "household_id"])["mae"]
    current = start
    rates = {mode: start.training.learning_rate for mode in modes}
    summary, choices = [], []
    for step in steps:
        tried: dict[tuple[str, float], Setting] = {}
        for label, changes in step.candidates.items():
            if changes.get("dropout") and not has_dropout_layers(current.network):
                continue
            for rate in learning_rates:
                tried[label, rate] = current.changed(**changes, learning_rate=rate)
        tasks = [
            (setting, mode, seed) for setting in tried.values() for mode in modes for seed in seeds
        ]
        trained = train(tasks)

        weights = {
            label: count_parameters(build_model(setting.network))
            for (label, _), setting in tried.items()
        }
        rows = []
        for (label, rate), setting in tried.items():
            for mode in modes:
                per_seed = {seed: pd.DataFrame(trained[setting, mode, seed]) for seed in seeds}
                rows.append(
                    {
                        "step": step.name,
                        "mode": mode,
                        "candidate": label,
                        "learning_rate": rate,
                        "weights": weights[label],
                        **summarise(per_seed, naive),
                        "setting": setting,
                    }
                )
        table = pd.DataFrame(rows)
        # every way of training uses the learning rate that is best for the candidate
        groups = table.groupby(["candidate", "mode"], sort=False)
        best_rate = table.loc[groups["validation_mae"].idxmin()]
        table["best_rate"] = table.index.isin(best_rate.index)

        # the error of a candidate per household: the mean of the ways of training
        scores, lines = {}, {}
        for label, part in best_rate.groupby("candidate", sort=False):
            part = part.set_index("mode")
            per_household = pd.concat(list(part["household_scores"]), axis=1)
            if per_household.isna().any(axis=None):
                raise ValueError("the ways of training do not have the same households")
            scores[label] = per_household.mean(axis=1)
            line = {"step": step.name, "candidate": label, "weights": part["weights"].iloc[0]}
            for mode in modes:
                line[f"{mode}_learning_rate"] = part.loc[mode, "learning_rate"]
                for period in PERIODS:
                    line[f"{mode}_{period}_mae"] = part.loc[mode, f"{period}_mae"]
                line[f"{mode}_test_better"] = part.loc[mode, "test_better"]
            for period in PERIODS:
                line[f"{period}_mae"] = float(part[f"{period}_mae"].mean())
            lines[label] = line

        selectable = {
            label: values for label, values in scores.items() if label not in step.reference
        }
        best = lowest(selectable)
        kept = choose(selectable, step.simplest_first)
        for label, line in lines.items():
            # of the test that the best candidate has a lower error than this one
            line["p_value"] = np.nan if label == best else wilcoxon_p(scores[best], scores[label])
            line["reference"] = label in step.reference
            line["kept"] = label == kept
            choices.append(line)

        table["kept"] = table["best_rate"] & (table["candidate"] == kept)
        kept_rows = table[table["kept"]].set_index("mode")
        current = kept_rows["setting"].iloc[0]
        rates = {mode: float(kept_rows.loc[mode, "learning_rate"]) for mode in modes}
        summary.append(table)
    settings = {mode: current.changed(learning_rate=rates[mode]) for mode in modes}
    return pd.concat(summary, ignore_index=True), pd.DataFrame(choices), settings


def summarise(per_seed: Mapping[int, pd.DataFrame], naive: pd.Series) -> dict:
    """Numbers of one setting and mode over its seeds.

    ``per_seed`` has the rows of ``train_and_score`` for every seed; ``naive``
    the MAE of the reference forecast per period and household.

    The MAE of a period is the mean over the households, then over the seeds;
    ``_min`` and ``_max`` are the lowest and the highest seed. ``_better`` is
    the part of the households whose MAE (mean over the seeds) is lower than
    that of the reference forecast. A model that did not move away from the
    naive forecast it starts from has the same error and does not count.
    ``household_scores`` is the MAE in the validation period per household
    (mean over the seeds).
    """
    rows = pd.concat(per_seed, names=["seed"]).reset_index(level="seed")
    mae = rows.pivot(index=["period", "household_id"], columns="seed", values="mae")
    result: dict = {}
    for period in PERIODS:
        by_seed = mae.loc[period].mean(axis=0)
        by_household = mae.loc[period].mean(axis=1)
        result[f"{period}_mae"] = float(by_seed.mean())
        result[f"{period}_min"] = float(by_seed.min())
        result[f"{period}_max"] = float(by_seed.max())
        reference = naive.loc[period].reindex(by_household.index)
        if reference.isna().any():
            raise ValueError("the reference forecast is missing for some households")
        result[f"{period}_better"] = float((by_household < reference - TOLERANCE).mean())
    validation = rows[rows["period"] == "validation"]
    result["epochs"] = float(validation["epochs"].mean())
    result["seconds"] = float(validation.groupby("seed")["seconds"].first().mean())
    result["household_scores"] = mae.loc["validation"].mean(axis=1)
    return result


HIDDEN_COLUMNS = ["setting", "household_scores"]  # of the summary, not written to the file


def kept_errors(
    trained: Mapping[Task, list[dict]], kept: Mapping[str, Setting], reference: pd.DataFrame
) -> pd.DataFrame:
    """The MAE of the kept settings next to that of the reference forecast.

    One row per household and period; the column of a way of training has the
    mean over the seeds that were trained.
    """
    index = ["household_id", "type", "period"]
    naive = reference.set_index(index)["mae"]
    columns = {"naive": naive}
    for mode, setting in kept.items():
        rows = pd.concat(
            pd.DataFrame(rows)
            for (task_setting, task_mode, _), rows in trained.items()
            if task_setting == setting and task_mode == mode
        )
        columns[mode] = rows.groupby(index)["mae"].mean().reindex(naive.index)
    return pd.DataFrame(columns).reset_index()


def report(choices: pd.DataFrame, naive: pd.DataFrame, errors: pd.DataFrame | None = None) -> str:
    """The tables of the search as text.

    ``choices`` and ``errors`` are the tables of ``search`` and ``kept_errors``.
    """

    def table(frame: pd.DataFrame) -> str:
        return frame.to_string(index=False, float_format="{:.4f}".format, na_rep="")

    lines = ["Naive forecasts, mean MAE over the households (kW):"]
    by_period = naive.pivot_table(index="forecast", columns="period", values="mae", sort=False)
    lines.append(by_period[list(PERIODS)].to_string(float_format="{:.4f}".format))
    for step, part in choices.groupby("step", sort=False):
        lines.append(f"\n{step}:")
        lines.append(table(part.drop(columns="step")))
    if errors is not None:
        forecasts = list(errors.columns.drop(["household_id", "type", "period"]))
        for period in PERIODS:
            part = errors[errors["period"] == period]
            lines.append(f"\nKept settings, MAE per household type in the {period} period (kW):")
            lines.append(table(part.groupby("type", sort=False)[forecasts].mean().reset_index()))
            for mode in forecasts[1:]:
                difference = part[mode] - part["naive"]
                lower = int((difference < -TOLERANCE).sum())
                same = int((difference.abs() <= TOLERANCE).sum())
                lines.append(
                    f"{mode}: mean {part[mode].mean():.4f} against {part['naive'].mean():.4f} for "
                    f"the naive forecast, lower for {lower} and the same for {same} "
                    f"of {len(part)} households"
                )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_DATA_CONFIG))
    parser.add_argument("--role", default="development")
    parser.add_argument("--workers", type=int, default=1, help="processes that train at once")
    parser.add_argument("--output-dir", default="outputs/model_selection")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    config = load_data_config(args.config)
    naive = naive_results(load_households(config, args.role))
    reference = naive[naive["forecast"] == REFERENCE]

    trainer = Trainer(config, args.role, args.workers)
    try:
        summary, choices, kept = search(
            trainer, reference, STEPS, START, MODES, SEEDS, LEARNING_RATES
        )
    finally:
        trainer.close()
    errors = kept_errors(trainer.done, kept, reference)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    numbers = {"index": False, "float_format": "%.5f"}
    naive.to_csv(output / "naive.csv", **numbers)
    summary.drop(columns=HIDDEN_COLUMNS).to_csv(output / "summary.csv", **numbers)
    choices.to_csv(output / "choices.csv", **numbers)
    errors.to_csv(output / "households.csv", **numbers)
    runs = [
        {"mode": mode, "seed": seed, **columns_of(setting), **row}
        for (setting, mode, seed), rows in trainer.done.items()
        for row in rows
    ]
    pd.DataFrame(runs).to_csv(output / "runs.csv", **numbers)
    (output / "chosen.yaml").write_text(dump_settings(kept), encoding="utf-8")
    record = {
        **environment(),
        "seeds": list(SEEDS),
        "learning_rates": list(LEARNING_RATES),
        "level": LEVEL,
    }
    (output / "environment.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(report(choices, naive, errors))
    print(f"\nwritten to {output}")


if __name__ == "__main__":
    main()
