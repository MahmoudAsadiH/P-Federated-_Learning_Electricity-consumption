"""Choose the forecasting model on the development households.

python -m fedload.experiments.model_selection --workers 4

The development households take no part in the federation. A setting (a
network with the way it is trained) is tried in two ways: one model per
household ("local") and one model for all development households together
("central"). Each is trained with three seeds and judged by the MAE in the
validation period, as the mean over the households. The test period of these
households is reported as a check and is not used for any choice.

The search goes step by step. A step tries a list of candidates for one part
of the setting, every candidate with a few learning rates, and keeps one
candidate before the next step starts. Local and central training each follow
their own path through the steps.

Which candidate is kept: the one with the lowest validation MAE, unless a
simpler one is not clearly worse. The candidates of a step are listed from
simple to complex, and "clearly better" means that each of the three seeds of
one candidate gives a lower error than each of the three seeds of the other.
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
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3)
PERIODS = ("validation", "test")
REFERENCE = "median_7_days"  # the naive forecast that the models are compared with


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
    ),
    Step(
        "calendar features",
        {
            "none": {"drop_features": CALENDAR_FEATURES},
            "weekday, public holiday": {"drop_features": ("school_holiday", *YEAR)},
            "weekday, public and school holiday": {"drop_features": YEAR},
            "all (with the time of the year)": {"drop_features": ()},
        },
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


def clearly_better(first: Sequence[float], second: Sequence[float]) -> bool:
    """Every seed of ``first`` gives a lower error than every seed of ``second``."""
    return max(first) < min(second)


def choose(scores: Mapping[str, Sequence[float]], simplest_first: bool = True) -> str:
    """The candidate to keep, from the errors of its seeds.

    ``scores`` lists the candidates from simple to complex. The best candidate
    has the lowest mean error. With ``simplest_first`` the first candidate that
    the best one does not clearly beat is kept instead.
    """
    if not scores:
        raise ValueError("there is no candidate to choose from")
    best = min(scores, key=lambda label: float(np.mean(scores[label])))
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
) -> tuple[pd.DataFrame, dict[str, Setting]]:
    """Go through the steps for every way of training.

    ``train`` trains a list of (setting, mode, seed) and returns the rows of
    ``train_and_score`` for each. ``reference`` has the MAE of the naive
    forecast to compare with: one row per household and period.

    Returns a table with one row per step, mode, candidate and learning rate,
    and the setting that is kept for every mode after the last step.
    """
    naive = reference.set_index(["period", "household_id"])["mae"]
    current = {mode: start for mode in modes}
    summary = []
    for step in steps:
        tried: dict[tuple[str, str, float], Setting] = {}
        for mode in modes:
            for label, changes in step.candidates.items():
                if changes.get("dropout") and not has_dropout_layers(current[mode].network):
                    continue
                for rate in learning_rates:
                    setting = current[mode].changed(**changes, learning_rate=rate)
                    tried[mode, label, rate] = setting
        tasks = [(setting, mode, seed) for (mode, _, _), setting in tried.items() for seed in seeds]
        trained = train(tasks)

        for mode in modes:
            rows = []
            for (tried_mode, label, rate), setting in tried.items():
                if tried_mode != mode:
                    continue
                per_seed = {seed: pd.DataFrame(trained[setting, mode, seed]) for seed in seeds}
                rows.append(
                    {
                        "step": step.name,
                        "mode": mode,
                        "candidate": label,
                        "learning_rate": rate,
                        "weights": count_parameters(build_model(setting.network)),
                        **summarise(per_seed, naive),
                        "setting": setting,
                    }
                )
            table = pd.DataFrame(rows)
            # every candidate is judged by its best learning rate
            best_rate = table.loc[table.groupby("candidate", sort=False)["validation_mae"].idxmin()]
            scores = dict(zip(best_rate["candidate"], best_rate["seed_scores"], strict=True))
            kept = choose(scores, step.simplest_first)
            table["best_rate"] = table.index.isin(best_rate.index)
            table["kept"] = table["best_rate"] & (table["candidate"] == kept)
            current[mode] = table.loc[table["kept"], "setting"].item()
            summary.append(table)
    return pd.concat(summary, ignore_index=True), current


def summarise(per_seed: Mapping[int, pd.DataFrame], naive: pd.Series) -> dict:
    """Numbers of one setting and mode over its seeds.

    ``per_seed`` has the rows of ``train_and_score`` for every seed; ``naive``
    the MAE of the reference forecast per period and household.

    The MAE of a period is the mean over the households, then over the seeds;
    ``_min`` and ``_max`` are the lowest and the highest seed. ``_better`` is
    the part of the households whose MAE (mean over the seeds) is lower than
    that of the reference forecast.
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
        result[f"{period}_better"] = float((by_household < reference).mean())
    validation = rows[rows["period"] == "validation"]
    result["epochs"] = float(validation["epochs"].mean())
    result["seconds"] = float(validation.groupby("seed")["seconds"].first().mean())
    result["seed_scores"] = tuple(float(value) for value in mae.loc["validation"].mean(axis=0))
    return result


HIDDEN_COLUMNS = ["setting", "seed_scores"]  # of the summary, not written to the file


def report(summary: pd.DataFrame, naive: pd.DataFrame) -> str:
    """The tables of the search as text: every candidate with its best learning rate."""
    lines = ["Naive forecasts, mean MAE over the households (kW):"]
    table = naive.pivot_table(index="forecast", columns="period", values="mae", sort=False)
    lines.append(table[list(PERIODS)].to_string(float_format="{:.4f}".format))
    columns = [
        "candidate",
        "learning_rate",
        "weights",
        "validation_mae",
        "validation_better",
        "test_mae",
        "test_better",
        "epochs",
        "seconds",
        "kept",
    ]
    best = summary[summary["best_rate"]]
    for (step, mode), table in best.groupby(["step", "mode"], sort=False):
        lines.append(f"\n{step}, {mode} training:")
        lines.append(table[columns].to_string(index=False, float_format="{:.4f}".format))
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
        summary, kept = search(trainer, reference, STEPS, START, MODES, SEEDS, LEARNING_RATES)
    finally:
        trainer.close()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    naive.to_csv(output / "naive.csv", index=False, float_format="%.5f")
    summary.drop(columns=HIDDEN_COLUMNS).to_csv(
        output / "summary.csv", index=False, float_format="%.5f"
    )
    runs = [
        {"mode": mode, "seed": seed, **columns_of(setting), **row}
        for (setting, mode, seed), rows in trainer.done.items()
        for row in rows
    ]
    pd.DataFrame(runs).to_csv(output / "runs.csv", index=False, float_format="%.5f")
    (output / "chosen.yaml").write_text(dump_settings(kept), encoding="utf-8")
    record = {**environment(), "seeds": list(SEEDS), "learning_rates": list(LEARNING_RATES)}
    (output / "environment.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(report(summary, naive))
    print(f"\nwritten to {output}")


if __name__ == "__main__":
    main()
