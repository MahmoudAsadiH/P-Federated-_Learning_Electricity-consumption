"""Evaluate the naive forecasts on the households of one role.

python -m fedload.experiments.naive --role federation --period test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fedload.config import DEFAULT_DATA_CONFIG, DataConfig, load_data_config
from fedload.data.store import household_path, read_overview
from fedload.data.windows import PERIODS, HouseholdData
from fedload.evaluation.metrics import household_metrics
from fedload.evaluation.summary import by_type, overall
from fedload.models.naive import NAIVE_FORECASTS


def evaluate_naive(config: DataConfig, role: str, period: str) -> pd.DataFrame:
    """One row per household and naive forecast with the error measures."""
    rows = []
    for household in read_overview(config.processed_dir, role).itertuples():
        path = household_path(config.processed_dir, household.household_id)
        data = HouseholdData.from_file(path, config.split)
        samples = data.samples[period]
        for name, forecast in NAIVE_FORECASTS.items():
            metrics = household_metrics(samples.target, forecast(samples.history), data.naive_scale)
            rows.append(
                {
                    "household_id": household.household_id,
                    "type": household.type,
                    "variant": name,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_DATA_CONFIG))
    parser.add_argument("--role", default="federation")
    parser.add_argument("--period", default="test", choices=PERIODS)
    parser.add_argument("--output-dir", default="outputs/naive")
    args = parser.parse_args(argv)

    results = evaluate_naive(load_data_config(args.config), args.role, args.period)
    output = Path(args.output_dir) / f"{args.role}_{args.period}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False, float_format="%.5f")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(overall(results).to_string())
        print()
        print(by_type(results).to_string())
    print(f"\nwritten to {output}")


if __name__ == "__main__":
    main()
