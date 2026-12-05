"""Training of the two reference models.

local    every household trains its own model on its own samples
central  one model is trained on the samples of all households together. For
         that the readings have to be collected in one place, which is what
         federated learning avoids.

Both train on the training period and stop on the validation period. The
samples are scaled per household, so in the model for all households a large
and a small consumer count equally.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from fedload.data.windows import HouseholdData
from fedload.models.network import ForecastNet, NetworkConfig, build_model
from fedload.models.training import TrainConfig, TrainResult, fit


def train_local(
    data: HouseholdData, network: NetworkConfig, training: TrainConfig
) -> tuple[ForecastNet, TrainResult]:
    """A model for one household, trained on its own samples only."""
    model = build_model(network, seed=training.seed)
    result = fit(
        model,
        data.inputs("train"),
        data.targets("train"),
        training,
        validation=(data.inputs("validation"), data.targets("validation")),
    )
    return model, result


def pooled(households: Sequence[HouseholdData], period: str) -> tuple[np.ndarray, np.ndarray]:
    """Inputs and targets of one period of all households below each other."""
    inputs = np.concatenate([data.inputs(period) for data in households])
    targets = np.concatenate([data.targets(period) for data in households])
    return inputs, targets


def train_central(
    households: Sequence[HouseholdData], network: NetworkConfig, training: TrainConfig
) -> tuple[ForecastNet, TrainResult]:
    """One model for all households, trained on their samples together."""
    if not households:
        raise ValueError("at least one household is needed")
    model = build_model(network, seed=training.seed)
    result = fit(
        model,
        *pooled(households, "train"),
        training,
        validation=pooled(households, "validation"),
    )
    return model, result
