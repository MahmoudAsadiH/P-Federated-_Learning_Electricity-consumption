"""Training and prediction for the forecast network.

The same loop is used everywhere: for the model of one household, for one model
on the data of all households together and for the local work of a client in a
federated round.
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from fedload.data.windows import HouseholdData

LOSSES = {"l1": nn.L1Loss, "mse": nn.MSELoss, "huber": nn.HuberLoss}

Arrays = np.ndarray | torch.Tensor


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    loss: str = "l1"  # l1 (absolute error), mse or huber, on the scaled values
    patience: int = 10  # epochs without a better validation loss before training stops
    proximal_mu: float = 0.0  # weight of the FedProx term, 0 switches it off
    seed: int = 0  # order of the samples (and dropout)

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {tuple(LOSSES)}, not {self.loss!r}")
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1:
            raise ValueError("epochs, batch_size and patience must be at least 1")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.proximal_mu < 0:
            raise ValueError(
                "learning_rate must be above 0, weight_decay and proximal_mu at least 0"
            )


@dataclass
class TrainResult:
    train_loss: list[float] = field(default_factory=list)  # mean of every epoch
    validation_loss: list[float] = field(default_factory=list)  # after every epoch
    start_loss: float | None = None  # validation loss before training
    # the epoch whose weights the model has at the end, counted from 1; 0 means that no
    # epoch was better on the validation samples than the model was before training
    best_epoch: int = 0
    seconds: float = 0.0

    @property
    def epochs(self) -> int:
        """Number of epochs that were run."""
        return len(self.train_loss)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensor(values: Arrays) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32)


def loss_of(model: nn.Module, inputs: Arrays, targets: Arrays, loss: str = "l1") -> float:
    """Loss of the model on the given samples, without training."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        value = LOSSES[loss]()(model(_tensor(inputs)), _tensor(targets)).item()
    model.train(was_training)
    return value


def predict(model: nn.Module, inputs: Arrays) -> np.ndarray:
    """Output of the model (scaled values) for the given inputs."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        output = model(_tensor(inputs)).numpy()
    model.train(was_training)
    return output


def forecast_kw(model: nn.Module, data: HouseholdData, period: str) -> np.ndarray:
    """Forecast in kW for the days of one period of a household."""
    return data.scaler.unscale(predict(model, data.inputs(period)))


def fit(
    model: nn.Module,
    inputs: Arrays,
    targets: Arrays,
    config: TrainConfig,
    validation: tuple[Arrays, Arrays] | None = None,
) -> TrainResult:
    """Train ``model`` in place and return the loss of every epoch.

    With ``validation`` (inputs and targets) the loss on those samples is
    measured before training and after every epoch. Training stops when it has
    not improved for ``config.patience`` epochs and the model gets its best
    weights back. These can be the weights it started with: training never
    returns a model that is worse on the validation samples than the one it
    was given. Without validation samples all ``config.epochs`` epochs are run.

    Only weights with ``requires_grad`` are trained, so layers can be frozen
    before the call. With ``config.proximal_mu`` above 0 the FedProx term is
    added to the loss: it keeps the weights near the ones the model had when
    training started, which for a client is the shared model it received.
    """
    inputs, targets = _tensor(inputs), _tensor(targets)
    if len(inputs) == 0 or len(inputs) != len(targets):
        raise ValueError("inputs and targets must have the same number of samples, at least one")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("the model has no weights to train")
    start = [parameter.detach().clone() for parameter in trainable] if config.proximal_mu else []
    loss_function = LOSSES[config.loss]()
    optimiser = torch.optim.Adam(
        trainable, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    shuffle = torch.Generator().manual_seed(config.seed)

    result = TrainResult()
    best_loss, best_state, waited = math.inf, None, 0
    started = time.perf_counter()
    if validation is not None:
        best_loss = result.start_loss = loss_of(model, *validation, config.loss)
        if not math.isfinite(best_loss):
            raise FloatingPointError("the validation loss is not a number before training")
        best_state = copy.deepcopy(model.state_dict())
    generator_state = torch.get_rng_state()
    torch.manual_seed(config.seed)
    try:
        for epoch in range(1, config.epochs + 1):
            model.train()
            order = torch.randperm(len(inputs), generator=shuffle)
            total = 0.0
            for first in range(0, len(order), config.batch_size):
                batch = order[first : first + config.batch_size]
                optimiser.zero_grad()
                loss = loss_function(model(inputs[batch]), targets[batch])
                total += loss.item() * len(batch)
                if start:
                    distance = sum(
                        ((now - before) ** 2).sum()
                        for now, before in zip(trainable, start, strict=True)
                    )
                    loss = loss + 0.5 * config.proximal_mu * distance
                loss.backward()
                optimiser.step()
            if not math.isfinite(total):
                raise FloatingPointError(f"the training loss is not a number in epoch {epoch}")
            result.train_loss.append(total / len(inputs))
            if validation is None:
                continue
            current = loss_of(model, *validation, config.loss)
            if not math.isfinite(current):
                raise FloatingPointError(f"the validation loss is not a number in epoch {epoch}")
            result.validation_loss.append(current)
            if current < best_loss:
                best_loss, waited = current, 0
                best_state = copy.deepcopy(model.state_dict())
                result.best_epoch = epoch
            else:
                waited += 1
                if waited >= config.patience:
                    break
    finally:
        torch.set_rng_state(generator_state)
    if best_state is None:
        result.best_epoch = result.epochs
    else:
        model.load_state_dict(best_state)
    model.eval()
    result.seconds = time.perf_counter() - started
    return result
