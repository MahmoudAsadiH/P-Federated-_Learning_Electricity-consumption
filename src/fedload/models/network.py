"""The networks that forecast the next day.

Input: the scaled net load of the last 7 days (672 values, oldest first)
followed by the calendar features of the day that is forecast. Output: the 96
scaled values of that day.

Every network has a ``body`` and a ``head``. The head is the output layer, so
that it can be trained on its own when a shared model is fine-tuned for one
household. Three kinds of body can be chosen:

mlp         hidden layers that get all inputs at once (without hidden layers
            the network is a linear model)
lstm_hours  an LSTM that reads the 7 days hour by hour (168 steps of 4 values)
lstm_days   an LSTM that reads the 7 days day by day (7 steps of 96 values)
cnn         convolutions along the day, with the 7 days as channels

With ``baseline`` set to a naive forecast the network does not predict the day
itself but a correction on top of that naive forecast. The output layer then
starts at zero, so an untrained network returns the naive forecast exactly.

Calendar features can be left out with ``drop_features``. The samples keep all
their columns; the network just does not look at the ones that are named.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from fedload.data.calendar import CALENDAR_FEATURES
from fedload.data.sources import QUARTERS_PER_DAY
from fedload.data.windows import HISTORY_DAYS, HISTORY_SIZE, INPUT_SIZE, OUTPUT_SIZE

KINDS = ("mlp", "lstm_hours", "lstm_days", "cnn")
BASELINES = ("none", "yesterday", "week_ago", "mean_7_days", "median_7_days")
LSTM_STEP = {"lstm_hours": 4, "lstm_days": QUARTERS_PER_DAY}  # quarter-hours in one step
KERNEL_SIZE = 5  # quarter-hours that one convolution filter sees


def baseline_forecast(history: torch.Tensor, name: str) -> torch.Tensor:
    """Naive forecast ``name`` from histories of shape (n, 672).

    Same forecasts as in ``fedload.models.naive``. Scaling a series does not
    change which value is the mean or the median, so the forecast of the scaled
    history is the scaled forecast.
    """
    days = history.reshape(len(history), HISTORY_DAYS, QUARTERS_PER_DAY)
    if name == "yesterday":
        return days[:, -1]
    if name == "week_ago":
        return days[:, 0]
    if name == "mean_7_days":
        return days.mean(dim=1)
    if name == "median_7_days":
        return days.median(dim=1).values
    raise ValueError(f"unknown baseline {name!r}")


@dataclass(frozen=True)
class NetworkConfig:
    kind: str = "mlp"
    # mlp: width of every hidden layer, () gives a linear model
    # lstm_hours, lstm_days: units of the LSTM, then the widths of dense layers after it
    # cnn: number of filters of every convolution layer
    hidden: tuple[int, ...] = (128,)
    dropout: float = 0.0
    baseline: str = "none"
    drop_features: tuple[str, ...] = ()  # calendar features the network does not use

    def __post_init__(self) -> None:
        # lists (from a YAML file, for example) become tuples, so settings can be compared
        object.__setattr__(self, "hidden", tuple(self.hidden))
        object.__setattr__(self, "drop_features", tuple(self.drop_features))
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if self.baseline not in BASELINES:
            raise ValueError(f"baseline must be one of {BASELINES}, not {self.baseline!r}")
        if any(width < 1 for width in self.hidden):
            raise ValueError("every hidden layer needs at least one unit")
        if self.kind != "mlp" and not self.hidden:
            raise ValueError(f"a network of the kind {self.kind} needs at least one hidden layer")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be at least 0 and below 1")
        unknown = [name for name in self.drop_features if name not in CALENDAR_FEATURES]
        if unknown:
            raise ValueError(f"only {CALENDAR_FEATURES} can be left out, not {unknown}")
        if len(set(self.drop_features)) != len(self.drop_features):
            raise ValueError("a feature can be left out only once")

    @property
    def kept_calendar(self) -> list[int]:
        """Columns of a sample with the calendar features that the network uses."""
        return [
            HISTORY_SIZE + number
            for number, name in enumerate(CALENDAR_FEATURES)
            if name not in self.drop_features
        ]


def dense_layers(size: int, widths: Sequence[int], dropout: float) -> tuple[nn.Sequential, int]:
    """Hidden layers with ReLU for ``size`` inputs, and the number of values they return."""
    layers: list[nn.Module] = []
    for width in widths:
        layers += [nn.Linear(size, width), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        size = width
    return nn.Sequential(*layers), size


class Body(nn.Module):
    """The part of a network before the output layer; ``size`` values per sample come out."""

    size: int

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        # not a weight: it is rebuilt from the settings and never sent or stored
        calendar = torch.tensor(config.kept_calendar, dtype=torch.long)
        self.register_buffer("calendar", calendar, persistent=False)


class DenseBody(Body):
    """Hidden layers that get the history and the calendar features at once."""

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__(config)
        self.layers, self.size = dense_layers(
            HISTORY_SIZE + len(self.calendar), config.hidden, config.dropout
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if len(self.calendar) < INPUT_SIZE - HISTORY_SIZE:
            inputs = torch.cat([inputs[:, :HISTORY_SIZE], inputs[:, self.calendar]], dim=1)
        return self.layers(inputs)


class RecurrentBody(Body):
    """An LSTM that reads the 7 days step by step, one hour or one day at a time.

    The state after the last step is joined with the calendar features of the
    day that is forecast; dense layers can follow.
    """

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__(config)
        units, *widths = config.hidden
        self.step = LSTM_STEP[config.kind]
        self.lstm = nn.LSTM(self.step, units, batch_first=True)
        # the forget gate starts open, so that what the first steps showed is not lost at once
        with torch.no_grad():
            self.lstm.bias_hh_l0[units : 2 * units] = 1.0
        self.dropout = nn.Dropout(config.dropout)
        self.layers, self.size = dense_layers(units + len(self.calendar), widths, config.dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        steps = inputs[:, :HISTORY_SIZE].reshape(len(inputs), -1, self.step)
        _, (state, _) = self.lstm(steps)
        joined = torch.cat([self.dropout(state[-1]), inputs[:, self.calendar]], dim=1)
        return self.layers(joined)


class ConvBody(Body):
    """Convolutions along the day.

    The 7 days lie on top of each other as 7 channels of 96 quarter-hours, so a
    filter sees the same time of the day on every day of the week. The result
    is joined with the calendar features of the day that is forecast.
    """

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__(config)
        layers: list[nn.Module] = []
        channels = HISTORY_DAYS
        for filters in config.hidden:
            layers += [
                nn.Conv1d(channels, filters, KERNEL_SIZE, padding=KERNEL_SIZE // 2),
                nn.ReLU(),
            ]
            channels = filters
        self.convolutions = nn.Sequential(*layers)
        self.dropout = nn.Dropout(config.dropout)
        self.size = channels * QUARTERS_PER_DAY + len(self.calendar)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        days = inputs[:, :HISTORY_SIZE].reshape(len(inputs), HISTORY_DAYS, QUARTERS_PER_DAY)
        found = self.convolutions(days).flatten(start_dim=1)
        return torch.cat([self.dropout(found), inputs[:, self.calendar]], dim=1)


BODIES = {
    "mlp": DenseBody,
    "lstm_hours": RecurrentBody,
    "lstm_days": RecurrentBody,
    "cnn": ConvBody,
}


class ForecastNet(nn.Module):
    def __init__(self, config: NetworkConfig | None = None) -> None:
        super().__init__()
        self.config = config or NetworkConfig()
        self.body = BODIES[self.config.kind](self.config)
        self.head = nn.Linear(self.body.size, OUTPUT_SIZE)
        if self.config.baseline != "none":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.head(self.body(inputs))
        if self.config.baseline == "none":
            return output
        return output + baseline_forecast(inputs[:, :HISTORY_SIZE], self.config.baseline)


def build_model(config: NetworkConfig | None = None, seed: int = 0) -> ForecastNet:
    """A new network; the same seed always gives the same starting weights."""
    generator_state = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        return ForecastNet(config)
    finally:
        torch.set_rng_state(generator_state)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
