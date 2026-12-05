"""The network that forecasts the next day.

Input: the scaled net load of the last 7 days (672 values, oldest first)
followed by the calendar features of the day that is forecast. Output: the 96
scaled values of that day.

The network is a small multilayer perceptron, split in a ``body`` (the hidden
layers) and a ``head`` (the output layer), so that the output layer can be
trained on its own when a shared model is fine-tuned for one household.

With ``baseline`` set to a naive forecast the network does not predict the day
itself but a correction on top of that naive forecast. The output layer then
starts at zero, so an untrained network returns the naive forecast exactly.

Calendar features can be left out with ``drop_features``. The samples keep all
their columns; the network just does not look at the ones that are named.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from fedload.data.calendar import CALENDAR_FEATURES
from fedload.data.sources import QUARTERS_PER_DAY
from fedload.data.windows import HISTORY_DAYS, HISTORY_SIZE, INPUT_SIZE, OUTPUT_SIZE

BASELINES = ("none", "yesterday", "week_ago", "mean_7_days", "median_7_days")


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
    hidden: tuple[int, ...] = (128,)  # width of every hidden layer; () gives a linear model
    dropout: float = 0.0
    baseline: str = "none"
    drop_features: tuple[str, ...] = ()  # calendar features the network does not use

    def __post_init__(self) -> None:
        # lists (from a YAML file, for example) become tuples, so settings can be compared
        object.__setattr__(self, "hidden", tuple(self.hidden))
        object.__setattr__(self, "drop_features", tuple(self.drop_features))
        if self.baseline not in BASELINES:
            raise ValueError(f"baseline must be one of {BASELINES}, not {self.baseline!r}")
        if any(width < 1 for width in self.hidden):
            raise ValueError("every hidden layer needs at least one unit")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be at least 0 and below 1")
        unknown = [name for name in self.drop_features if name not in CALENDAR_FEATURES]
        if unknown:
            raise ValueError(f"only {CALENDAR_FEATURES} can be left out, not {unknown}")
        if len(set(self.drop_features)) != len(self.drop_features):
            raise ValueError("a feature can be left out only once")

    @property
    def kept_inputs(self) -> list[int]:
        """Columns of a sample that the network uses: the history and the kept features."""
        calendar = [
            HISTORY_SIZE + number
            for number, name in enumerate(CALENDAR_FEATURES)
            if name not in self.drop_features
        ]
        return [*range(HISTORY_SIZE), *calendar]


class ForecastNet(nn.Module):
    def __init__(self, config: NetworkConfig | None = None) -> None:
        super().__init__()
        self.config = config or NetworkConfig()
        kept = self.config.kept_inputs
        # not a weight: it is rebuilt from the settings and never sent or stored
        self.register_buffer("kept", torch.tensor(kept), persistent=False)
        layers: list[nn.Module] = []
        size = len(kept)
        for width in self.config.hidden:
            layers += [nn.Linear(size, width), nn.ReLU()]
            if self.config.dropout > 0:
                layers.append(nn.Dropout(self.config.dropout))
            size = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(size, OUTPUT_SIZE)
        if self.config.baseline != "none":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        used = inputs if len(self.kept) == INPUT_SIZE else inputs[:, self.kept]
        output = self.head(self.body(used))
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
