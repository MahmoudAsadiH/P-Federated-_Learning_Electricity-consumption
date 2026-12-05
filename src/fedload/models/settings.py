"""A network together with the way it is trained, and the file with the chosen ones."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import yaml

from fedload.models.network import NetworkConfig
from fedload.models.training import TrainConfig

DEFAULT_MODEL_CONFIG = Path("configs/model.yaml")

NETWORK_FIELDS = {field.name for field in fields(NetworkConfig)}
TRAINING_FIELDS = {field.name for field in fields(TrainConfig)}


@dataclass(frozen=True)
class Setting:
    """A network and the way it is trained."""

    network: NetworkConfig
    training: TrainConfig

    def changed(self, **changes) -> Setting:
        """This setting with other values for fields of the network or the training."""
        unknown = set(changes) - NETWORK_FIELDS - TRAINING_FIELDS
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        network = {name: value for name, value in changes.items() if name in NETWORK_FIELDS}
        training = {name: value for name, value in changes.items() if name in TRAINING_FIELDS}
        return Setting(replace(self.network, **network), replace(self.training, **training))

    def as_dict(self) -> dict:
        """The setting as plain values, without the seed: a seed belongs to a run."""
        training = asdict(self.training)
        del training["seed"]
        network = {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in asdict(self.network).items()
        }
        return {"network": network, "training": training}

    @classmethod
    def from_dict(cls, values: Mapping) -> Setting:
        unknown = set(values) - {"network", "training"}
        if unknown:
            raise ValueError(f"a setting has a network and a training part, not {sorted(unknown)}")
        return cls(
            NetworkConfig(**values.get("network", {})), TrainConfig(**values.get("training", {}))
        )


def dump_settings(settings: Mapping[str, Setting]) -> str:
    """Named settings as YAML text."""
    plain = {name: setting.as_dict() for name, setting in settings.items()}
    return yaml.safe_dump(plain, sort_keys=False)


def load_settings(path: Path | str = DEFAULT_MODEL_CONFIG) -> dict[str, Setting]:
    """The named settings of a YAML file."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path} holds no settings")
    return {name: Setting.from_dict(values) for name, values in raw.items()}
