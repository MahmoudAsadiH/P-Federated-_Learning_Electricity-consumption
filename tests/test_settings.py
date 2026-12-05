from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fedload.models.network import NetworkConfig, build_model, count_parameters
from fedload.models.settings import DEFAULT_MODEL_CONFIG, Setting, dump_settings, load_settings
from fedload.models.training import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
START = Setting(NetworkConfig(), TrainConfig())


def test_setting_changes_fields_of_the_network_and_of_the_training():
    changed = START.changed(baseline="median_7_days", loss="huber", learning_rate=3e-3)
    assert changed.network == replace(START.network, baseline="median_7_days")
    assert changed.training == replace(START.training, loss="huber", learning_rate=3e-3)
    assert START.network.baseline == "none"  # the setting it came from is not touched
    with pytest.raises(ValueError, match="unknown settings"):
        START.changed(momentum=0.9)


def test_wrong_value_in_a_change_is_refused():
    with pytest.raises(ValueError):
        START.changed(loss="l3")
    with pytest.raises(ValueError):
        START.changed(kind="lstm_hours", hidden=())


def test_setting_as_plain_values_can_be_read_back():
    setting = START.changed(hidden=(64, 32), drop_features=("year_sin", "year_cos"), seed=7)
    plain = setting.as_dict()
    assert "seed" not in plain["training"]
    assert plain["network"]["hidden"] == [64, 32]
    assert yaml.safe_load(yaml.safe_dump(plain)) == plain
    assert Setting.from_dict(plain) == replace(setting, training=replace(setting.training, seed=0))


def test_settings_file_round_trip(tmp_path):
    settings = {
        "local": START.changed(hidden=(), baseline="median_7_days", weight_decay=1e-4),
        "central": START.changed(kind="cnn", hidden=(16, 8), learning_rate=3e-4, dropout=0.1),
    }
    path = tmp_path / "model.yaml"
    path.write_text("# chosen on the development households\n" + dump_settings(settings))
    assert load_settings(path) == settings
    assert list(load_settings(path)) == ["local", "central"]


def test_settings_file_may_leave_defaults_out(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("shared:\n  network:\n    hidden: [64]\n")
    assert load_settings(path) == {"shared": Setting(NetworkConfig(hidden=(64,)), TrainConfig())}


@pytest.mark.parametrize(
    "text",
    ["", "shared:\n  optimiser:\n    name: sgd\n", "shared:\n  network:\n    layers: 3\n"],
)
def test_wrong_settings_file_is_refused(tmp_path, text):
    path = tmp_path / "model.yaml"
    path.write_text(text)
    with pytest.raises((ValueError, TypeError)):
        load_settings(path)


# ---------------------------------------------------------------- the settings of the project


def test_settings_of_the_project_are_the_ones_the_model_search_kept():
    settings = load_settings(ROOT / DEFAULT_MODEL_CONFIG)
    results = ROOT / "results" / "model_selection"
    assert settings == load_settings(results / "chosen.yaml")

    # one network for both ways of training, only the learning rate differs
    local, central = settings["local"], settings["central"]
    assert local.network == central.network
    assert replace(local.training, learning_rate=1.0) == replace(
        central.training, learning_rate=1.0
    )

    # the files of the search say the same
    choices = pd.read_csv(results / "choices.csv")
    last = choices[choices["kept"]].iloc[-1]
    assert last["local_learning_rate"] == pytest.approx(local.training.learning_rate)
    assert last["central_learning_rate"] == pytest.approx(central.training.learning_rate)
    assert last["weights"] == count_parameters(build_model(local.network))
    assert (choices.groupby("step")["kept"].sum() == 1).all()
