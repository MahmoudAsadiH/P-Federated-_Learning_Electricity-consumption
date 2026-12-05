import math

import numpy as np
import pytest
import torch

from fedload.data.store import household_path
from fedload.data.windows import INPUT_SIZE, OUTPUT_SIZE, HouseholdData
from fedload.models import training
from fedload.models.naive import median_7_days
from fedload.models.network import NetworkConfig, build_model
from fedload.models.training import (
    TrainConfig,
    fit,
    forecast_kw,
    loss_of,
    predict,
    seed_everything,
)


def make_problem(count: int = 96, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Samples whose target can be learned from the input."""
    rng = np.random.default_rng(seed)
    inputs = rng.normal(size=(count, INPUT_SIZE)).astype(np.float32)
    weights = np.random.default_rng(99).normal(size=(INPUT_SIZE, OUTPUT_SIZE)) / 26.0
    targets = np.tanh(inputs @ weights) + 0.05 * rng.normal(size=(count, OUTPUT_SIZE))
    return inputs, targets.astype(np.float32)


def weights_of(model) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])


def test_training_lowers_the_loss():
    inputs, targets = make_problem()
    model = build_model()
    before = loss_of(model, inputs, targets)
    result = fit(model, inputs, targets, TrainConfig(epochs=30))
    assert result.epochs == 30 and len(result.train_loss) == 30
    assert result.train_loss[-1] < 0.5 * result.train_loss[0]
    assert loss_of(model, inputs, targets) < 0.5 * before
    assert result.seconds > 0


@pytest.mark.parametrize("loss", ["l1", "mse", "huber"])
def test_every_loss_can_be_trained(loss):
    inputs, targets = make_problem()
    model = build_model()
    result = fit(model, inputs, targets, TrainConfig(epochs=10, loss=loss))
    assert result.train_loss[-1] < result.train_loss[0]


def test_same_seed_gives_the_same_model():
    inputs, targets = make_problem()
    config = TrainConfig(epochs=3, seed=7)
    first, again, other = build_model(), build_model(), build_model()
    fit(first, inputs, targets, config)
    seed_everything(123)  # whatever happened before must not matter
    fit(again, inputs, targets, config)
    fit(other, inputs, targets, TrainConfig(epochs=3, seed=8))
    assert torch.equal(weights_of(first), weights_of(again))
    assert not torch.equal(weights_of(first), weights_of(other))


def test_same_seed_gives_the_same_model_with_dropout():
    inputs, targets = make_problem()
    network = NetworkConfig(dropout=0.2)
    first, again = build_model(network), build_model(network)
    fit(first, inputs, targets, TrainConfig(epochs=2, seed=1))
    torch.rand(5)
    fit(again, inputs, targets, TrainConfig(epochs=2, seed=1))
    assert torch.equal(weights_of(first), weights_of(again))


def test_training_leaves_the_random_generator_alone():
    inputs, targets = make_problem(count=16)
    torch.manual_seed(11)
    expected = torch.rand(3)
    torch.manual_seed(11)
    fit(build_model(), inputs, targets, TrainConfig(epochs=1))
    assert torch.equal(torch.rand(3), expected)


def test_without_validation_samples_all_epochs_are_run():
    inputs, targets = make_problem(count=32)
    result = fit(build_model(), inputs, targets, TrainConfig(epochs=4, patience=1))
    assert result.epochs == 4
    assert result.validation_loss == []
    assert result.best_epoch == 4


def test_early_stopping_gives_back_the_weights_of_the_best_epoch():
    inputs, targets = make_problem(count=32)
    # validation targets that have nothing to do with the inputs: fitting the
    # training samples soon makes the validation loss worse
    rng = np.random.default_rng(5)
    validation = (
        rng.normal(size=(64, INPUT_SIZE)).astype(np.float32),
        rng.normal(size=(64, OUTPUT_SIZE)).astype(np.float32),
    )
    model = build_model()
    config = TrainConfig(epochs=200, patience=3, learning_rate=3e-3)
    result = fit(model, inputs, targets, config, validation=validation)

    assert result.epochs < 200
    assert result.epochs == result.best_epoch + 3
    assert len(result.validation_loss) == result.epochs
    best = min(result.validation_loss)
    assert result.validation_loss[result.best_epoch - 1] == best
    assert result.validation_loss[-1] > best
    assert loss_of(model, *validation) == pytest.approx(best, rel=1e-6)


def test_model_that_training_cannot_improve_keeps_its_starting_weights():
    """A network that starts at a naive forecast never comes back worse than that forecast."""
    rng = np.random.default_rng(6)
    validation_inputs = rng.normal(size=(40, INPUT_SIZE)).astype(np.float32)
    model = build_model(NetworkConfig(baseline="median_7_days"))
    start = weights_of(model).clone()
    # on the validation samples the naive forecast is exactly right, on the training
    # samples the targets are noise
    perfect = predict(model, validation_inputs)
    inputs = rng.normal(size=(32, INPUT_SIZE)).astype(np.float32)
    noise = rng.normal(size=(32, OUTPUT_SIZE)).astype(np.float32)

    config = TrainConfig(epochs=50, patience=4, learning_rate=1e-2)
    result = fit(model, inputs, noise, config, validation=(validation_inputs, perfect))

    assert result.start_loss == 0.0
    assert result.best_epoch == 0
    assert result.epochs == 4  # stopped after ``patience`` epochs without improvement
    assert min(result.validation_loss) > 0.0
    assert torch.equal(weights_of(model), start)
    np.testing.assert_array_equal(predict(model, validation_inputs), perfect)


def test_validation_loss_before_training_is_recorded():
    inputs, targets = make_problem(count=32)
    validation = make_problem(count=32, seed=1)
    model = build_model()
    before = loss_of(model, *validation)
    result = fit(model, inputs, targets, TrainConfig(epochs=3), validation=validation)
    assert result.start_loss == before
    assert result.best_epoch >= 1 and min(result.validation_loss) < before
    assert fit(build_model(), inputs, targets, TrainConfig(epochs=1)).start_loss is None


def test_validation_samples_are_not_trained_on():
    inputs, targets = make_problem(count=32)
    validation = make_problem(count=32, seed=1)
    with_validation, without = build_model(), build_model()
    config = TrainConfig(epochs=3, patience=10)
    result = fit(with_validation, inputs, targets, config, validation=validation)
    fit(without, inputs, targets, config)
    assert result.best_epoch == 3  # still improving, so the last weights are kept
    assert torch.equal(weights_of(with_validation), weights_of(without))


def test_proximal_term_keeps_the_weights_near_the_start():
    inputs, targets = make_problem()
    start = weights_of(build_model())
    free, held = build_model(), build_model()
    fit(free, inputs, targets, TrainConfig(epochs=10))
    fit(held, inputs, targets, TrainConfig(epochs=10, proximal_mu=1.0))
    moved_free = torch.linalg.norm(weights_of(free) - start).item()
    moved_held = torch.linalg.norm(weights_of(held) - start).item()
    assert 0 < moved_held < 0.8 * moved_free


def test_reported_training_loss_does_not_include_the_proximal_term():
    inputs, targets = make_problem(count=32)
    plain = fit(build_model(), inputs, targets, TrainConfig(epochs=1, batch_size=32))
    proximal = fit(
        build_model(), inputs, targets, TrainConfig(epochs=1, batch_size=32, proximal_mu=5.0)
    )
    # one batch per epoch: the loss is measured before the first step in both runs
    assert proximal.train_loss[0] == pytest.approx(plain.train_loss[0], rel=1e-6)


def test_frozen_layers_do_not_change():
    inputs, targets = make_problem()
    model = build_model()
    body_before = [parameter.detach().clone() for parameter in model.body.parameters()]
    head_before = model.head.weight.detach().clone()
    model.body.requires_grad_(False)
    fit(model, inputs, targets, TrainConfig(epochs=3, weight_decay=0.01, proximal_mu=0.1))
    pairs = zip(model.body.parameters(), body_before, strict=True)
    assert all(torch.equal(now, before) for now, before in pairs)
    assert not torch.equal(model.head.weight, head_before)


def test_model_without_trainable_weights_is_refused():
    inputs, targets = make_problem(count=8)
    model = build_model()
    model.requires_grad_(False)
    with pytest.raises(ValueError):
        fit(model, inputs, targets, TrainConfig(epochs=1))


def test_network_that_starts_at_the_naive_forecast_still_learns():
    inputs, targets = make_problem()
    model = build_model(NetworkConfig(baseline="median_7_days"))
    body_before = model.body.layers[0].weight.detach().clone()
    result = fit(model, inputs, targets, TrainConfig(epochs=20))
    assert result.train_loss[-1] < 0.7 * result.train_loss[0]
    assert not torch.equal(model.body.layers[0].weight, body_before)
    assert model.head.weight.abs().sum() > 0


@pytest.mark.parametrize(
    "network",
    [
        NetworkConfig(kind="lstm_hours", hidden=(16,)),
        NetworkConfig(kind="lstm_days", hidden=(16,)),
        NetworkConfig(kind="cnn", hidden=(8, 4)),
    ],
    ids=["lstm_hours", "lstm_days", "cnn"],
)
def test_other_kinds_of_network_train_and_repeat_with_the_seed(network):
    inputs, targets = make_problem(count=64)
    settings = TrainConfig(epochs=8, learning_rate=3e-3, seed=4)
    model = build_model(network, seed=4)
    before = loss_of(model, inputs, targets)
    result = fit(model, inputs, targets, settings)
    assert result.train_loss[-1] < result.train_loss[0]
    assert loss_of(model, inputs, targets) < before

    again = build_model(network, seed=4)
    fit(again, inputs, targets, settings)
    assert torch.equal(weights_of(model), weights_of(again))


def test_predict_gives_an_array_and_keeps_the_mode_of_the_model():
    inputs, _ = make_problem(count=8)
    model = build_model(NetworkConfig(dropout=0.5))
    model.train()
    first, second = predict(model, inputs), predict(model, inputs)
    assert isinstance(first, np.ndarray) and first.dtype == np.float32
    assert first.shape == (8, OUTPUT_SIZE)
    assert np.array_equal(first, second)  # no dropout while predicting
    assert model.training
    model.eval()
    loss_of(model, inputs, first)
    assert not model.training


def test_model_is_ready_to_predict_after_training():
    inputs, targets = make_problem(count=16)
    model = build_model(NetworkConfig(dropout=0.5))
    fit(model, inputs, targets, TrainConfig(epochs=1))
    assert not model.training


def test_loss_that_is_not_a_number_stops_the_training():
    inputs, targets = make_problem(count=16)
    broken = targets.copy()
    broken[3, 5] = np.nan
    with pytest.raises(FloatingPointError, match="training loss"):
        fit(build_model(), inputs, broken, TrainConfig(epochs=2))
    with pytest.raises(FloatingPointError, match="validation loss .* before training"):
        fit(build_model(), inputs, targets, TrainConfig(epochs=2), validation=(inputs, broken))


def test_validation_loss_that_stops_being_a_number_stops_training(monkeypatch):
    inputs, targets = make_problem(count=16)
    losses = iter([1.0, 0.9, float("nan")])  # before training, after epoch 1, after epoch 2
    monkeypatch.setattr(training, "loss_of", lambda *arguments: next(losses))
    with pytest.raises(FloatingPointError, match="validation loss is not a number in epoch 2"):
        fit(build_model(), inputs, targets, TrainConfig(epochs=5), validation=(inputs, targets))


def test_samples_and_targets_must_belong_together():
    inputs, targets = make_problem(count=16)
    with pytest.raises(ValueError):
        fit(build_model(), inputs, targets[:10], TrainConfig(epochs=1))
    with pytest.raises(ValueError):
        fit(build_model(), inputs[:0], targets[:0], TrainConfig(epochs=1))


@pytest.mark.parametrize(
    "arguments",
    [
        {"loss": "mape"},
        {"epochs": 0},
        {"batch_size": 0},
        {"patience": 0},
        {"learning_rate": 0.0},
        {"weight_decay": -1.0},
        {"proximal_mu": -0.1},
    ],
)
def test_wrong_settings_are_refused(arguments):
    with pytest.raises(ValueError):
        TrainConfig(**arguments)


def test_forecast_in_kw_uses_the_scaling_of_the_household(prepared):
    config, overview = prepared
    household_id = overview["household_id"].iloc[0]
    data = HouseholdData.from_file(household_path(config.processed_dir, household_id), config.split)
    samples = data.samples["test"]

    model = build_model(NetworkConfig(baseline="median_7_days"))
    forecast = forecast_kw(model, data, "test")
    assert forecast.shape == samples.target.shape
    np.testing.assert_allclose(forecast, median_7_days(samples.history), atol=1e-5)

    # a model for one household can be trained on the samples as they come from the data module
    result = fit(
        model,
        data.inputs("train"),
        data.targets("train"),
        TrainConfig(epochs=2),
        validation=(data.inputs("validation"), data.targets("validation")),
    )
    assert result.epochs == 2 and all(math.isfinite(loss) for loss in result.validation_loss)
