import numpy as np
import pytest
import torch

from fedload.data.windows import INPUT_SIZE, OUTPUT_SIZE
from fedload.experiments.common import load_households
from fedload.models.network import NetworkConfig
from fedload.models.reference import pooled, train_central, train_local
from fedload.models.training import TrainConfig, loss_of

SHORT = TrainConfig(epochs=3, patience=2, seed=1)


@pytest.fixture(scope="module")
def households(prepared):
    config, _ = prepared
    return [household.data for household in load_households(config, "development")]


def same_weights(first, second) -> bool:
    pairs = zip(first.parameters(), second.parameters(), strict=True)
    return all(torch.equal(a, b) for a, b in pairs)


def test_local_model_is_trained_on_the_household_and_stops_on_its_validation_period(households):
    data = households[0]
    model, result = train_local(data, NetworkConfig(), SHORT)
    assert 0 <= result.best_epoch <= result.epochs <= 3
    assert len(result.validation_loss) == result.epochs
    # the model has the weights with the lowest validation loss, from before or during training
    validation = loss_of(model, data.inputs("validation"), data.targets("validation"))
    assert validation == pytest.approx(min(result.start_loss, *result.validation_loss))
    assert not model.training


def test_local_models_repeat_with_the_seed_and_differ_between_households(households):
    first, _ = train_local(households[0], NetworkConfig(), SHORT)
    again, _ = train_local(households[0], NetworkConfig(), SHORT)
    other_seed, _ = train_local(households[0], NetworkConfig(), TrainConfig(epochs=3, seed=2))
    other_household, _ = train_local(households[1], NetworkConfig(), SHORT)
    assert same_weights(first, again)
    assert not same_weights(first, other_seed)
    assert not same_weights(first, other_household)


def test_pooled_puts_the_samples_of_all_households_below_each_other(households):
    inputs, targets = pooled(households, "train")
    sizes = [len(data.samples["train"]) for data in households]
    assert inputs.shape == (sum(sizes), INPUT_SIZE)
    assert targets.shape == (sum(sizes), OUTPUT_SIZE)
    np.testing.assert_array_equal(inputs[: sizes[0]], households[0].inputs("train"))
    np.testing.assert_array_equal(targets[-sizes[-1] :], households[-1].targets("train"))

    validation_inputs, _ = pooled(households, "validation")
    assert len(validation_inputs) == sum(len(data.samples["validation"]) for data in households)


def test_central_model_of_one_household_is_its_local_model(households):
    local, local_result = train_local(households[2], NetworkConfig(), SHORT)
    central, central_result = train_central([households[2]], NetworkConfig(), SHORT)
    assert same_weights(local, central)
    assert central_result.validation_loss == local_result.validation_loss


def test_central_model_learns_from_every_household(households):
    everyone, result = train_central(households, NetworkConfig(), SHORT)
    without_last, _ = train_central(households[:-1], NetworkConfig(), SHORT)
    without_first, _ = train_central(households[1:], NetworkConfig(), SHORT)
    assert not same_weights(everyone, without_last)
    assert not same_weights(everyone, without_first)
    # the validation loss is that of the validation samples of all households
    assert loss_of(everyone, *pooled(households, "validation")) == pytest.approx(
        min(result.start_loss, *result.validation_loss)
    )


def test_central_model_needs_households():
    with pytest.raises(ValueError):
        train_central([], NetworkConfig(), SHORT)
