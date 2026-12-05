import numpy as np
import pytest
import torch

from fedload.data.windows import HISTORY_SIZE, INPUT_SIZE, OUTPUT_SIZE, Scaler
from fedload.models.naive import NAIVE_FORECASTS
from fedload.models.network import (
    BASELINES,
    NetworkConfig,
    build_model,
    count_parameters,
)


def random_inputs(count: int = 5, seed: int = 0) -> torch.Tensor:
    values = np.random.default_rng(seed).normal(size=(count, INPUT_SIZE))
    return torch.from_numpy(values.astype(np.float32))


def test_output_has_96_values_per_sample():
    assert build_model()(random_inputs(5)).shape == (5, OUTPUT_SIZE) == (5, 96)


def test_number_of_weights():
    default = INPUT_SIZE * 128 + 128 + 128 * OUTPUT_SIZE + OUTPUT_SIZE
    assert count_parameters(build_model()) == default == 99_936
    linear = build_model(NetworkConfig(hidden=()))
    assert count_parameters(linear) == INPUT_SIZE * OUTPUT_SIZE + OUTPUT_SIZE
    assert count_parameters(build_model(NetworkConfig(hidden=(64, 32)))) == (
        INPUT_SIZE * 64 + 64 + 64 * 32 + 32 + 32 * OUTPUT_SIZE + OUTPUT_SIZE
    )


def test_same_seed_gives_the_same_starting_weights():
    first, again, other = build_model(seed=3), build_model(seed=3), build_model(seed=4)
    pairs = zip(first.parameters(), again.parameters(), strict=True)
    assert all(torch.equal(a, b) for a, b in pairs)
    assert not torch.equal(first.head.weight, other.head.weight)


def test_building_a_model_leaves_the_random_generator_alone():
    torch.manual_seed(11)
    expected = torch.rand(3)
    torch.manual_seed(11)
    build_model(seed=5)
    assert torch.equal(torch.rand(3), expected)


def test_every_naive_forecast_can_be_a_baseline():
    assert set(BASELINES) == {"none", *NAIVE_FORECASTS}


@pytest.mark.parametrize("name", list(NAIVE_FORECASTS))
def test_untrained_network_with_a_baseline_returns_that_naive_forecast(name):
    rng = np.random.default_rng(1)
    history_kw = rng.gamma(2.0, 0.4, size=(6, HISTORY_SIZE)) - 0.5  # some values below zero
    scaler = Scaler.fit(history_kw)
    calendar = rng.integers(0, 2, size=(6, INPUT_SIZE - HISTORY_SIZE))
    inputs = np.concatenate([scaler.scale(history_kw), calendar], axis=1).astype(np.float32)

    model = build_model(NetworkConfig(baseline=name))
    with torch.no_grad():
        output = model(torch.from_numpy(inputs)).numpy()

    expected = NAIVE_FORECASTS[name](history_kw)
    np.testing.assert_allclose(scaler.unscale(output), expected, atol=1e-5)


def test_network_without_a_baseline_starts_somewhere_else():
    inputs = random_inputs(4)
    plain = build_model(NetworkConfig(baseline="none"))(inputs)
    with_baseline = build_model(NetworkConfig(baseline="median_7_days"))(inputs)
    assert not torch.allclose(plain, with_baseline)


def test_calendar_features_reach_the_output():
    inputs = random_inputs(3)
    changed = inputs.clone()
    changed[:, HISTORY_SIZE:] += 1.0
    model = build_model()
    assert not torch.allclose(model(inputs), model(changed))


@pytest.mark.parametrize(
    "arguments",
    [{"baseline": "last_month"}, {"hidden": (64, 0)}, {"dropout": 1.0}, {"dropout": -0.1}],
)
def test_wrong_settings_are_refused(arguments):
    with pytest.raises(ValueError):
        NetworkConfig(**arguments)
