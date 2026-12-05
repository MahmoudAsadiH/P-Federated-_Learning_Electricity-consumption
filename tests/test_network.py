from dataclasses import replace

import numpy as np
import pytest
import torch

from fedload.data.calendar import CALENDAR_FEATURES
from fedload.data.windows import HISTORY_SIZE, INPUT_SIZE, OUTPUT_SIZE, Scaler
from fedload.models.naive import NAIVE_FORECASTS
from fedload.models.network import (
    BASELINES,
    KINDS,
    NetworkConfig,
    build_model,
    count_parameters,
)

# one small network of every kind
SMALL = {
    "mlp": NetworkConfig(kind="mlp", hidden=(16,)),
    "lstm_hours": NetworkConfig(kind="lstm_hours", hidden=(8, 6)),
    "lstm_days": NetworkConfig(kind="lstm_days", hidden=(8,)),
    "cnn": NetworkConfig(kind="cnn", hidden=(4, 3)),
}
# An LSTM forgets: after 168 steps nothing is left of the first hour in a network that
# has not been trained. For that kind only the last day is checked through the output.
LAST_DAY = (HISTORY_SIZE - 96, HISTORY_SIZE - 30, HISTORY_SIZE - 1)
WHOLE_WEEK = (0, 1, 95, 96, 400, *LAST_DAY)
HISTORY_POSITIONS = {kind: LAST_DAY if kind == "lstm_hours" else WHOLE_WEEK for kind in KINDS}


def random_inputs(count: int = 5, seed: int = 0) -> torch.Tensor:
    values = np.random.default_rng(seed).normal(size=(count, INPUT_SIZE))
    return torch.from_numpy(values.astype(np.float32))


def test_output_has_96_values_per_sample():
    assert build_model()(random_inputs(5)).shape == (5, OUTPUT_SIZE) == (5, 96)


def test_there_is_a_small_network_of_every_kind():
    assert set(SMALL) == set(KINDS)


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_gives_96_values_per_sample(kind):
    assert build_model(SMALL[kind])(random_inputs(5)).shape == (5, 96)
    assert build_model(SMALL[kind])(random_inputs(1)).shape == (1, 96)


def test_number_of_weights():
    default = INPUT_SIZE * 128 + 128 + 128 * OUTPUT_SIZE + OUTPUT_SIZE
    assert count_parameters(build_model()) == default == 99_936
    linear = build_model(NetworkConfig(hidden=()))
    assert count_parameters(linear) == INPUT_SIZE * OUTPUT_SIZE + OUTPUT_SIZE
    assert count_parameters(build_model(NetworkConfig(hidden=(64, 32)))) == (
        INPUT_SIZE * 64 + 64 + 64 * 32 + 32 + 32 * OUTPUT_SIZE + OUTPUT_SIZE
    )


def test_number_of_weights_of_the_lstm():
    calendar = INPUT_SIZE - HISTORY_SIZE
    # four gates, each with weights for the step and for the state, and two bias vectors
    by_hour = 4 * (4 * 32 + 32 * 32 + 2 * 32)
    plain = build_model(NetworkConfig(kind="lstm_hours", hidden=(32,)))
    assert count_parameters(plain) == by_hour + (32 + calendar) * OUTPUT_SIZE + OUTPUT_SIZE
    with_dense = build_model(NetworkConfig(kind="lstm_hours", hidden=(32, 20)))
    dense = (32 + calendar) * 20 + 20
    assert count_parameters(with_dense) == by_hour + dense + 20 * OUTPUT_SIZE + OUTPUT_SIZE

    by_day = 4 * (96 * 32 + 32 * 32 + 2 * 32)
    days = build_model(NetworkConfig(kind="lstm_days", hidden=(32,)))
    assert count_parameters(days) == by_day + (32 + calendar) * OUTPUT_SIZE + OUTPUT_SIZE


@pytest.mark.parametrize(
    ("kind", "steps", "values"), [("lstm_hours", 168, 4), ("lstm_days", 7, 96)]
)
def test_lstm_gets_the_whole_week_in_the_order_of_time(kind, steps, values):
    model = build_model(SMALL[kind])
    seen = []
    model.body.lstm.register_forward_pre_hook(lambda module, arguments: seen.append(arguments[0]))
    inputs = random_inputs(3)
    model(inputs)
    assert seen[0].shape == (3, steps, values)
    assert torch.equal(seen[0].reshape(3, -1), inputs[:, :HISTORY_SIZE])
    assert torch.equal(seen[0][:, 0], inputs[:, :values])
    assert torch.equal(seen[0][:, -1], inputs[:, HISTORY_SIZE - values : HISTORY_SIZE])


def test_forget_gate_of_the_lstm_starts_open():
    model = build_model(NetworkConfig(kind="lstm_hours", hidden=(8,)))
    bias = model.body.lstm.bias_hh_l0.detach()
    # torch orders the gates as input, forget, cell, output
    assert torch.equal(bias[8:16], torch.ones(8))
    assert not torch.equal(bias[:8], torch.ones(8))
    assert not torch.equal(bias[16:], torch.ones(16))


@pytest.mark.parametrize("kind", KINDS)
def test_dropout_works_while_training_only(kind):
    model = build_model(replace(SMALL[kind], dropout=0.5))
    inputs = random_inputs(4)
    model.train()
    torch.manual_seed(0)
    first = model(inputs)
    assert not torch.equal(first, model(inputs))
    model.eval()
    assert torch.equal(model(inputs), model(inputs))


def test_convolutions_get_one_channel_per_day():
    model = build_model(SMALL["cnn"])
    seen = []
    model.body.convolutions.register_forward_pre_hook(
        lambda module, arguments: seen.append(arguments[0])
    )
    inputs = random_inputs(3)
    model(inputs)
    assert seen[0].shape == (3, 7, 96)
    assert torch.equal(seen[0][:, 0], inputs[:, :96])  # the oldest day
    assert torch.equal(seen[0][:, -1], inputs[:, HISTORY_SIZE - 96 : HISTORY_SIZE])  # yesterday


def test_filter_does_not_reach_around_the_end_of_the_day():
    """Midnight is followed by the next day, not by the start of the same day."""
    convolutions = build_model(NetworkConfig(kind="cnn", hidden=(4,))).body.convolutions
    days = torch.from_numpy(np.random.default_rng(2).normal(size=(2, 7, 96)).astype(np.float32))
    changed = days.clone()
    changed[:, :, 95] += 4.0
    found, found_changed = convolutions(days), convolutions(changed)
    assert torch.equal(found[:, :, :93], found_changed[:, :, :93])
    assert not torch.equal(found[:, :, 93:], found_changed[:, :, 93:])


def test_number_of_weights_of_the_convolutional_network():
    calendar = INPUT_SIZE - HISTORY_SIZE
    model = build_model(NetworkConfig(kind="cnn", hidden=(16, 8)))
    convolutions = (7 * 5 * 16 + 16) + (16 * 5 * 8 + 8)  # 7 days in, filters of 5 quarter-hours
    head = (8 * 96 + calendar) * OUTPUT_SIZE + OUTPUT_SIZE
    assert count_parameters(model) == convolutions + head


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


@pytest.mark.parametrize("kind", KINDS)
def test_same_seed_gives_the_same_starting_weights_for_every_kind(kind):
    first, again = build_model(SMALL[kind], seed=3), build_model(SMALL[kind], seed=3)
    other = build_model(SMALL[kind], seed=4)
    pairs = zip(first.parameters(), again.parameters(), strict=True)
    assert all(torch.equal(a, b) for a, b in pairs)
    assert not torch.equal(first.head.weight, other.head.weight)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", list(NAIVE_FORECASTS))
def test_untrained_network_with_a_baseline_returns_that_naive_forecast(name, kind):
    rng = np.random.default_rng(1)
    history_kw = rng.gamma(2.0, 0.4, size=(6, HISTORY_SIZE)) - 0.5  # some values below zero
    scaler = Scaler.fit(history_kw)
    calendar = rng.integers(0, 2, size=(6, INPUT_SIZE - HISTORY_SIZE))
    inputs = np.concatenate([scaler.scale(history_kw), calendar], axis=1).astype(np.float32)

    model = build_model(replace(SMALL[kind], baseline=name))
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


@pytest.mark.parametrize("kind", KINDS)
def test_every_input_reaches_the_output_of_every_kind(kind):
    model = build_model(SMALL[kind])
    inputs = random_inputs(2)
    output = model(inputs)
    for position in (*HISTORY_POSITIONS[kind], *range(HISTORY_SIZE, INPUT_SIZE)):
        changed = inputs.clone()
        changed[:, position] += 3.0
        assert not torch.allclose(model(changed), output, atol=1e-7), position


def column(name: str) -> int:
    return HISTORY_SIZE + CALENDAR_FEATURES.index(name)


@pytest.mark.parametrize("kind", KINDS)
def test_feature_that_is_left_out_does_not_reach_the_output(kind):
    model = build_model(replace(SMALL[kind], drop_features=("year_sin", "year_cos")))
    inputs = random_inputs(3)

    changed = inputs.clone()
    changed[:, [column("year_sin"), column("year_cos")]] += 5.0
    assert torch.equal(model(inputs), model(changed))

    for name in set(CALENDAR_FEATURES) - {"year_sin", "year_cos"}:
        changed = inputs.clone()
        changed[:, column(name)] += 5.0
        assert not torch.allclose(model(inputs), model(changed)), name


@pytest.mark.parametrize("kind", KINDS)
def test_history_is_still_used_when_all_calendar_features_are_left_out(kind):
    model = build_model(replace(SMALL[kind], drop_features=CALENDAR_FEATURES))
    inputs = random_inputs(3)

    changed = inputs.clone()
    changed[:, HISTORY_SIZE:] += 5.0
    assert torch.equal(model(inputs), model(changed))

    for position in HISTORY_POSITIONS[kind]:
        changed = inputs.clone()
        changed[:, position] += 5.0
        assert not torch.allclose(model(inputs), model(changed)), position


def test_leaving_features_out_makes_the_first_layer_smaller():
    dropped = ("school_holiday", "year_sin", "year_cos")
    model = build_model(NetworkConfig(drop_features=dropped))
    assert model.body.layers[0].in_features == INPUT_SIZE - 3 == 680
    assert count_parameters(model) == 680 * 128 + 128 + 128 * OUTPUT_SIZE + OUTPUT_SIZE
    linear = build_model(NetworkConfig(hidden=(), drop_features=dropped))
    assert linear.head.in_features == 680


def test_only_weights_are_stored_and_sent():
    model = build_model(NetworkConfig(drop_features=("year_sin",)))
    assert set(model.state_dict()) == {
        "body.layers.0.weight",
        "body.layers.0.bias",
        "head.weight",
        "head.bias",
    }
    for kind in KINDS:
        model = build_model(replace(SMALL[kind], drop_features=("year_sin",)))
        stored = model.state_dict()
        assert set(stored) == {name for name, _ in model.named_parameters()}, kind
        assert sum(values.numel() for values in stored.values()) == count_parameters(model)


def test_baseline_does_not_depend_on_the_features_that_are_left_out():
    inputs = random_inputs(4)
    everything = build_model(NetworkConfig(baseline="median_7_days"))
    without = build_model(NetworkConfig(baseline="median_7_days", drop_features=CALENDAR_FEATURES))
    assert torch.equal(everything(inputs), without(inputs))


def test_settings_from_lists_equal_settings_from_tuples():
    from_lists = NetworkConfig(hidden=[64, 32], drop_features=["year_sin"])
    assert from_lists == NetworkConfig(hidden=(64, 32), drop_features=("year_sin",))
    assert hash(from_lists) == hash(NetworkConfig(hidden=(64, 32), drop_features=("year_sin",)))


@pytest.mark.parametrize(
    "arguments",
    [
        {"baseline": "last_month"},
        {"hidden": (64, 0)},
        {"dropout": 1.0},
        {"dropout": -0.1},
        {"drop_features": ("temperature",)},
        {"drop_features": ("year_sin", "year_sin")},
        {"kind": "transformer"},
        {"kind": "lstm_hours", "hidden": ()},
        {"kind": "lstm_days", "hidden": ()},
        {"kind": "cnn", "hidden": ()},
    ],
)
def test_wrong_settings_are_refused(arguments):
    with pytest.raises(ValueError):
        NetworkConfig(**arguments)
