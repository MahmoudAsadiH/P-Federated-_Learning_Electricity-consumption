import numpy as np
import pytest
import torch

from fedload.evaluation.metrics import METRICS, household_metrics
from fedload.experiments.common import (
    environment,
    forecast_metrics,
    load_households,
    model_metrics,
)
from fedload.models.naive import median_7_days
from fedload.models.network import NetworkConfig, build_model
from fedload.models.training import forecast_kw


def test_households_of_a_role_are_loaded_in_the_order_of_the_overview(prepared):
    config, overview = prepared
    expected = overview[overview["role"] == "development"]
    households = load_households(config, "development")
    assert [household.household_id for household in households] == list(expected["household_id"])
    assert [household.type for household in households] == list(expected["type"])
    assert all(len(household.data.samples["test"]) == 47 for household in households)


def test_unknown_role_is_refused(prepared):
    config, _ = prepared
    with pytest.raises(ValueError, match="no households"):
        load_households(config, "spare")


def test_errors_of_a_forecast_are_those_of_the_period_in_kw(prepared):
    config, _ = prepared
    household = load_households(config, "development")[0]
    samples = household.data.samples["validation"]
    forecast = median_7_days(samples.history)
    expected = household_metrics(samples.target, forecast, household.data.naive_scale)
    assert forecast_metrics(household, "validation", forecast) == expected
    assert set(expected) == set(METRICS)


def test_errors_of_a_model_use_its_forecast_in_kw(prepared):
    config, _ = prepared
    household = load_households(config, "development")[0]
    model = build_model(NetworkConfig(baseline="median_7_days"))
    # an untrained network with a baseline returns the naive forecast
    naive = forecast_metrics(
        household, "test", median_7_days(household.data.samples["test"].history)
    )
    assert model_metrics(model, household, "test") == pytest.approx(naive, rel=1e-5)
    forecast = forecast_kw(model, household.data, "test")
    assert model_metrics(model, household, "test") == forecast_metrics(household, "test", forecast)
    assert np.isfinite(list(naive.values())).all()


def test_environment_names_the_versions_and_the_threads():
    record = environment()
    assert record["torch"] == torch.__version__
    assert record["numpy"] == np.__version__
    assert record["threads"] == torch.get_num_threads()
    assert {"python", "pandas", "scipy", "machine", "system"} <= set(record)
