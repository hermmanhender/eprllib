import json
import sys
from queue import Queue
from types import ModuleType, SimpleNamespace

import pytest

from eprllib.Agents.ObservationSpec import ObservationSpec
from eprllib.Environment.EnvironmentConfig import EnvironmentConfig
from eprllib.Environment.EnvironmentRunner import EnvironmentRunner
from eprllib.Utils.connector_utils import set_user_occupation_forecast_in_obs
from eprllib.Utils.constants import OCCUPATION_PROFILES, VALID_USER_TYPES
from eprllib.Utils.env_utils import (
    calculate_occupancy_forecast,
    validate_occupancy_forecast_fn,
)


@pytest.fixture
def runner_factory(monkeypatch, tmp_path):
    api_module = ModuleType("pyenergyplus.api")
    api_module.EnergyPlusAPI = lambda: SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pyenergyplus", ModuleType("pyenergyplus"))
    monkeypatch.setitem(sys.modules, "pyenergyplus.api", api_module)
    monkeypatch.setenv("PYTHONPATH", "")
    model = tmp_path / "model.epJSON"
    model.write_text(json.dumps({"RunPeriod": {"Run Period 1": {"end_month": 12, "end_day_of_month": 31}}}))

    def make_runner(forecast_fn=None):
        return EnvironmentRunner(
            episode=0, obs_queue=Queue(), act_queue=Queue(), infos_queue=Queue(),
            agents=[], filter_fn={}, action_mapper={}, connector_fn=None,
            observation_config={}, generals_config={"epjson_path": str(model)},
            actuator_config={}, ep_worker_path=str(tmp_path), occupancy_forecast_fn=forecast_fn,
        )

    return make_runner


def configure_runner(runner, timesteps=2):
    observation = ObservationSpec(
        variables=[("temperature", "zone")], user_occupation_forecast=True,
        occupation_schedule=("Schedule:Constant", "Schedule Value", "occupancy"),
        occupation_forecast_timesteps_per_hour=timesteps,
    ).build()
    runner.observation_config = {"agent": observation}
    runner.api.exchange = SimpleNamespace(
        zone_time_step_number=lambda state: 1, hour=lambda state: 23,
        day_of_month=lambda state: 5, month=lambda state: 1, year=lambda state: 2024,
        holiday_index=lambda state: 0, num_time_steps_in_hour=lambda state: timesteps,
    )
    return observation


def test_default_runner_and_profile(runner_factory):
    runner = runner_factory()
    assert runner.occupancy_forecast_fn is calculate_occupancy_forecast
    observation = configure_runner(runner)
    actual = runner.get_user_occupation_forecast(None, "agent")
    expected = calculate_occupancy_forecast(23, 5, 1, 2024, num_time_steps_in_hour=2)
    assert actual["agent: User Occupation Forecast: +0h1"] == expected[0][1]
    assert len(actual) == 48
    assert observation["user_type"] == VALID_USER_TYPES[0]


@pytest.mark.parametrize("profile", list(OCCUPATION_PROFILES))
@pytest.mark.parametrize("zone", ["daytime", "nightly"])
def test_base_forecast_uses_selected_profile_across_weekend(profile, zone):
    forecast = calculate_occupancy_forecast(
        23, 5, 1, 2024, profile, zone, confidence_level=1.0, lambdaa=0.0,
    )
    schedules = OCCUPATION_PROFILES[profile][f"zone_{zone}"]
    assert forecast[0][1] == schedules["weekdays"][23][0]
    assert forecast[1][1] == schedules["weekends"][0][0]
    assert len(forecast) == 24
    assert len(forecast[0]) == 6


def test_custom_forecast_and_connector_indices(runner_factory):
    calls = []

    def custom(*args):
        calls.append(args)
        return {hour: {step: 0.25 for step in range(1, args[-1] + 1)} for hour in range(24)}

    config = EnvironmentConfig()
    config.generals(occupancy_forecast_fn=custom)
    runner = runner_factory(config.occupancy_forecast_fn)
    observation = configure_runner(runner)
    result = runner.get_user_occupation_forecast(None, "agent")
    indexed, size = set_user_occupation_forecast_in_obs(
        {"agents_config": {"agent": {"observation": observation}}}, "agent", {}
    )
    assert calls == [(23, 5, 1, 2024, observation["user_type"], observation["zone_type"], 24, 0.95, 0.05, 2)]
    assert set(result) == set(indexed)
    assert size == 48
    assert set(result.values()) == {0.25}


@pytest.mark.parametrize("bad", [42, lambda hour: {}])
def test_invalid_callable_rejected(runner_factory, bad):
    with pytest.raises(TypeError, match="occupancy_forecast_fn"):
        runner_factory(bad)
    with pytest.raises(TypeError, match="occupancy_forecast_fn"):
        EnvironmentConfig().generals(occupancy_forecast_fn=bad)


@pytest.mark.parametrize("bad_result", [
    None,
    {},
    {hour: {} for hour in range(24)},
    {hour: {1: float("nan"), 2: 0.5} for hour in range(24)},
    {hour: {1: 1.1, 2: 0.5} for hour in range(24)},
    {hour: {1: "0.5", 2: 0.5} for hour in range(24)},
])
def test_invalid_forecast_rejected(runner_factory, bad_result):
    runner = runner_factory(lambda *args: bad_result)
    configure_runner(runner)
    with pytest.raises(ValueError, match="occupancy_forecast_fn"):
        runner.get_user_occupation_forecast(None, "agent")


def test_timestep_count_must_match_simulation(runner_factory):
    runner = runner_factory()
    configure_runner(runner)
    runner.observation_config["agent"]["occupation_forecast_timesteps_per_hour"] = 3
    with pytest.raises(ValueError, match="must match the EnergyPlus"):
        runner.get_user_occupation_forecast(None, "agent")


def test_bad_timestep_configuration():
    with pytest.raises(ValueError, match="positive integer"):
        ObservationSpec(occupation_forecast_timesteps_per_hour=0)


def test_default_callable_selection():
    assert validate_occupancy_forecast_fn(None) is calculate_occupancy_forecast
