import json
import importlib
import sys
from fractions import Fraction
from queue import Queue
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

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
    for count in (0, 7, True):
        with pytest.raises(ValueError, match="integer between 1 and 6"):
            ObservationSpec(occupation_forecast_timesteps_per_hour=count)


def test_default_callable_selection():
    assert validate_occupancy_forecast_fn(None) is calculate_occupancy_forecast


def test_real_probabilities_are_converted_for_filters(runner_factory):
    runner = runner_factory(lambda *args: {
        hour: {step: Fraction(1, 2) for step in range(1, args[-1] + 1)}
        for hour in range(24)
    })
    configure_runner(runner)
    assert all(type(value) is float for value in runner.get_user_occupation_forecast(None, "agent").values())


def test_forecast_failure_wakes_waiters_and_stops_simulation(runner_factory, monkeypatch):
    runner = runner_factory(lambda *args: {})
    configure_runner(runner)
    runner.agents = ["agent"]
    runner.api.runtime = SimpleNamespace(stop_simulation=Mock())
    monkeypatch.setattr(runner, "_init_callback", lambda state: True)
    for method in (
        "get_variables_state", "get_internal_variables_state", "get_meters_state",
        "get_simulation_parameters_values", "get_zone_simulation_parameters_values",
        "get_weather_prediction", "get_actuators_state", "get_other_obs",
    ):
        monkeypatch.setattr(runner, method, lambda *args: {})

    runner._collect_obs(None)

    assert runner.obs_event.is_set() and runner.infos_event.is_set()
    assert runner.simulation_complete
    runner.api.runtime.stop_simulation.assert_called_once_with(None)
    with pytest.raises(ValueError, match="hour keys"):
        runner.raise_occupancy_forecast_error()


@pytest.mark.parametrize("environment_name", ["SingleAgentEnvironment", "MultiAgentEnvironment"])
def test_reset_passes_callable_and_propagates_callback_error(environment_name, runner_factory, monkeypatch):
    module = importlib.import_module(f"eprllib.Environment.{environment_name}")
    environment = getattr(module, environment_name).__new__(getattr(module, environment_name))
    custom = lambda *args: {}
    runner = runner_factory(custom)
    error = ValueError("invalid occupancy forecast")
    runner.occupancy_forecast_error = error
    runner.start = lambda: runner.obs_event.set()
    constructor = Mock(return_value=runner)
    monkeypatch.setattr(module, "EnvironmentRunner", constructor)
    environment.env_config = {
        "agents_config": {}, "occupancy_forecast_fn": custom, "ep_terminal_output": False,
        "timeout": 1, "epw_path": "", "output_path": "", "epjson_path": "", "evaluation": False,
    }
    environment.episode_fn = SimpleNamespace(
        get_episode_config=lambda config: config, get_episode_agents=lambda agents: [],
    )
    environment.possible_agents = []
    environment.filter_fn = {}
    environment.action_mapper_fn = {}
    environment.connector_fn = None
    environment.runner = None
    environment.episode = -1
    environment.terminateds = True
    environment.ep_version = "24-2-0"

    with pytest.raises(ValueError, match="invalid occupancy forecast"):
        environment.reset()
    assert constructor.call_args.kwargs["occupancy_forecast_fn"] is custom


@pytest.mark.parametrize("environment_name", ["SingleAgentEnvironment", "MultiAgentEnvironment"])
def test_step_propagates_callback_error_after_wait(environment_name, runner_factory):
    module = importlib.import_module(f"eprllib.Environment.{environment_name}")
    environment = getattr(module, environment_name).__new__(getattr(module, environment_name))
    runner = runner_factory()
    environment.runner = runner
    environment.env_config = {"evaluation": False, "timeout": 1}
    environment.timestep = 0
    environment.cut_episode_len = 0
    environment.agents = environment.possible_agents = []
    environment.episode_fn = SimpleNamespace(get_timestep_agents=lambda agents: agents)
    environment.act_queue, environment.obs_queue, environment.infos_queue = Queue(), Queue(), Queue()

    def fail_during_wait(timeout):
        runner.occupancy_forecast_error = ValueError("invalid occupancy forecast")
        return True

    runner.obs_event.wait = fail_during_wait
    with pytest.raises(ValueError, match="invalid occupancy forecast"):
        environment.step({})
