from datetime import date, datetime, timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from eprllib.Agents.ObservationSpec import ObservationSpec
from eprllib.Environment.EnvironmentRunner import EnvironmentRunner
from eprllib.Environment.runner.observations import (
    WEATHER_VARIABLES, _SIMPLE_PARAMETERS, get_user_occupation_forecast,
)
from eprllib.Utils.connector_utils import set_user_occupation_forecast_in_obs
from eprllib.Utils.constants import OCCUPATION_PROFILES
from eprllib.Utils.env_utils import calculate_occupancy, calculate_occupancy_forecast
from eprllib.Utils.observation_utils import get_user_occupation_forecast_name


def config(**overrides):
    cfg = {
        "user_occupation_function": True, "user_occupation_forecast": True,
        "user_type": "Office schedule 1", "zone_type": "daytime",
        "confidence_level": 1.0, "occupation_prediction_hours": 24, "lambdaa": 0.0,
    }
    cfg.update(overrides)
    return {"HVAC": cfg}


def test_forecast_only_observation_spec():
    spec = ObservationSpec(user_occupation_forecast=True, occupation_schedule=("a", "b", "c"))
    assert spec.build()["user_occupation_forecast"]


def clock(when, step, holiday=False):
    values = {
        "year": when.year, "month": when.month, "day_of_month": when.day,
        "hour": when.hour, "zone_time_step_number": step,
        "holiday_index": int(holiday), "num_time_steps_in_hour": 6,
    }
    return SimpleNamespace(**{
        key: (lambda state, key=key: values[key]) for key in values
    }), values


@pytest.mark.parametrize("when", [
    datetime(2026, 12, 4, 7), datetime(2026, 12, 4, 23),
    datetime(2026, 12, 31, 23),
])
@pytest.mark.parametrize("step", [1, 3, 6])
def test_every_future_slot_and_connector_names(when, step):
    ex, _ = clock(when, step)
    cfg = config()
    forecast, occupancy = get_user_occupation_forecast(ex, None, "HVAC", cfg)
    indexed, size = set_user_occupation_forecast_in_obs(
        {"agents_config": {"HVAC": {"observation": cfg["HVAC"]}}}, "HVAC", {}
    )
    assert size == 25 * 6
    assert set(indexed) == set(forecast)
    assert get_user_occupation_forecast_name("HVAC", 0, 1) != get_user_occupation_forecast_name("HVAC", 24, 1)

    for offset in range(1, 24 * 6 + 1):
        relative_hour, slot = divmod(step - 1 + offset, 6)
        future = when + timedelta(hours=relative_hour)
        expected = calculate_occupancy(slot + 1, future.hour, future.day, future.month,
                                       future.year, False, "Office schedule 1", "daytime", 1.0)
        assert forecast[get_user_occupation_forecast_name("HVAC", relative_hour, slot + 1)] == expected
        if offset == 1:
            assert occupancy == expected


def test_holidays_and_decay():
    holidays = {date(2026, 12, 7)}
    forecast = calculate_occupancy_forecast(
        13, 4, 12, 2026, "Office schedule 1", "daytime", 72, 1.0, 0.0, 6,
        True, holidays.__contains__,
    )
    for relative_hour, holiday in [(0, True), (24, False), (72, True)]:
        future = datetime(2026, 12, 4, 13) + timedelta(hours=relative_hour)
        assert forecast[relative_hour][1] == calculate_occupancy(
            1, future.hour, future.day, future.month, future.year, holiday,
            "Office schedule 1", "daytime", 1.0,
        )
    decayed = calculate_occupancy_forecast(
        13, 4, 12, 2026, "Office schedule 1", "daytime", 1, 1.0, 0.1, 6,
    )
    assert 0 < decayed[1][1] < 1


def test_midnight_holiday_and_timestep_mismatch():
    ex, _ = clock(datetime(2026, 12, 6, 23), 6)
    cfg = config(occupation_holidays=["2026-12-07"])
    forecast, occupancy = get_user_occupation_forecast(ex, None, "HVAC", cfg)
    assert occupancy == forecast[get_user_occupation_forecast_name("HVAC", 1, 1)]
    assert forecast[get_user_occupation_forecast_name("HVAC", 14, 1)] == 0
    with pytest.raises(ValueError, match="must match"):
        get_user_occupation_forecast(ex, None, "HVAC", config(occupation_time_steps_in_hour=4))


def test_within_hour_and_midnight_holiday_change(monkeypatch):
    profile = OCCUPATION_PROFILES["Office schedule 1"]["zone_daytime"]
    monkeypatch.setitem(profile["weekdays"], 13, [0, 1, 0, 1, 0, 1])
    monkeypatch.setitem(profile["weekends"], 0, [0] * 6)
    monkeypatch.setitem(profile["weekdays"], 0, [1] * 6)
    ex, values = clock(datetime(2026, 12, 4, 13), 1)
    forecast, occupancy = get_user_occupation_forecast(ex, None, "HVAC", config())
    assert occupancy == forecast[get_user_occupation_forecast_name("HVAC", 0, 2)] == 1
    values.update(year=2026, month=12, day_of_month=6, hour=23, zone_time_step_number=6)
    forecast, occupancy = get_user_occupation_forecast(
        ex, None, "HVAC", config(occupation_holidays=["2026-12-07"])
    )
    assert occupancy == forecast[get_user_occupation_forecast_name("HVAC", 1, 1)] == 0
    _, without_calendar = get_user_occupation_forecast(ex, None, "HVAC", config())
    assert without_calendar == 1


def test_first_and_subsequent_callbacks_apply_observed_slot():
    ex, values = clock(datetime(2026, 12, 4, 7), 6)
    ex.set_actuator_value = MagicMock()
    runner = EnvironmentRunner.__new__(EnvironmentRunner)
    runner.api = SimpleNamespace(exchange=ex)
    runner._init_callback = lambda state: True
    runner.simulation_complete = False
    runner.first_observation = True
    runner.agents = ["HVAC"]
    runner.observation_config = config()
    runner.agent_variables_and_handles = {
        f"HVAC_{kind}": [{}, {}] for kind in ("variables", "internal_variables", "meters", "actuators")
    }
    runner.observation_config["HVAC"].update({
        "simulation_parameters": {name: False for name in _SIMPLE_PARAMETERS + ["minutes"] + [
            f"{day}_weather_{var}_at_time" for day in ("today", "tomorrow")
            for var in WEATHER_VARIABLES
        ]},
        "zone_simulation_parameters": {"system_time_step": False, "zone_time_step": False, "zone_time_step_number": False},
        "use_one_day_weather_prediction": False, "other_obs": {},
    })
    runner.filter_fn = {"HVAC": SimpleNamespace(get_filtered_obs=lambda obs: obs)}
    runner.connector_fn = SimpleNamespace(set_top_level_obs=lambda states, obs, infos, last: (obs, infos, True))
    runner._update_last_timestep = lambda state: None
    runner.is_last_timestep = False
    runner.obs_queue, runner.infos_queue, runner.act_queue = Queue(), Queue(), Queue()
    runner.obs_event, runner.infos_event = MagicMock(), MagicMock()
    runner.act_event = MagicMock()
    runner.act_event.wait.return_value = True
    runner.generals_config = {"timeout": 1}
    runner.action_mapper = {}
    runner.internal_variables_and_handles = {"internal_actuators": [{"occ": 1}, {"occ": 9}]}
    runner.act_queue.put({})
    runner._send_actions(None)
    first = runner.obs_queue.get()["HVAC"]
    assert ex.set_actuator_value.call_args.kwargs["actuator_value"] == first[get_user_occupation_forecast_name("HVAC", 0, 6)] == 0

    runner._collect_obs(None)
    observed = runner.obs_queue.get()["HVAC"]
    values.update(hour=8, zone_time_step_number=1)
    runner.act_queue.put({})
    runner._send_actions(None)
    assert ex.set_actuator_value.call_args.kwargs["actuator_value"] == observed[get_user_occupation_forecast_name("HVAC", 1, 1)] == 1
