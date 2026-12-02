"""Observation builders that read the EnergyPlus API exchange."""
from typing import Any, Callable, Dict, List, Tuple
from datetime import datetime, timedelta

from ...Utils.observation_utils import (
    get_other_obs_name,
    get_parameter_name,
    get_parameter_prediction_name,
    get_user_occupation_forecast_name,
)
from ...Utils.env_utils import calculate_occupancy, calculate_occupancy_forecast

WEATHER_VARIABLES: List[str] = [
    'albedo', 'beam_solar', 'diffuse_solar', 'horizontal_ir', 'is_raining', 'is_snowing',
    'liquid_precipitation', 'outdoor_barometric_pressure', 'outdoor_dew_point',
    'outdoor_dry_bulb', 'outdoor_relative_humidity', 'sky_temperature',
    'wind_direction', 'wind_speed',
]

_SIMPLE_PARAMETERS: List[str] = [
    'actual_date_time', 'actual_time', 'current_time', 'day_of_month', 'day_of_week',
    'day_of_year', 'holiday_index', 'hour', 'month', 'num_time_steps_in_hour', 'year',
    'is_raining', 'sun_is_up',
]


class OccupancyTimestepMismatch(ValueError):
    """The configured occupancy forecast shape disagrees with EnergyPlus."""


def get_simulation_parameters_values(
    exchange: Any, state: Any, agent: str, observation_config: Dict[str, Any]
    ) -> Dict[str, Any]:
    """Simulation parameters enabled in `observation_config[agent]['simulation_parameters']`."""
    hour = exchange.hour(state)
    zone_time_step_number = exchange.zone_time_step_number(state)

    parameter_methods: Dict[str, Callable[[], Any]] = {
        name: (lambda n=name: getattr(exchange, n)(state)) for name in _SIMPLE_PARAMETERS
    }
    # Kept as in the original implementation: 'minutes' returns the current hour.
    parameter_methods['minutes'] = lambda: exchange.hour(state)
    for day in ('today', 'tomorrow'):
        for var in WEATHER_VARIABLES:
            name = f'{day}_weather_{var}_at_time'
            parameter_methods[name] = (
                lambda n=name: getattr(exchange, n)(state, hour, zone_time_step_number)
            )

    enabled = observation_config[agent]["simulation_parameters"]
    return {
        get_parameter_name(agent, p): method()
        for p, method in parameter_methods.items()
        if enabled[p]
    }


def get_zone_simulation_parameters_values(
    exchange: Any, state: Any, agent: str, observation_config: Dict[str, Any]
    ) -> Dict[str, Any]:
    """Zone simulation parameters enabled in
    `observation_config[agent]['zone_simulation_parameters']`.
    """
    parameter_methods: Dict[str, Callable[[], Any]] = {
        'system_time_step': lambda: exchange.system_time_step(state),
        'zone_time_step': lambda: exchange.zone_time_step(state),
        'zone_time_step_number': lambda: exchange.zone_time_step_number(state),
    }
    enabled = observation_config[agent]['zone_simulation_parameters']
    return {
        get_parameter_name(agent, p): method()
        for p, method in parameter_methods.items()
        if enabled[p]
    }


def get_weather_prediction(
    exchange: Any, state: Any, agent: str, observation_config: Dict[str, Any]
    ) -> Dict[str, Any]:
    """Weather prediction for the present and next day, for each hour and timestep."""
    if not observation_config[agent]['use_one_day_weather_prediction']:
        return {}
    num_time_steps_in_hour: int = exchange.num_time_steps_in_hour(state)

    variables: Dict[str, Any] = {}
    prediction_variables: Dict[str, bool] = observation_config[agent]['prediction_variables']
    for key, enabled in prediction_variables.items():
        if not enabled:
            continue
        for h in range(48):
            day, hour = ('today', h) if h < 24 else ('tomorrow', h - 24)
            method = getattr(exchange, f'{day}_weather_{key}_at_time')
            for timestep in range(1, num_time_steps_in_hour + 1):
                variables[
                    get_parameter_prediction_name(agent, key, h, timestep)
                    ] = method(state, hour, timestep)
    return variables


def get_other_obs(agent: str, observation_config: Dict[str, Any]) -> Dict[str, Any]:
    """Static observations defined in `observation_config[agent]['other_obs']`."""
    return {
        get_other_obs_name(agent, key): value
        for key, value in observation_config[agent]["other_obs"].items()
    }


def get_user_occupation_forecast(
    exchange: Any, state: Any, agent: str, observation_config: Dict[str, Any],
    first_observation: bool = False,
    ) -> Tuple[Dict[str, Any], float | None]:
    """
    User occupation forecast for the current timestep.

    Returns:
        Tuple[Dict[str, Any], float | None]: The forecast variables, and the occupancy of the
        next timestep (None if `user_occupation_function` is disabled).
    """
    cfg = observation_config[agent]
    occupancy_next_timestep: float | None = None
    if not cfg['user_occupation_function'] and not cfg['user_occupation_forecast']:
        return {}, None

    num_ts = exchange.num_time_steps_in_hour(state)
    if num_ts != cfg.get('occupation_time_steps_in_hour', 6):
        raise OccupancyTimestepMismatch("occupation_time_steps_in_hour must match the EnergyPlus zone timestep count")
    current_time = datetime(
        exchange.year(state), exchange.month(state), exchange.day_of_month(state),
        exchange.hour(state),
    )
    current_step = exchange.zone_time_step_number(state)
    current_holiday = exchange.holiday_index(state) > 0
    holidays = set(cfg.get('occupation_holidays') or ())
    holiday_calendar = lambda day: day.isoformat() in holidays

    if cfg['user_occupation_function']:
        next_step = current_step if first_observation else current_step + 1
        next_time = current_time
        if next_step > num_ts:
            next_step = 1
            next_time += timedelta(hours=1)
        next_holiday = (current_holiday if next_time.date() == current_time.date()
                        else holiday_calendar(next_time.date()))
        occupancy_next_timestep = calculate_occupancy(
            next_step,
            next_time.hour,
            next_time.day,
            next_time.month,
            next_time.year,
            next_holiday,
            cfg['user_type'],
            cfg['zone_type'],
            cfg['confidence_level'],
        )

    variables: Dict[str, Any] = {}
    if cfg['user_occupation_forecast']:
        forecast_vector = calculate_occupancy_forecast(
            current_time.hour,
            current_time.day,
            current_time.month,
            current_time.year,
            cfg['user_type'],
            cfg['zone_type'],
            cfg['occupation_prediction_hours'],
            cfg['confidence_level'],
            cfg['lambdaa'],
            num_ts,
            current_holiday,
            holiday_calendar,
        )
        for h in forecast_vector:
            for timestep in range(1, num_ts + 1):
                variables[
                    get_user_occupation_forecast_name(agent, h, timestep)
                    ] = forecast_vector[h][timestep]

    return variables, occupancy_next_timestep
