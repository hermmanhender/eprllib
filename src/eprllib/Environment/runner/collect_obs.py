"""Collection of agents states and simulation-end detection."""
from typing import Any, Dict, List, Tuple

from . import observations, state_readers


def is_last_timestep(
    month: int, day: int, hour: int, zone_ts: int, ts_per_hour: int, end_month: int, end_day: int
    ) -> bool:
    """True when the current timestep is the last one of the last day of the RunPeriod."""
    is_last_timestep_of_day = (hour == 23) and (zone_ts == ts_per_hour)
    is_last_day = (month == end_month) and (day == end_day)
    return is_last_day and is_last_timestep_of_day


def collect_agent_states(
    exchange: Any,
    state: Any,
    agents: List[str],
    observation_config: Dict[str, Any],
    agent_variables_and_handles: Dict[str, Any],
    first_observation: bool = False,
    ) -> Tuple[Dict[str, Dict[str, Any]], float | None]:
    """
    Gather the full (unfiltered) state of every agent.

    Returns:
        Tuple[Dict[str, Dict[str, Any]], float | None]: States by agent,
        and the occupancy of the next timestep (None if no agent computed it).
    """
    agent_states: Dict[str, Dict[str, Any]] = {agent: {} for agent in agents}
    occupancy_next_timestep: float | None = None
    for agent in agents:
        def handles(kind: str, agent_name: str = agent) -> Any:
            return agent_variables_and_handles[f"{agent_name}_{kind}"][1]

        states = agent_states[agent]
        states.update(
            state_readers.get_variables_state(exchange, state, handles("variables"))
            )
        states.update(
            state_readers.get_internal_variables_state(
                exchange, state, handles("internal_variables")
                )
            )
        states.update(
            state_readers.get_meters_state(exchange, state, handles("meters"))
            )
        states.update(
            observations.get_simulation_parameters_values(
                exchange, state, agent, observation_config
                )
            )
        states.update(
            observations.get_zone_simulation_parameters_values(
                exchange, state, agent, observation_config
                )
            )
        states.update(
            observations.get_weather_prediction(
                exchange, state, agent, observation_config
                )
            )
        states.update(
            state_readers.get_actuators_state(
                exchange, state, handles("actuators")
                )
            )
        states.update(
            observations.get_other_obs(agent, observation_config))
        forecast, occupancy = observations.get_user_occupation_forecast(
            exchange, state, agent, observation_config, first_observation
            )
        states.update(forecast)
        if occupancy is not None:
            occupancy_next_timestep = occupancy

    return agent_states, occupancy_next_timestep
