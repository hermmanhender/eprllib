"""
Definition of the variables, meters and actuators (names only, no handles)
from the configuration.
"""
from typing import Any, Dict, List, Tuple

from ...Utils.observation_utils import (
    get_actuator_name,
    get_internal_variable_name,
    get_meter_name,
    get_variable_name,
)
from ...Utils.logger import logger


def set_variables(
    observation_config: Dict[str, Any], agent: str
    ) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, int]]:
    """Return the agent output variables and an empty handles dict."""
    variables: Dict[str, Tuple[str, str]] = {}
    if observation_config[agent]["variables"] is not None:
        variables.update({
            get_variable_name(agent, v[0], v[1]): v
            for v in observation_config[agent]["variables"]
        })
    return variables, {}


def set_internal_variables(
    observation_config: Dict[str, Any], agent: str
    ) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, int]]:
    """Return the agent internal variables and an empty handles dict."""
    variables: Dict[str, Tuple[str, str]] = {}
    if observation_config[agent]["internal_variables"] is not None:
        variables.update({
            get_internal_variable_name(agent, v[0], v[1]): v
            for v in observation_config[agent]["internal_variables"]
        })
    return variables, {}


def set_meters(
    observation_config: Dict[str, Any], agent: str
    ) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Return the agent meters and an empty handles dict."""
    meters: Dict[str, Any] = {}
    if observation_config[agent]["meters"] is not None:
        meters.update({
            get_meter_name(agent, m): m
            for m in observation_config[agent]["meters"]
        })
    return meters, {}


def set_actuators(
    actuator_config: Dict[str, Any], agent: str
    ) -> Tuple[Dict[str, Tuple[str, str, str]], Dict[str, int]]:
    """Return the agent actuators and an empty handles dict."""
    actuators: Dict[str, Tuple[str, str, str]] = {}
    for cfg in actuator_config[agent]["actuators"].values():
        actuators.update({get_actuator_name(agent, cfg[0], cfg[1], cfg[2]): cfg})
    return actuators, {}


def set_internal_actuators(
    internal_actuators: List[Tuple[str, str, str]]
    ) -> Tuple[Dict[str, Tuple[str, str, str]], Dict[str, int]]:
    """Return the internal (non-agent) actuators and an empty handles dict."""
    actuators: Dict[str, Tuple[str, str, str]] = {}
    for cfg in internal_actuators:
        actuators.update({get_actuator_name("internal", cfg[0], cfg[1], cfg[2]): cfg})
    return actuators, {}


def build_agent_variables_and_handles(
    agents: List[str],
    observation_config: Dict[str, Any],
    actuator_config: Dict[str, Any],
    ) -> Dict[str, Any]:
    """Build the `{agent}_{kind}: [definitions, handles]` dict for all agents."""
    result: Dict[str, Any] = {}
    for agent in agents:
        result.update({
            f"{agent}_variables": list(set_variables(observation_config, agent)),
            f"{agent}_internal_variables": list(set_internal_variables(observation_config, agent)),
            f"{agent}_meters": list(set_meters(observation_config, agent)),
            f"{agent}_actuators": list(set_actuators(actuator_config, agent)),
        })
    return result


def build_internal_actuators(
    agents: List[str], observation_config: Dict[str, Any]
    ) -> List[Tuple[str, str, str]]:
    """Collect the (deduplicated) internal actuators required by the agents' functions."""
    internal_actuators: List[Tuple[str, str, str]] = []
    for agent in agents:
        if observation_config[agent]["user_occupation_function"]:
            occupation_schedule = observation_config[agent].get("occupation_schedule", None)
            if occupation_schedule is None:
                msg = f"""
                EnvironmentRunner: The schedule must be defined in the observation
                config for agent {agent}.
                """
                logger.error(msg)
                raise ValueError(msg)
            internal_actuators.append(tuple(occupation_schedule))  # type: ignore
    return list(set(internal_actuators))
