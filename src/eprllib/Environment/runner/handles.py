"""Initialization of EnergyPlus handles."""
from typing import Any, Callable, Dict, List

from ...Utils.logger import logger


def init_handles(
    exchange: Any,
    state: Any,
    agents: List[str],
    agent_variables_and_handles: Dict[str, Any],
    internal_variables_and_handles: Dict[str, Any],
    already_initialized: bool = False,
    ) -> bool:
    """
    Fill the handles of variables, meters and actuators.

    Args:
        exchange: EnergyPlus `api.exchange`.
        state: EnergyPlus state pointer.
        already_initialized (bool): Skip the `api_data_fully_ready` check if True.

    Returns:
        bool: True if the handles were initialized, False if the API data is not ready yet.

    Raises:
        ValueError: If any handle is -1.
    """
    if not already_initialized and not exchange.api_data_fully_ready(state):
        return False

    internal_actuators = internal_variables_and_handles["internal_actuators"]
    internal_actuators[1].update({
        key: exchange.get_actuator_handle(state, *actuator)
        for key, actuator in internal_actuators[0].items()
    })

    getters: Dict[str, Callable[[Any, Any], Any]] = {
        "variables": lambda s, d: exchange.get_variable_handle(s, *d),
        "internal_variables": lambda s, d: exchange.get_internal_variable_handle(s, *d),
        "meters": exchange.get_meter_handle,
        "actuators": lambda s, d: exchange.get_actuator_handle(s, *d),
    }
    for agent in agents:
        for kind, getter in getters.items():
            definitions, handles = agent_variables_and_handles[f"{agent}_{kind}"]
            handles.update({key: getter(state, d) for key, d in definitions.items()})

        for kind in getters:
            handles = agent_variables_and_handles[f"{agent}_{kind}"][1]
            if any(v == -1 for v in handles.values()):
                available_data = exchange.list_available_api_data_csv(state).decode('utf-8')
                msg = (
                    f"EnvironmentRunner: \n"
                    f"Some handles were not initialized correctly for agent {agent}.\n"
                    f"> handles with error: {handles}\n"
                    f"> available EnergyPlus API data: {available_data}"
                )
                logger.error(msg)
                raise ValueError(msg)

    return True
