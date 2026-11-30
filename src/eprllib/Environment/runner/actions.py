"""Application of agents actions to EnergyPlus actuators."""
from typing import Any, Dict

from ...Utils.logger import logger


def apply_agent_actions(
    exchange: Any,
    state: Any,
    dict_action: Dict[str, Any],
    action_mapper: Dict[str, Any],
    agent_variables_and_handles: Dict[str, Any],
    ) -> None:
    """Map each agent action to its actuators and set the values in EnergyPlus."""
    for agent, agent_action in dict_action.items():
        actuators_and_handles = agent_variables_and_handles[f"{agent}_actuators"]
        actuator_list = list(actuators_and_handles[0].keys())
        actuator_actions = action_mapper[agent].agent_to_actuator_action(
            agent_action, actuator_list
            )

        for actuator in actuator_list:
            if actuator_actions[actuator] is None:
                msg = f"""
                EnvironmentRunner: The actuator {actuator} has no action
                defined in the action dict for agent {agent}."""
                logger.error(msg)
                raise ValueError(msg)

        for actuator in actuator_list:
            exchange.set_actuator_value(
                state=state,
                actuator_handle=actuators_and_handles[1][actuator],
                actuator_value=action_mapper[agent].get_actuator_action(
                    actuator_actions[actuator], actuator
                    ),
            )


def apply_internal_actuators(
    exchange: Any,
    state: Any,
    internal_variables_and_handles: Dict[str, Any],
    value: float,
    ) -> None:
    """Set `value` in every internal actuator."""
    actuators, handles = internal_variables_and_handles["internal_actuators"]
    for actuator in actuators.keys():
        exchange.set_actuator_value(
            state=state, actuator_handle=handles[actuator], actuator_value=value
            )
