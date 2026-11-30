"""Readers of variables, meters and actuators values using their handles."""
from typing import Any, Dict


def get_variables_state(exchange: Any, state: Any, handles: Dict[str, int]) -> Dict[str, Any]:
    """Output variables values for the current timestep."""
    return {k: exchange.get_variable_value(state, h) for k, h in handles.items()}


def get_internal_variables_state(
    exchange: Any, state: Any, handles: Dict[str, int]
    ) -> Dict[str, Any]:
    """Internal variables values for the current timestep."""
    return {k: exchange.get_internal_variable_value(state, h) for k, h in handles.items()}


def get_meters_state(exchange: Any, state: Any, handles: Dict[str, int]) -> Dict[str, Any]:
    """Meters values for the current timestep."""
    return {k: exchange.get_meter_value(state, h) for k, h in handles.items()}


def get_actuators_state(exchange: Any, state: Any, handles: Dict[str, int]) -> Dict[str, Any]:
    """Actuators values for the current timestep."""
    return {k: exchange.get_actuator_value(state, h) for k, h in handles.items()}
