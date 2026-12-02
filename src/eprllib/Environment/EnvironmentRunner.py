"""
Runner Base Class
==================

This script contain the EnergyPlus Runner that execute EnergyPlus from its
Python API in the version 24.2.0.

The EnergyPlus API is only owned here. The logic that does not need the API object itself
lives in :mod:`eprllib.Environment.runner` as functions that receive ``api.exchange`` and the
EnergyPlus state as arguments.
"""
import os
import threading
import time
import json
from datetime import date, timedelta
from importlib import import_module
from queue import Queue
from ctypes import c_void_p
from typing import Any, Dict, List, Optional, Tuple, cast
from types import FunctionType

from ..Agents.ActionMappers.BaseActionMapper import BaseActionMapper
from ..Agents.Filters.BaseFilter import BaseFilter
from ..Connectors.BaseConnector import BaseConnector
from .. import EP_VERSION
from ..Utils.logger import logger
from .runner.ep_path import configure_ep_paths
from .runner.variable_definitions import (
    build_agent_variables_and_handles,
    build_internal_actuators,
    set_internal_actuators,
)
from .runner.handles import init_handles as init_ep_handles
from .runner.collect_obs import collect_agent_states, is_last_timestep
from .runner.observations import OccupancyTimestepMismatch
from .runner.actions import apply_agent_actions, apply_internal_actuators
from ..Utils.env_utils import calculate_occupancy
from .runner.utils import make_eplus_args, flush_queues


class EnvironmentRunner:
    """
    This object have the particularity of `start` EnergyPlus, `_collect_obs` and `_send_actions` to
    send it trhougt queue to the EnergyPlus Environment thread.
    """
    observation_config: Dict[str, Any]
    generals_config: Dict[str, Any]
    actuator_config: Dict[str, Any]
    episode: int
    obs_queue: Queue[Any]
    act_queue: Queue[Any]
    infos_queue: Queue[Any]
    agents: List[str] = []
    obs_event: threading.Event= threading.Event()
    act_event: threading.Event= threading.Event()
    infos_event: threading.Event= threading.Event()
    energyplus_exec_thread: Optional[threading.Thread] = None
    energyplus_state: Optional[c_void_p] = None
    sim_results: int = 0
    initialized: bool = False
    init_handles: bool = False
    simulation_complete: bool = False
    first_observation: bool = True
    obs: Dict[str, Any] = {}
    infos: Dict[str, Dict[str, Any]]
    unique_id: float = time.time()
    is_last_timestep: bool = False
    occupancy_next_timestep: float = 0.
    action_mapper: Dict[str, BaseActionMapper]
    filter_fn: Dict[str, BaseFilter]
    connector_fn: BaseConnector
    agent_variables_and_handles: Dict[str, Any] = {}
    internal_actuators: List[Tuple[str,str,str]] = []
    internal_variables_and_handles: Dict[str, Any] = {}
    energyplus_exec_thread_timeout: int = 10
    ep_worker_path: Optional[str]
    ep_version: str = EP_VERSION
    episode_folder_path: str = ""

    def __init__(
        self,
        episode: int,
        obs_queue: Queue[Any],
        act_queue: Queue[Any],
        infos_queue: Queue[Any],
        agents: List[str],
        filter_fn: Dict[str,BaseFilter],
        action_mapper: Dict[str, BaseActionMapper],
        connector_fn: BaseConnector,
        observation_config: Dict[str, Any],
        generals_config: Dict[str, Any],
        actuator_config: Dict[str, Any],
        ep_worker_path: Optional[str],
        ep_version: str = "24-2-0"
        ) -> None:
        """
        Initializes the BaseRunner object.

        Args:
            episode (int): The current episode number.
            obs_queue (Queue): Queue for sending observations.
            act_queue (Queue): Queue for receiving actions.
            infos_queue (Queue): Queue for sending additional information.
            agents (List): List of agents in the environment.
            filter_fn (Dict[str, BaseFilter]): Dictionary of filter functions for each agent.
            action_mapper (Dict[str, BaseActionMapper]): Dictionary of action_mapper
            functions for each agent.
            connector_fn (BaseConnector): Connector function for combining agent observations.
            observation_config (Dict[str, Any]): Configuration for observations.
            generals_config (Dict[str, Any]): Configuration for general settings.
            actuator_config (Dict[str, Any]): Configuration for actuators.
        """
        self.episode = episode
        self.obs_queue = obs_queue
        self.act_queue = act_queue
        self.infos_queue = infos_queue
        self.agents = agents
        self.observation_config = observation_config
        self.generals_config = generals_config
        self.actuator_config = actuator_config
        self.ep_version = ep_version
        self.ep_worker_path = configure_ep_paths(ep_worker_path, self.ep_version)

        # EnergyPlus is an optional runtime dependency. Import it dynamically so
        # this module can be imported when EnergyPlus is not installed.
        energyplus_api = import_module("pyenergyplus.api")
        self.api = energyplus_api.EnergyPlusAPI()

        logger.debug(
            """EnvironmentRunner: The EnergyPlus application was imported successfully from %s.
            """, self.ep_worker_path)

        # The queue events are generated (To sure the coordination with EnergyPlusEnvironment).
        self.obs_event = threading.Event()
        self.act_event = threading.Event()
        self.infos_event = threading.Event()

        self.energyplus_exec_thread: Optional[threading.Thread] = None
        self.energyplus_state: Optional[c_void_p] = None
        self.sim_results: int = 0
        self.initialized = False
        self.init_handles = False
        self.simulation_complete = False
        self.first_observation = True
        self.obs = {}
        self.infos = {agent: {} for agent in self.agents}
        self.unique_id = time.time()
        self.is_last_timestep: bool = False
        self.occupancy_next_timestep: float = 0.
        self.occupancy_next_holiday: Optional[bool] = None
        self.callback_error: Optional[Exception] = None
        self.num_time_steps_in_hour: int = 0
        self.energyplus_exec_thread_timeout: int = 10
        self.episode_folder_path: str = ""

        self.action_mapper = action_mapper
        self.filter_fn = filter_fn
        self.connector_fn = connector_fn

        # Declaration of variables, meters and actuators to use in the simulation. Handles
        # are filled in `_init_callback`.
        self.agent_variables_and_handles = build_agent_variables_and_handles(
            self.agents, self.observation_config, self.actuator_config
        )

        # Internal actuators for functions and not agents.
        int_actuators, int_actuators_handles = set_internal_actuators(
            build_internal_actuators(self.agents, self.observation_config)
        )
        self.internal_variables_and_handles = {
            "internal_actuators": [int_actuators, int_actuators_handles]
        }

        # Read the RunPeriod from the epJSON file.
        with open(self.generals_config['epjson_path'], encoding="utf-8") as file:
            epjson_object: Dict[str,Any] = json.load(file)
        self.end_month: int = epjson_object['RunPeriod']['Run Period 1']['end_month']
        self.end_day: int = epjson_object['RunPeriod']['Run Period 1']['end_day_of_month']

    def progress_handler(self, progress: int) -> None:
        """Handle simulation progress updates.

        Args:
            progress (int): The current simulation progress as a percentage.
        """
        if self.generals_config['ep_terminal_output']:
            print(f"Simulation progress: {progress}%")

    def start(self) -> None:
        """
        Starts the EnergyPlus simulation.
        """
        # Start a new EnergyPlus state (condition for execute EnergyPlus Python API).
        try:
            self.energyplus_state = self.api.state_manager.new_state()
            assert self.energyplus_state is not None, """
            EnvironmentRunner: Failed to create EnergyPlus state
            """

        except Exception as e:
            msg = f"EnvironmentRunner: Error creating EnergyPlus state: {e}"
            logger.error(msg)
            raise RuntimeError(msg) from e

        # Request variables.
        for agent in self.agents:
            if self.observation_config[agent]["variables"] is not None:
                for variable in self.observation_config[agent]["variables"]:
                    self.api.exchange.request_variable(
                        self.energyplus_state,
                        variable_name = variable[0],
                        variable_key = variable[1]
                    )
        self.api.runtime.callback_begin_zone_timestep_after_init_heat_balance(
            self.energyplus_state, cast(FunctionType, self._send_actions)
            )
        self.api.runtime.callback_end_zone_timestep_after_zone_reporting(
            self.energyplus_state, cast(FunctionType, self._collect_obs)
            )
        self.api.runtime.callback_progress(
            self.energyplus_state, cast(FunctionType, self.progress_handler)
            )
        self.api.runtime.set_console_output_status(                                  # type: ignore
            self.energyplus_state, self.generals_config['ep_terminal_output']
            )

        # Pre-generate the arguments to ensure the episode path is defined.
        cmd_args = self.make_eplus_args()
        os.makedirs(self.episode_folder_path, exist_ok=True)

        def _run_energyplus():
            """
            Run EnergyPlus in a non-blocking way with Threads.
            """
            try:
                logger.info("EnvironmentRunner: running EnergyPlus with args: %s", cmd_args)
                assert self.energyplus_state is not None, """
                EnvironmentRunner: EnergyPlus state is None."""
                self.sim_results = self.api.runtime.run_energyplus(self.energyplus_state, cmd_args)

            except RuntimeError as e:
                logger.error("EnvironmentRunner: Error running EnergyPlus: %s", e)
                self.sim_results = -1

            finally:
                self.simulation_complete = True

        self.energyplus_exec_thread = threading.Thread(
            target=_run_energyplus,
            args=()
        )
        self.energyplus_exec_thread.start()

    def _update_last_timestep(self, state_argument: c_void_p) -> None:
        """Set `is_last_timestep` if the last timestep of the RunPeriod was reached."""
        exchange = self.api.exchange
        if is_last_timestep(
            exchange.month(state_argument),
            exchange.day_of_month(state_argument),
            exchange.hour(state_argument),
            exchange.zone_time_step_number(state_argument),
            exchange.num_time_steps_in_hour(state_argument),
            self.end_month,
            self.end_day,
        ):
            self.is_last_timestep = True

    def _collect_obs(
        self,
        state_argument: c_void_p
        ) -> None:
        """
        EnergyPlus callback that collects output variables, meters and actuator actions
        values and enqueue them to the EnergyPlus Environment thread.
        """
        # To not perform observations when the callbacks and the
        # warming period are not complete.
        if not self._init_callback(state_argument) or self.simulation_complete:
            return

        self.infos = {agent: {} for agent in self.agents}

        # Agents observe: site state, thermal zone state (only the one that it belong),
        # specific object variables and meters, and others parameters assigned as True
        # in the env_config.observation object.
        try:
            agent_states, occupancy = collect_agent_states(
                self.api.exchange,
                state_argument,
                self.agents,
                self.observation_config,
                self.agent_variables_and_handles,
                self.first_observation,
            )
        except OccupancyTimestepMismatch as error:
            self.callback_error = error
            self.simulation_complete = True
            self.api.runtime.stop_simulation(state_argument)
            self.obs_queue.put(None)
            self.obs_event.set()
            return
        if occupancy is not None:
            self.occupancy_next_timestep = occupancy
            exchange = self.api.exchange
            self.occupancy_next_holiday = exchange.holiday_index(state_argument) > 0
            if (not self.first_observation and exchange.hour(state_argument) == 23
                    and exchange.zone_time_step_number(state_argument) == exchange.num_time_steps_in_hour(state_argument)):
                next_date = date(exchange.year(state_argument), exchange.month(state_argument),
                                 exchange.day_of_month(state_argument)) + timedelta(days=1)
                for agent in self.agents:
                    cfg = self.observation_config[agent]
                    if cfg['user_occupation_function']:
                        self.occupancy_next_holiday = next_date.isoformat() in (cfg.get('occupation_holidays') or ())

        dict_agents_obs: Dict[str, Any] = {
            agent: self.filter_fn[agent].get_filtered_obs(agent_states[agent])
            for agent in self.agents
        }

        # First is send the observation of the top-level agents. If there is only one
        # shape of agents, the _collect_obs method is ended here. If there are more than
        # one shape of agents, the action (goal) will be requested and the observations
        # of the next shape will be request. This is implemented until reach the lowest
        # level of the hierarchy if any.
        (top_level_agents_obs,
         top_level_agents_infos,
         is_lowest_level) = self.connector_fn.set_top_level_obs(
            agent_states,
            dict_agents_obs,
            self.infos,
            self.is_last_timestep
        )

        self._update_last_timestep(state_argument)

        # Add flag for las_timestep into infos dict
        for agent in self.agents:
            if agent not in top_level_agents_infos:
                top_level_agents_infos[agent] = {}
            top_level_agents_infos[agent].update({
                "is_final_timestep": self.is_last_timestep
                })

        # Set the agents observation and infos to communicate with the EPEnv.
        self.obs_queue.put(top_level_agents_obs)
        self.obs_event.set()
        self.infos_queue.put(top_level_agents_infos)
        self.infos_event.set()

        # Implementation for hierarchical agents.
        while not is_lowest_level:
            # Wait for a goal selection
            event_flag = self.act_event.wait(self.generals_config["timeout"])
            if not event_flag:
                return
            # Get the action from the EnergyPlusEnvironment `step` method.
            actions: Dict[str, int | float] = self.act_queue.get()
            goals: Dict[str, Optional[int|float]] = {
                agent: self.action_mapper[agent].action_to_goal(action)
                for agent, action in actions.items()
            }

            (low_level_agents_obs,
             low_level_agents_infos,
             is_lowest_level) = self.connector_fn.set_low_level_obs(
                agent_states,
                dict_agents_obs,
                self.infos,
                goals
            )

            self._update_last_timestep(state_argument)

            for agent in actions.keys():
                top_level_agents_infos[agent].update({"is_final_timestep": self.is_last_timestep})

            self.obs_queue.put(low_level_agents_obs)
            self.obs_event.set()
            self.infos_queue.put(low_level_agents_infos)
            self.infos_event.set()

    def _collect_first_obs(self, state_argument: c_void_p):
        """
        This method is used to collect only the first observation of the environment
        when the episode beggins.

        Args:
            state_argument (): EnergyPlus state pointer. This is created with
            `self.api.state_manager.new_state()`.
        """
        if self.first_observation:
            self._collect_obs(state_argument)
            self.first_observation = False

    def _send_actions(self, state_argument: c_void_p) -> None:
        """EnergyPlus callback that sets actuator value from last decided action
        """
        # To not perform actions if the callbacks and the warming period are not complete.
        if not self._init_callback(state_argument) or self.simulation_complete:
            return

        # If is the first timestep, obtain the first observation before to consult for an action
        if self.first_observation:
            self.num_time_steps_in_hour = self.api.exchange.num_time_steps_in_hour(state_argument)
            self._collect_first_obs(state_argument)
            if self.simulation_complete:
                return

        # Wait for an action.
        event_flag = self.act_event.wait(self.generals_config["timeout"])
        if not event_flag:
            return
        # Get the action from the EnergyPlusEnvironment `step` method.
        dict_action: Dict[str, Any] = self.act_queue.get()

        apply_agent_actions(
            self.api.exchange,
            state_argument,
            dict_action,
            self.action_mapper,
            self.agent_variables_and_handles,
        )
        exchange = self.api.exchange
        if self.occupancy_next_holiday is not None and self.occupancy_next_holiday != (exchange.holiday_index(state_argument) > 0):
            for agent in self.agents:
                cfg = self.observation_config[agent]
                if cfg['user_occupation_function']:
                    self.occupancy_next_timestep = calculate_occupancy(
                        exchange.zone_time_step_number(state_argument), exchange.hour(state_argument),
                        exchange.day_of_month(state_argument), exchange.month(state_argument),
                        exchange.year(state_argument), exchange.holiday_index(state_argument) > 0,
                        cfg['user_type'], cfg['zone_type'], cfg['confidence_level'],
                    )
        apply_internal_actuators(
            self.api.exchange,
            state_argument,
            self.internal_variables_and_handles,
            self.occupancy_next_timestep,
        )

    def _init_callback(self, state_argument: c_void_p) -> bool:
        """
        Initialize EnergyPlus handles and checks if simulation runtime is ready.

        Args:
            state_argument (): EnergyPlus state pointer. This is created with
            `api.state_manager.new_state()`.

        Returns:
            bool: True if the simulation is ready to perform actions.
        """
        if not self.init_handles:
            self.init_handles = init_ep_handles(
                self.api.exchange,
                state_argument,
                self.agents,
                self.agent_variables_and_handles,
                self.internal_variables_and_handles,
            )

        if self.api.exchange.warmup_flag(state_argument):
            self.initialized = False
        else:
            self.initialized = self.init_handles
        return self.initialized

    def stop(self) -> None:
        """
        Method to stop EnergyPlus simulation and joint the threads.
        """
        if not self.simulation_complete:
            self.simulation_complete = True

        try:
            if self.energyplus_state is not None:
                self.api.runtime.stop_simulation(self.energyplus_state)

        except RuntimeError as e:
            logger.warning("EnvironmentRunner: Error stopping EnergyPlus simulation: %s", e)

        self._flush_queues()

        if self.energyplus_exec_thread is not None:
            try:
                self.energyplus_exec_thread.join(timeout=self.energyplus_exec_thread_timeout)
            except RuntimeError as e:
                logger.warning("EnvironmentRunner: Error joining EnergyPlus thread: %s", e)

        self.energyplus_exec_thread = None
        self.first_observation = True

        try:
            self.api.runtime.clear_callbacks()
        except RuntimeError as e:
            logger.warning("EnvironmentRunner: Error clearing callbacks: %s", e)

        if self.energyplus_state is not None:
            try:
                self.api.state_manager.delete_state(self.energyplus_state)
            except RuntimeError as e:
                logger.warning("EnvironmentRunner: Error deleting EnergyPlus state: %s", e)
            finally:
                self.energyplus_state = None

    def failed(self) -> bool:
        """
        This method tells if a EnergyPlus simulations was finished successfully or not.

        Returns:
            bool: Boolean value of the success of the simulation.
        """
        return self.sim_results != 0

    def make_eplus_args(self) -> List[str|bytes]:
        """
        Make command line arguments to pass to EnergyPlus and set `episode_folder_path`.

        Return:
            List[str]: List of arguments to pass to EnergyPlusEnv.
        """
        eplus_args, self.episode_folder_path = make_eplus_args(
            self.generals_config, self.episode, self.unique_id
        )
        return eplus_args

    def _flush_queues(self):
        """
        Method to liberate the space in the different queue objects.
        """
        flush_queues(self.obs_queue, self.act_queue, self.infos_queue)
