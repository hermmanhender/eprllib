"""
Base Environment
=================

This script define the environment of EnergyPlus implemented in RLlib. To works
need to define the EnergyPlus Runner.
"""
import tempfile
from queue import Empty, Full, Queue
from typing import Any, Dict, Optional, Tuple, List
from gymnasium import spaces
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from .EnvironmentRunner import EnvironmentRunner
from ..Agents.Rewards.BaseReward import BaseReward
from ..Agents.Filters.BaseFilter import BaseFilter
from ..Agents.ActionMappers.BaseActionMapper import BaseActionMapper
from ..Connectors.BaseConnector import BaseConnector
from ..Connectors.DefaultConnector import DefaultConnector
from ..Episodes.BaseEpisode import BaseEpisode
from ..Utils.annotations import override
from .. import EP_VERSION
from ..Utils.logger import logger


class MultiAgentEnvironment(MultiAgentEnv):
    """
    The BaseEnvironment class represents a multi-agent environment for
    reinforcement learning tasks related to building energy simulation using
    EnergyPlus software. It inherits from the MultiAgentEnv class, which
    suggests that it supports multiple agents interacting with the environment.

    Attributes:

        env_config (Dict[str, Any]): Configuration settings for the environment,
            such as the list of agent IDs, action spaces, observable variables,
            actuators, meters, and other EnergyPlus-related settings.
        episode_counter (int): Counter for the number of episodes.
        queues (Dict[str, Queue]): Queues for communication between the environment
            and EnergyPlus.
        runner (BaseRunner): Instance of the EnergyPlusRunner class that handles
            the EnergyPlus simulation.

    Methods:

        reset() -> Dict[str, Any]:
            Sets up a new episode of the environment. Increments the episode counter,
            initializes queues for communication, and starts an instance of the
            EnergyPlusRunner class.
        step(actions: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, float],
        Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
            The core method where agents take actions, and the environment updates
            its state accordingly. Processes the provided actions, communicates with
            the EnergyPlus simulation, retrieves observations and information,
            calculates rewards, and determines if the episode should terminate or truncate.
        close() -> None:
            Stops the EnergyPlus simulation when the environment is no longer needed.
        render() -> None:
            Placeholder method for rendering functionality.

    """
    env_config: Dict[str, Any]
    episode_fn: BaseEpisode
    connector_fn: BaseConnector
    possible_agents: List[str]  # type: ignore[assignment]
    agents: List[str]  # type: ignore[assignment]
    reward_fn: Dict[str, BaseReward]
    action_mapper_fn: Dict[str, BaseActionMapper]
    filter_fn: Dict[str, BaseFilter]
    action_space: spaces.Dict
    observation_space: spaces.Space[Any] | None
    runner: Optional[EnvironmentRunner] = None
    obs_queue: Optional[Queue[Dict[str, Any]]] = None
    act_queue: Optional[Queue[Any]] = None
    infos_queue: Optional[Queue[Dict[str, Any]]] = None
    episode = -1
    timestep = 0
    terminateds = False
    truncateds = False
    last_obs: Dict[str, Any]
    last_infos: Dict[str, Any]
    output_path: Optional[str]
    ep_version: str = EP_VERSION

    def __init__(
        self,
        env_config: Dict[str, Any]
        ) -> None:
        """
        Initializes the BaseEnvironment class.

        Args:
            env_config (Dict[str, Any]): Configuration settings for the environment.
        """
        self.env_config = env_config

        self.ep_version = self.env_config.get("ep_version", EP_VERSION)
        self.worker_index: int = self.env_config.get("worker_index", 0)

        # === AGENTS === #
        # Define all agent IDs that might even show up in your episodes.
        self.possible_agents = list(self.env_config["agents_config"].keys())  # type: ignore[assignment]

        assert len(self.possible_agents) > 0, f"""
        Environment: At least one agent must be defined in the
        environment, but {len(self.possible_agents)} were found.
        """

        logger.info("Environment: Possible agents: %s", self.possible_agents)
        # If your agents never change throughout the episode, set
        # `self.agents` to the same list as `self.possible_agents`.
        self.agents = self.possible_agents
        # Otherwise, you will have to adjust `self.agents` in `reset()` and `step()` to whatever the
        # currently "alive" agents are.


        # Episode function.
        self.episode_fn: BaseEpisode = self.env_config['episode_fn'](
            self.env_config["episode_fn_config"]
            )
        logger.debug(
            "Environment: Episode configuration: %s",
            self.episode_fn.get_episode_config(self.env_config)
            )

        # Connector funtion.
        self.connector_fn: BaseConnector = self.env_config['connector_fn'](
            self.env_config["connector_fn_config"]
            )
        logger.debug(
            "Environment: Connector configuration: %s",
            self.connector_fn.connector_fn_config
            )

        # This allow to construct the default connector based on the env_config.
        if isinstance(self.connector_fn, DefaultConnector):
            self.connector_fn.env_config = self.env_config

        # Here the index for the observation space is applied.
        for agent in self.possible_agents:
            self.connector_fn.get_agent_obs_indexed(agent)

        # Action space dictionary.
        action_space: Dict[str, Any] = {}
        self.action_mapper_fn: Dict[str, BaseActionMapper] = {}
        self.filter_fn: Dict[str, BaseFilter] = {}
        self.reward_fn: Dict[str, BaseReward] = {}

        # asigning the configuration of the environment.
        for agent in self.possible_agents:
            # Action Mapper init.
            self.action_mapper_fn[str(agent)] = self.env_config["agents_config"][
                agent]["action_mapper"]['action_mapper_fn'](
                agent,
                self.env_config["agents_config"][agent]["action_mapper"]["action_mapper_config"]
            )

            logger.info("""
                Environment:The ActionMapper function for agent %s was initialized.
                """, agent)

            self.action_mapper_fn[str(agent)].actuator_names(
                self.env_config["agents_config"][agent]["action"]["actuators"]
                ) # Asignation of actuator names to action mapper.

            logger.info("""
                        Envitonment: The actuator names in ActionMapper function of agent %s were updated.
                        """, agent)

            action_space.update({str(agent): self.action_mapper_fn[
                str(agent)].get_action_space_dim()}) # Asignation of environment action space.

            logger.info("""
                        Environment: The action space of agent %s was assignated to the action space.
                        """, agent)

            # Filter init.
            self.filter_fn.update({
                str(agent): self.env_config["agents_config"][agent]["filter"]['filter_fn'](
                    agent,
                    self.env_config["agents_config"][agent]["filter"]["filter_fn_config"]
                )})
            logger.info("Environment: The filter of agent %s was initialized.", agent)

            # Reward init.
            self.reward_fn.update({
                str(agent): self.env_config["agents_config"][agent]["reward"]['reward_fn'](
                    agent,
                    self.env_config["agents_config"][agent]["reward"]["reward_fn_config"]
                    )})
            self.reward_fn[str(agent)].reset() # Reset the reward function.
            self.reward_fn[str(agent)].set_initial_parameters(
                self.connector_fn.obs_indexed[str(agent)]
                )

            logger.debug("Environment: Reward function for agent %s initialized.", agent)


        # Build the action_space dictionary.
        self.action_space = spaces.Dict(action_space) # type: ignore
        logger.debug("Environment: Action space: %s", self.action_space)

        # asignation of environment observation space.
        self.observation_space = self.connector_fn.get_all_agents_obs_spaces_dict(
            self.agents
            ) # type: ignore
        logger.debug("Environment: Observation space: %s", self.observation_space)

        # super init of the base class (after the previos definition to avoid
        # errors with agents argument).
        super().__init__()

        # EnergyPlusRunner class and queues for communication between MDP and EnergyPlus.
        self.runner: Optional[EnvironmentRunner] = None
        self.obs_queue: Optional[Queue[Dict[str, Any]]] = None
        self.act_queue: Optional[Queue[Any]] = None
        self.infos_queue: Optional[Queue[Dict[str, Any]]] = None

        # === CONTROLS === #
        # variable for the registry of the episode number.
        self.episode = -1
        self.timestep = 0
        self.terminateds = True
        self.truncateds = False
        self.env_config['num_time_steps_in_hour'] = 0
        # Truncate the simulation RunPeriod into shorter episodes defined in days. Default: 0
        self.cut_episode_len: int = self.env_config.get('cut_episode_len', 0)
        # dict to save the last observation and infos in the environment.
        self.last_obs: Dict[str, Any] = {agent: None for agent in self.agents}
        self.last_infos: Dict[str, Any] = {agent: {} for agent in self.agents}

        # === DATA MANAGEMENT === #
        # output_path: Path to save the EnergyPlus simulation results.
        self.output_path = self.env_config["output_path"]
        if self.output_path is None:
            self.output_path = tempfile.gettempdir()
        logger.info("""
                    Environment: Output path for EnergyPlus simulation results: %s
                    """, self.output_path)

        # If epjson_path is a IDF file, transform it into a epJSON file.
        if env_config['epjson_path'].endswith(".idf"):
            print("""
                  WARNING: Consider using epJSON files for full
                  compatibility with the Episodes API.
                  """)

        # Boolean to decide when the horizon is finete or infinite. With
        # infinit horizon, "terminateds" is allways false and "truncateds" is used.
        self.finite_horizon: bool = self.env_config["finite_horizon"]

        logger.info("Environment: Environment initialization complete")

    @override(MultiAgentEnv)
    def reset(
        self, *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
        ):
        """
        Sets up a new episode of the environment.

        Returns:
            Dict[str, Any]: Initial observations for each agent.
        """
        # Call super's `reset()` method to (maybe) set the given `seed`.
        super().reset(seed=seed, options=options) # type: ignore

        # Increment the counting of episodes in 1.
        self.episode += 1
        # saving the episode in the env_config to use across functions.
        self.env_config['episode'] = self.episode
        # stablish the timestep counting in zero.
        self.timestep = 0
        # Condition of truncated episode
        if self.terminateds:
            # Condition implemented to restart a new epsiode when simulation is completed and
            # EnergyPlus Runner is already inicialized.
            if self.runner is not None:
                self.close()
            # Define the queues for flow control between MDP and EnergyPlus threads in a max size
            # of 1 because EnergyPlus timestep will be processed at a time.
            self.obs_queue = Queue(maxsize=1)
            self.act_queue = Queue(maxsize=1)
            self.infos_queue = Queue(maxsize=1)

            # episode_config_fn: Function that take the env_config as argument and upgrade the value
            # of env_config['epjson'] (str). Buid-in function allocated in tools.ep_episode_config
            try:
                self.env_config = self.episode_fn.get_episode_config(self.env_config)
                self.agents = self.episode_fn.get_episode_agents(self.possible_agents)

                logger.debug("Environment: Episode configuration: %s", self.env_config)

            except (ValueError, FileNotFoundError) as exc:
                raise ValueError(
                    """The episode configuration is not valid.
                    Please check the episode configuration."""
                ) from exc

            # Update the rewards functions. The parameters of the reward function
            # could be modify by the episode function, due that it's update here.
            for agent in self.agents:
                self.reward_fn.update(
                    {agent: self.env_config["agents_config"][agent]["reward"]['reward_fn'](
                    agent,
                    self.env_config["agents_config"][agent]["reward"]["reward_fn_config"]
                    )})
                self.reward_fn[agent].reset() # Reset the reward function.
                self.reward_fn[agent].set_initial_parameters(self.connector_fn.obs_indexed[agent])

                logger.debug("Environment: Reward function for agent %s initialized.", agent)

            observation_config: Dict[str, Any] = {}
            actuator_config: Dict[str, Any] = {}
            for agent in self.agents:
                observation_config.update({
                    agent: self.env_config["agents_config"][agent]["observation"]
                    })
                actuator_config.update({agent: self.env_config["agents_config"][agent]["action"]})

            generals_config: Dict[str, Any] = {
                "ep_terminal_output": self.env_config["ep_terminal_output"],
                "timeout": self.env_config["timeout"],
                "epw_path": self.env_config["epw_path"],
                "output_path": self.env_config["output_path"],
                "epjson_path": self.env_config["epjson_path"],
                "evaluation": self.env_config["evaluation"],
                "csv": False
            }

            self.worker_index = self.env_config.get("worker_index", 0)
            # Start EnergyPlusRunner whith the following configuration.
            self.runner = EnvironmentRunner(
                episode = self.episode,
                obs_queue = self.obs_queue,
                act_queue = self.act_queue,
                infos_queue = self.infos_queue,
                agents = self.agents,
                filter_fn = self.filter_fn,
                action_mapper = self.action_mapper_fn,
                connector_fn = self.connector_fn,
                observation_config = observation_config,
                generals_config = generals_config,
                actuator_config = actuator_config,
                ep_worker_path = self.env_config.get(
                    "ep_workers_paths", {}
                    ).get(self.worker_index, None),
                ep_version = self.ep_version
            )
            # Divide the thread in two in this point.
            self.runner.start()
            # Wait untill an observation and an infos are made, and get the values.
            self.runner.obs_event.wait()
            if self.runner.callback_error is not None:
                raise self.runner.callback_error
            self.last_obs = self.obs_queue.get()
            if self.runner.callback_error is not None:
                raise self.runner.callback_error
            self.runner.infos_event.wait()
            self.last_infos = self.infos_queue.get()
            # END OF THE LOOP

        obs = self.last_obs
        infos = self.last_infos

        self.terminateds = False
        self.truncateds = False

        return obs, infos

    @override(MultiAgentEnv)
    def step(
        self,
        action_dict: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        """
        The core method where agents take actions, and the environment
        updates its state accordingly.

        Args:
            action_dict (Dict[str, Any]): Actions taken by each agent.

        Returns:
            Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool],
            Dict[str, bool], Dict[str, Any]]:
                Observations, rewards, done flags, truncated flags, and
                additional info for each agent.
        """
        # increment the timestep in 1.
        self.timestep += 1

        # ===CONTROLS=== #
        # terminated variable is used to determine the end of a episode.
        # Is stablished as False until the
        # environment present a terminal state.
        terminated: Dict[str, bool] = {}
        truncated: Dict[str, bool] = {}

        if self.env_config["evaluation"]:
            self.truncateds = False
        elif self.cut_episode_len == 0:
            self.truncateds = False
        else:
            if self.timestep % self.cut_episode_len == 0:
                self.truncateds = True
                logger.debug("""
                    Environment: Episode truncated after %s timesteps.
                    """, self.cut_episode_len)
        # timeout is set to 10s to handle the time of calculation of EnergyPlus simulation.
        # timeout value can be increased if EnergyPlus timestep takes longer.
        timeout = self.env_config["timeout"]

        # check for simulation errors.
        assert self.runner is not None, """
            EnergyPlus Runner is not initialized. Please call reset() first.
            """
        if self.runner.callback_error is not None:
            raise self.runner.callback_error
        if self.runner.failed():
            self.terminateds = True
            logger.error("Environment: EnergyPlus failed with an error!")
        # simulation_complete is likely to happen after last env step()
        # is called, hence leading to waiting on queue for a timeout.
        if self.runner.simulation_complete:
            # if the simulation is complete, the episode is ended.
            self.terminateds = True
            # we use the last observation as a observation for the timestep.
            obs = self.last_obs
            infos = self.last_infos
            logger.info("""
                Environment: Simulation completed after %s timesteps.
                """, self.timestep)

        # if the simulation is not complete, enqueue action (received by EnergyPlus through
        # dedicated callback) and then wait to get next observation.
        else:
            try:
                assert isinstance(self.act_queue, Queue), """
                Action queue is not initialized. Please call reset() first.
                """
                assert isinstance(self.obs_queue, Queue), """
                Observation queue is not initialized. Please call reset() first.
                """
                assert isinstance(self.infos_queue, Queue), """
                Infos queue is not initialized. Please call reset() first.
                """
                # Send the action to the EnergyPlus Runner flow.
                self.act_queue.put(action_dict)
                self.runner.act_event.set()
                # Modify the quantity of agents in the environment for this timestep, if apply.
                active_agents = self.episode_fn.get_timestep_agents(
                    self.possible_agents
                )
                self.agents = active_agents  # type: ignore[reportIncompatibleVariableOverride]
                self.runner.agents = active_agents

                # Get the return observation and infos after the action is applied.
                self.runner.obs_event.wait(timeout=timeout)
                if self.runner.callback_error is not None:
                    raise self.runner.callback_error
                current_obs = self.obs_queue.get(timeout=timeout)
                if self.runner.callback_error is not None:
                    raise self.runner.callback_error
                self.runner.infos_event.wait(timeout=timeout)
                infos = self.infos_queue.get(timeout=timeout)

                for agent in self.agents:
                    if infos[str(agent)].get("is_final_timestep", False):
                        self.terminateds = True
                        break

                obs: Dict[str, Any] = {}
                for agent in self.agents:
                    obs[str(agent)] = current_obs[str(agent)]

            except (Full, Empty):
                # logger.info("Queue timeout, ending episode early.")
                # Set the terminated variable into True to finish the episode.
                self.terminateds = True
                # We use the last observation as a observation for the timestep.
                obs = self.last_obs
                infos = self.last_infos
                # logger.info(f"Observation for terminal timestep {self.timestep}")

        # Calculate the reward in the timestep
        reward_dict: Dict[str, float] = {}
        reward_info: Dict[str, Dict[str, Any]] = {}
        for agent in obs.keys():
            # The reward function instance can be None if not defined for an agent.
            # We use .get() for safer access and check for None.
            assert isinstance(agent, str), f"Agent {agent} is not a string."

            reward_fn_instance = self.reward_fn.get(agent)
            if reward_fn_instance:
                obs_to_reward = self.last_obs[str(agent)]
                next_obs_to_reward = obs[str(agent)]

                reward_dict[agent], reward_info[agent] = reward_fn_instance.get_reward(
                    obs_to_reward,
                    action_dict.get(agent),
                    next_obs_to_reward,
                    self.terminateds,
                    self.truncateds
                )
            else:
                # Assign a default reward of 0.0 if no reward function is found.
                reward_dict[agent] = 0.0
                reward_info[agent] = {}

            # Add reward_info to infos
            infos[str(agent)].update(reward_info[agent])

        # Upgrade last observation and infos dicts.
        self.last_obs = obs
        self.last_infos = infos

        if self.finite_horizon:

            terminated["__all__"] = self.terminateds
            truncated["__all__"] = self.truncateds

            return obs, reward_dict, terminated, truncated, infos

        # With infinit horizon, `terminateds=False` and `truncated` is used to end the episode.
        end: bool = False
        if self.terminateds or self.truncateds:
            end = True

        terminated["__all__"] = False
        truncated["__all__"] = end

        return obs, reward_dict, terminated, truncated, infos

    @override(MultiAgentEnv)
    def close(self):
        """
        Stops the EnergyPlus simulation when the environment is no longer needed.
        """
        if self.runner is not None:
            self.runner.stop()

    @override(MultiAgentEnv)
    def render(self, mode: str = "human") -> None:
        """
        Placeholder method for rendering functionality.
        """
        msg = """
            Environment: This method is not implemented yet.
            Please implement it in the child class.
            """
        logger.error(msg)
        raise NotImplementedError(msg)


    def get_episode_folder_path(self) -> str:
        """
        Returns the folder path for the current episode.
        Ensures that the path is a string.
        """
        assert self.runner is not None, "MultiAgentEnvironment: Runner is not initialized."

        episode_folder_path = self.runner.episode_folder_path

        assert isinstance(episode_folder_path, str), f"""
            MultiAgentEnvironment: The attribute type for
            'episode_folder_path' is not 'str' but '{type(episode_folder_path)}'.
            """

        return episode_folder_path
