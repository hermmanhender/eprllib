"""Miscellaneous helpers of the EnvironmentRunner."""
import os
from queue import Queue
from typing import Any, Dict, List, Tuple


def make_eplus_args(
    generals_config: Dict[str, Any], episode: int, unique_id: float
    ) -> Tuple[List[str | bytes], str]:
    """
    Make the command line arguments to pass to EnergyPlus.

    Returns:
        Tuple[List[str | bytes], str]: The arguments and the episode output folder path.
    """
    prefix = "evaluation-episode" if generals_config['evaluation'] else "episode"
    episode_folder_path = (
        f"{generals_config['output_path']}/{prefix}-{episode:08}-{os.getpid():05}-{unique_id}"
    )
    eplus_args: List[str | bytes] = ["-r"] if generals_config.get("csv", False) else []
    eplus_args += [
        "-w", generals_config["epw_path"],
        "-d", episode_folder_path,
        generals_config["epjson_path"],
    ]
    return eplus_args, episode_folder_path


def flush_queues(*queues: Queue[Any]) -> None:
    """Empty the given queues."""
    for q in queues:
        while not q.empty():
            q.get()
