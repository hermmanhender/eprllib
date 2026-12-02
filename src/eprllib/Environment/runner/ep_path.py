"""Configuration of the Python/OS paths needed to import the EnergyPlus API."""
import os
import sys
from threading import Lock
from typing import Optional

from ...Utils.add_ep_to_path import EP_API_add_path
from ...Utils.logger import logger


_dll_directory_handles: dict[str, object] = {}
_dll_directory_lock = Lock()


def configure_ep_paths(ep_worker_path: Optional[str], ep_version: str) -> Optional[str]:
    """
    Resolve the EnergyPlus path (if not given) and register it in `sys.path`,
    `PYTHONPATH`, `PATH` and the Windows DLL search directories.

    Args:
        ep_worker_path (Optional[str]): EnergyPlus installation path, or None/"" to autodetect.
        ep_version (str): EnergyPlus version used for autodetection.

    Returns:
        Optional[str]: The resolved EnergyPlus path.
    """
    if not ep_worker_path:
        try:
            ep_worker_path = EP_API_add_path(ep_version)
        except RuntimeError as e:
            logger.error("EnvironmentRunner: Failed to add EnergyPlus API path: %s", e)
            sys.exit(1)

    if ep_worker_path:
        if ep_worker_path not in sys.path:
            sys.path.insert(0, ep_worker_path)

        if ep_worker_path not in os.environ.get("PYTHONPATH", ""):
            os.environ["PYTHONPATH"] = f"""
            {ep_worker_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}
            """

        if ep_worker_path not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{ep_worker_path}{os.pathsep}{os.environ.get('PATH', '')}"

        # Avoids "DLL load failed" for Python >= 3.8 on Windows.
        if hasattr(os, 'add_dll_directory'):
            directory_key = os.path.normcase(os.path.abspath(ep_worker_path))
            with _dll_directory_lock:
                if directory_key not in _dll_directory_handles:
                    try:
                        _dll_directory_handles[directory_key] = os.add_dll_directory(ep_worker_path)
                    except RuntimeError as e:
                        logger.debug("EnvironmentRunner: Could not explicitly add DLL directory: %s", e)

    return ep_worker_path
