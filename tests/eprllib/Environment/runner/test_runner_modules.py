import os
from queue import Queue
from unittest.mock import MagicMock

import pytest

from eprllib.Environment.runner.actions import apply_agent_actions, apply_internal_actuators
from eprllib.Environment.runner.collect_obs import collect_agent_states, is_last_timestep
from eprllib.Environment.runner import ep_path
from eprllib.Environment.runner.handles import init_handles
from eprllib.Environment.runner.observations import (
    get_other_obs,
    get_simulation_parameters_values,
    get_zone_simulation_parameters_values,
)
from eprllib.Environment.runner.state_readers import get_variables_state
from eprllib.Environment.runner.utils import flush_queues, make_eplus_args
from eprllib.Environment.runner.variable_definitions import (
    build_internal_actuators,
    set_internal_actuators,
    set_meters,
    set_variables,
)


def test_configure_ep_paths_registers_each_dll_directory_once(monkeypatch, tmp_path):
    add_directory = MagicMock()
    monkeypatch.setattr(ep_path.os, "add_dll_directory", add_directory, raising=False)
    monkeypatch.setattr(ep_path, "_dll_directory_handles", {}, raising=False)
    monkeypatch.setattr(ep_path.sys, "path", list(ep_path.sys.path))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PYTHONPATH", "")
    first = str(tmp_path / "worker_0")
    second = str(tmp_path / "worker_1")

    for _ in range(1200):
        assert ep_path.configure_ep_paths(first, "24-2-0") == first
    ep_path.configure_ep_paths(second, "24-2-0")

    assert add_directory.call_count == 2
    assert add_directory.call_args_list[0].args == (first,)
    assert add_directory.call_args_list[1].args == (second,)


def test_configure_ep_paths_retries_failed_dll_registration(monkeypatch, tmp_path):
    add_directory = MagicMock(side_effect=[FileNotFoundError("missing"), MagicMock()])
    monkeypatch.setattr(ep_path.os, "add_dll_directory", add_directory, raising=False)
    monkeypatch.setattr(ep_path, "_dll_directory_handles", {}, raising=False)
    monkeypatch.setattr(ep_path.sys, "path", list(ep_path.sys.path))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PYTHONPATH", "")
    path = str(tmp_path / "worker")

    with pytest.raises(FileNotFoundError):
        ep_path.configure_ep_paths(path, "24-2-0")
    assert ep_path.configure_ep_paths(path, "24-2-0") == path
    assert add_directory.call_count == 2


def test_is_last_timestep():
    assert is_last_timestep(12, 31, 23, 4, 4, 12, 31)
    assert not is_last_timestep(12, 31, 23, 3, 4, 12, 31)
    assert not is_last_timestep(12, 30, 23, 4, 4, 12, 31)


def test_set_variables_and_meters():
    cfg = {"a": {"variables": [("Temp", "Zone")], "meters": None}}
    variables, handles = set_variables(cfg, "a")
    assert list(variables.values()) == [("Temp", "Zone")] and handles == {}
    assert set_meters(cfg, "a") == ({}, {})


def test_internal_actuators():
    cfg = {"a": {"user_occupation_function": True, "occupation_schedule": ("S", "Sched", "Val")},
           "b": {"user_occupation_function": True, "occupation_schedule": ("S", "Sched", "Val")}}
    acts = build_internal_actuators(["a", "b"], cfg)
    assert acts == [("S", "Sched", "Val")]
    defs, handles = set_internal_actuators(acts)
    assert len(defs) == 1 and handles == {}
    with pytest.raises(ValueError):
        build_internal_actuators(["a"], {"a": {"user_occupation_function": True}})


@pytest.mark.parametrize(
    ("evaluation", "csv", "prefix"),
    [(True, True, "evaluation-episode"), (False, False, "episode")],
)
def test_make_eplus_args_and_flush(evaluation, csv, prefix):
    gc = {"evaluation": evaluation, "output_path": "out", "epw_path": "w.epw", "epjson_path": "m.epJSON", "csv": csv}
    args, folder = make_eplus_args(gc, 3, 1.5)
    assert folder == f"out/{prefix}-00000003-{os.getpid():05}-1.5"
    assert args == (["-r"] if csv else []) + ["-w", "w.epw", "-d", folder, "m.epJSON"]
    q = Queue()
    q.put(1)
    flush_queues(q)
    assert q.empty()


def test_get_variables_state():
    ex = MagicMock()
    ex.get_variable_value.return_value = 7
    assert get_variables_state(ex, "s", {"x": 1}) == {"x": 7}


def test_zone_parameters_filtering():
    ex = MagicMock()
    ex.system_time_step.return_value = 0.1
    cfg = {"a": {"zone_simulation_parameters": {
        "system_time_step": True, "zone_time_step": False, "zone_time_step_number": False}}}
    result = get_zone_simulation_parameters_values(ex, "s", "a", cfg)
    assert list(result.values()) == [0.1]
    ex.zone_time_step.assert_not_called()


def test_simulation_parameters_only_enabled():
    from eprllib.Environment.runner.observations import WEATHER_VARIABLES, _SIMPLE_PARAMETERS
    ex = MagicMock()
    ex.month.return_value = 5
    names = _SIMPLE_PARAMETERS + ["minutes"] + [
        f"{d}_weather_{v}_at_time" for d in ("today", "tomorrow") for v in WEATHER_VARIABLES]
    cfg = {"a": {"simulation_parameters": {n: n == "month" for n in names}}}
    assert list(get_simulation_parameters_values(ex, "s", "a", cfg).values()) == [5]
    ex.today_weather_albedo_at_time.assert_not_called()


def test_get_other_obs():
    cfg = {"a": {"other_obs": {"k": 1}}}
    assert list(get_other_obs("a", cfg).values()) == [1]


def test_init_handles_not_ready_and_error():
    ex = MagicMock()
    ex.api_data_fully_ready.return_value = False
    internal = {"internal_actuators": [{}, {}]}
    assert init_handles(ex, "s", [], {}, internal) is False

    ex.api_data_fully_ready.return_value = True
    ex.get_variable_handle.return_value = -1
    ex.list_available_api_data_csv.return_value = b"data"
    agent_vars = {"a_variables": [{"v": ("n", "k")}, {}], "a_internal_variables": [{}, {}],
                  "a_meters": [{}, {}], "a_actuators": [{}, {}]}
    with pytest.raises(ValueError):
        init_handles(ex, "s", ["a"], agent_vars, internal)


def test_apply_actions():
    ex = MagicMock()
    mapper = MagicMock()
    mapper.agent_to_actuator_action.return_value = {"act": 1}
    mapper.get_actuator_action.return_value = 22.0
    handles = {"a_actuators": [{"act": ("x", "y", "z")}, {"act": 5}]}
    apply_agent_actions(ex, "s", {"a": 0}, {"a": mapper}, handles)
    ex.set_actuator_value.assert_called_once_with(state="s", actuator_handle=5, actuator_value=22.0)

    mapper.agent_to_actuator_action.return_value = {"act": None}
    with pytest.raises(ValueError):
        apply_agent_actions(ex, "s", {"a": 0}, {"a": mapper}, handles)

    ex.reset_mock()
    apply_internal_actuators(ex, "s", {"internal_actuators": [{"i": 1}, {"i": 9}]}, 0.5)
    ex.set_actuator_value.assert_called_once_with(state="s", actuator_handle=9, actuator_value=0.5)


def test_collect_agent_states_minimal():
    ex = MagicMock()
    ex.get_variable_value.return_value = 3
    cfg = {"a": {
        "simulation_parameters": {}, "zone_simulation_parameters": {
            "system_time_step": False, "zone_time_step": False, "zone_time_step_number": False},
        "use_one_day_weather_prediction": False, "other_obs": {},
        "user_occupation_function": False, "user_occupation_forecast": False}}
    # simulation_parameters must contain every parameter; use a defaultdict-like stub.
    class AllFalse(dict):
        def __missing__(self, key):
            return False
    cfg["a"]["simulation_parameters"] = AllFalse()
    handles = {"a_variables": [{}, {"v": 1}], "a_internal_variables": [{}, {}],
               "a_meters": [{}, {}], "a_actuators": [{}, {}]}
    states, occ = collect_agent_states(ex, "s", ["a"], cfg, handles)
    assert states == {"a": {"v": 3}} and occ is None
