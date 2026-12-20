"""The browser host must preserve the project's simulation clock."""

import ast
import copy
import json
import os
from pathlib import Path
import sys
import types

import pytest


BOOTSTRAP = Path(__file__).resolve().parents[1] / "native/bootstrap.py"


def _function(name, namespace):
    node = next(
        node for node in ast.parse(BOOTSTRAP.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(compile(ast.Module([node], type_ignores=[]), str(BOOTSTRAP), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("authored", [False, True])
@pytest.mark.parametrize("fixed_step,maximum_delta", [(0.02, 1.0 / 3.0), (0.01, 0.5), (0.04, 0.04)])
def test_physics_configuration_preserves_simulation_clock(monkeypatch, tmp_path, authored, fixed_step, maximum_delta):
    configuration = {
        "fixed_delta_time": fixed_step, "max_fixed_delta_time": maximum_delta,
        "gravity": [0.0, -9.81, 0.0], "point_velocity_sleep_threshold": 0.005,
        "temp_allocator_mb": 256, "max_jobs": 4096, "max_barriers": 16,
        "max_bodies": 65536, "max_body_pairs": 65536,
        "max_contact_constraints": 65536, "max_concurrency": 0,
    }
    settings_file = tmp_path / "PhysicsSettings.json"
    if authored:
        settings_file.write_text(json.dumps(configuration), encoding="utf-8")
    settings = types.SimpleNamespace(
        settings_path=lambda root: str(settings_file),
        load=lambda root: copy.deepcopy(configuration),
    )
    physics = types.ModuleType("infernux.physics")
    physics.settings = settings
    package = types.ModuleType("infernux")
    package.__path__ = []
    timing = types.ModuleType("infernux.timing")
    timing.Time = types.SimpleNamespace()
    published = []
    host = types.ModuleType("_InfernuxWebHost")
    host.configure_physics = lambda document: published.append(json.loads(document))
    asset_files = types.ModuleType("infernux.engine.platform_player_bootstrap")
    asset_files.project_file_exists = os.path.isfile
    for name, module in {
        "infernux": package, "infernux.physics": physics, "infernux.timing": timing,
        "_Infernux": types.ModuleType("_Infernux"), "_InfernuxWebHost": host,
        "infernux.engine.platform_player_bootstrap": asset_files,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    configure = _function("infernux_web_configure_physics", {
        "os": os, "json": json, "_runtime_data_root": str(tmp_path),
        "_install_platform_runtime_api": lambda module: None,
        "_stage_web_project_modules": lambda: None,
    })

    assert configure() is True
    assert len(published) == 1
    actual = published[0]
    assert actual["fixed_delta_time"] == fixed_step
    assert actual["max_fixed_delta_time"] == maximum_delta
    assert timing.Time._fixed_delta_time == fixed_step
    assert timing.Time._maximum_delta_time == maximum_delta
    assert actual["max_concurrency"] == 1
    assert actual["gravity"] == configuration["gravity"]
    assert actual["point_velocity_sleep_threshold"] == configuration["point_velocity_sleep_threshold"]
    if authored:
        assert actual == {**configuration, "max_concurrency": 1}
        assert json.loads(settings_file.read_text(encoding="utf-8")) == configuration
    else:
        assert actual["temp_allocator_mb"] == 32
        assert actual["max_bodies"] == 8192
        assert not settings_file.exists()


def test_player_host_receives_unscaled_browser_elapsed_time(monkeypatch):
    calls = []
    events = types.ModuleType("infernux.engine.runtime_event_queue")
    events.drain = lambda: calls.append(("events",))
    monkeypatch.setitem(sys.modules, "infernux.engine.runtime_event_queue", events)
    session = types.SimpleNamespace(is_playing=False, startup_ready=False)
    splash = types.SimpleNamespace(
        allows_activation=True,
        update=lambda delta, width, height, ready: calls.append(("splash", delta, ready)) or not ready,
        close=lambda: calls.append(("close",)),
    )
    tick = _function("infernux_web_tick", {
        "_player_session": session,
        "_player_host": types.SimpleNamespace(
            _runtime_is_closing=lambda: False,
            prepare_frame=lambda delta: calls.append(("frame", delta)),
        ),
        "_web_splash": splash, "_frame_count": 0,
        "_web_activation_requested": False,
        "_activate_web_player_session": lambda: calls.append(("activate",)),
        "_screen_width": 1280, "_screen_height": 720,
        "_complete_pending_audio_activation": lambda: None,
    })
    assert tick(0.2, False) is True
    assert calls == [("frame", 0.2), ("splash", 0.2, False)]
    calls.clear()
    session.startup_ready = True
    assert tick(0.3, False) is True
    assert calls == [("frame", 0.3), ("splash", 0.25, False), ("activate",)]
    calls.clear()
    session.is_playing = True
    assert tick(0.4, True) is False
    assert calls == [("frame", 0.4), ("splash", 0.25, True), ("close",), ("events",)]
