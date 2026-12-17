"""Bootstrap contract between the browser host and the Infernux wasm runtime."""

from __future__ import annotations

from collections import deque
import importlib.util
import json
import marshal
import math
import os
import struct
import sys
from types import CodeType, ModuleType
from typing import Any


_events: deque[tuple[str, dict[str, Any]]] = deque(maxlen=4096)
_seen_event_kinds: set[str] = set()
_frame_count = 0
_player_session: Any = None
_player_host: Any = None
_player_scene_manager: Any = None
_player_plugin_manager: Any = None
_player_initial_scene_path = ""
_player_runtime_manifest: Any = None
_player_runtime_catalog: Any = None
_player_build_manifest: dict[str, Any] | None = None
_player_asset_database: Any = None
_player_asset_count = 0
_player_type_count = 0
_player_initial_scene_name = ""
_pending_audio_activation = False
_screen_width = 1
_screen_height = 1
_screen_ui_renderer: Any = None
_screen_ui_texture_cache: Any = None
_screen_ui_event_processor: Any = None
_mouse_event_dispatcher: Any = None
_input_scene_token: tuple[int, int] | None = None
_web_splash: Any = None
_web_activation_requested = False
_runtime_api_installed = False
_player_root = "/infernux/player"
_player_python = f"{_player_root}/python/site-packages"
_runtime_data_root = ""
_runtime_package_root = ""
_runtime_content_manifest: dict[str, Any] | None = None
_RUNTIME_ASSET_CATALOG_SCHEMA = "infernux.runtime_asset_catalog"
_RUNTIME_ASSET_CATALOG_FIELDS = frozenset(
    {"$schema", "player_host", "packages", "artifacts"}
)
_RUNTIME_PACKAGE_FIELDS = frozenset(
    {"path", "archive_bytes", "file_count", "raw_bytes", "stored_bytes", "codec"}
)
# Browser/WASM does not ship the native Numba/LLVM payload.  Set the explicit
# compatibility profile before project modules are imported.
os.environ.setdefault("INFERNUX_WEB_RUNTIME", "1")
if os.path.isdir(_player_python) and _player_python not in sys.path:
    sys.path.insert(0, _player_python)
if os.path.isdir(_player_root):
    print("INFERNUX_WEB_COOKED_CONTENT_READY root=/infernux/player")


def _validate_runtime_asset_catalog(catalog: Any) -> list[dict[str, Any]]:
    """Reject catalog drift before publishing any package in the VFS."""

    if (
        not isinstance(catalog, dict)
        or catalog.get("$schema") != _RUNTIME_ASSET_CATALOG_SCHEMA
        or set(catalog) != _RUNTIME_ASSET_CATALOG_FIELDS
        or not isinstance(catalog.get("packages"), list)
        or not catalog["packages"]
        or not isinstance(catalog.get("artifacts"), list)
    ):
        raise RuntimeError("Web Player runtime asset catalog uses an unsupported schema")
    packages = catalog["packages"]
    for package in packages:
        if not isinstance(package, dict) or set(package) != _RUNTIME_PACKAGE_FIELDS:
            raise RuntimeError("Web Player runtime catalog package uses an unsupported schema")
    return packages


def _prepare_cooked_player_content() -> str:
    """Validate and mount packaged content without duplicating assets in MEMFS."""

    global _runtime_package_root, _runtime_content_manifest

    if not os.path.isdir(_player_root):
        return ""
    data_roots = sorted(
        os.path.join(_player_root, name)
        for name in os.listdir(_player_root)
        if name.endswith("_Data")
        and os.path.isdir(os.path.join(_player_root, name))
    )
    if len(data_roots) != 1:
        raise RuntimeError(
            "Web Player requires exactly one cooked *_Data directory; "
            f"found {len(data_roots)}"
        )
    data_root = data_roots[0]
    from _InfernuxWebHost import read_entry
    import _Infernux as native_module

    project_root = os.path.join(data_root, "Content")
    registry = native_module._vfs_global_registry()

    catalog = json.loads(
        bytes(read_entry(
            os.path.join(data_root, "AssetCatalog.inxcat"),
            "RuntimeAssetCatalog.json",
        )).decode("utf-8")
    )

    packages = _validate_runtime_asset_catalog(catalog)
    mounted_packages: set[str] = set()
    mounted_entries = 0
    content_manifest = None
    for package_record in packages:
        if not isinstance(package_record, dict):
            raise RuntimeError("Web Player runtime catalog package is invalid")
        relative = str(package_record.get("path", ""))
        normalized = os.path.normpath(relative).replace("\\", "/")
        if not relative or normalized.startswith("../") or os.path.isabs(relative):
            raise RuntimeError("Web Player runtime package path is invalid")
        package = os.path.join(_player_root, *normalized.split("/"))
        summary = native_module._inxpack_read_manifest(package)
        if (
            not isinstance(summary, dict)
            or int(summary.get("archive_bytes", -1))
            != int(package_record.get("archive_bytes", -2))
        ):
            raise RuntimeError(f"Web Player package identity mismatch: {relative}")
        is_content = os.path.basename(normalized) == "Content.inxpkg"
        registry.mount_inxpack(
            project_root, package, 100, False,
            "player-content" if is_content else "web-package:" + normalized,
        )
        if is_content:
            if content_manifest is not None:
                raise RuntimeError("Web Player declares more than one Content package")
            content_manifest = dict(summary)
            os.environ["_INFERNUX_PLAYER_CONTENT_ARCHIVE_SHA256"] = str(summary["archive_sha256"])
            os.environ["_INFERNUX_PLAYER_CONTENT_ARCHIVE_BYTES"] = str(summary["archive_bytes"])
        mounted_packages.add(normalized.casefold())
        mounted_entries += int(summary.get("file_count", 0))

    if content_manifest is None:
        raise RuntimeError("Web Player runtime catalog does not declare Content.inxpkg")

    scripts = 0
    scenes = 0
    for artifact in catalog.get("artifacts", ()):
        logical_type = artifact.get("logical_type")
        if logical_type not in {"compiled_script", "scene_artifact"}:
            continue
        package = os.path.join(_player_root, artifact["package"])
        package_key = os.path.normpath(str(artifact["package"])).replace("\\", "/").casefold()
        if package_key not in mounted_packages:
            raise RuntimeError(
                f"Web Player artifact references an undeclared package: {artifact['package']}"
            )
        payload = read_entry(package, artifact["runtime_path"])
        if logical_type == "compiled_script":
            if len(payload) < 16 or payload[:4] != importlib.util.MAGIC_NUMBER:
                raise RuntimeError(
                    f"Web Player script ABI mismatch: {artifact['runtime_path']}"
                )
            code = marshal.loads(payload[16:])
            if not isinstance(code, CodeType):
                raise RuntimeError(
                    f"Web Player script is not a code object: {artifact['runtime_path']}"
                )
            scripts += 1
        else:
            json.loads(payload)
            scenes += 1

    if scenes == 0:
        raise RuntimeError("Web Player content must contain at least one scene")
    print(
        "INFERNUX_WEB_CONTENT_INDEX_READY "
        f"artifacts={len(catalog.get('artifacts', ()))} scripts={scripts} scenes={scenes} "
        f"mounted={mounted_entries} extracted=0"
    )
    _runtime_package_root = data_root
    _runtime_content_manifest = content_manifest
    os.environ["_INFERNUX_PLAYER_VFS_PROJECT_ROOT"] = project_root
    return project_root


_runtime_data_root = _prepare_cooked_player_content()


def _stage_web_project_modules() -> None:
    """Import the shared module staging helper after the Web API is installed."""
    if _runtime_content_manifest is None:
        raise RuntimeError("Web Player content mount is unavailable")
    from pathlib import Path
    from infernux.engine.platform_player_bootstrap import _stage_project_modules

    _stage_project_modules(Path(_runtime_data_root), _runtime_content_manifest)


def infernux_web_configure_physics() -> bool:
    """Apply project physics settings before the native world is created."""

    if not _runtime_data_root:
        raise RuntimeError("Web Player has no mounted runtime data root")
    import _Infernux as native_module

    _install_platform_runtime_api(native_module)
    _stage_web_project_modules()
    from infernux.physics import settings as physics_settings
    from infernux.engine.platform_player_bootstrap import project_file_exists

    physics_path = physics_settings.settings_path(_runtime_data_root)
    authored = project_file_exists(physics_path)
    configuration = physics_settings.load(_runtime_data_root)
    if not authored:
        # Desktop defaults reserve for very large simulations. A project that
        # needs those capacities can author PhysicsSettings explicitly; a Web
        # project with no file should not commit hundreds of MiB at startup.
        # Capacity limits are platform defaults; the simulation clock remains
        # the shared engine default, independent of presentation frequency.
        configuration.update(
            temp_allocator_mb=32,
            max_jobs=1024,
            max_barriers=8,
            max_bodies=8192,
            max_body_pairs=16384,
            max_contact_constraints=8192,
        )
    # The current Web runtime is intentionally owner-thread driven. Jolt may
    # still publish jobs, but the shared scheduler consumes them serially.
    configuration["max_concurrency"] = 1
    from _InfernuxWebHost import configure_physics
    from infernux.timing import Time

    configure_physics(json.dumps(configuration, separators=(",", ":")))
    Time._fixed_delta_time = configuration["fixed_delta_time"]
    Time._maximum_delta_time = configuration["max_fixed_delta_time"]
    print(
        "INFERNUX_WEB_PHYSICS_CONFIGURED "
        f"source={'project' if authored else 'web-default'} "
        f"temp_mb={configuration['temp_allocator_mb']} "
        f"bodies={configuration['max_bodies']}"
    )
    return True


def _read_json(path: str) -> dict[str, Any]:
    from infernux.engine.platform_player_bootstrap import read_project_json

    document = read_project_json(path)
    if not isinstance(document, dict):
        raise RuntimeError(f"Web Player document must be an object: {path}")
    return document


def _package_namespace(name: str, path: str) -> ModuleType:
    module = ModuleType(name)
    module.__file__ = os.path.join(path, "__init__.py")
    module.__package__ = name
    module.__path__ = [path]
    sys.modules[name] = module
    return module


def _install_platform_runtime_api(native_module: Any) -> None:
    """Assemble the game-facing package without importing editor bootstrap."""

    global _runtime_api_installed
    if _runtime_api_installed:
        return

    package_root = os.path.join(_player_python, "infernux")
    package = _package_namespace("infernux", package_root)
    _package_namespace("infernux.engine", os.path.join(package_root, "engine"))
    core = _package_namespace("infernux.core", os.path.join(package_root, "core"))
    sys.modules["infernux.lib._Infernux"] = native_module

    import importlib

    lib = importlib.import_module("infernux.lib")
    math_module = importlib.import_module("infernux.math")
    debug_module = importlib.import_module("infernux.debug")
    components = importlib.import_module("infernux.components")

    runtime_services = importlib.import_module("infernux.runtime_services")
    web_host = importlib.import_module("_InfernuxWebHost")
    runtime_services.install_runtime_service("gpu-particles", web_host)
    runtime_services.install_runtime_service("text-input", web_host)
    screen_module = importlib.import_module("infernux.screen")
    timing_module = importlib.import_module("infernux.timing")
    mathf_module = importlib.import_module("infernux.mathf")
    scene_module = importlib.import_module("infernux.scene")
    application_module = importlib.import_module("infernux.application")
    lifecycle_public_module = importlib.import_module("infernux.lifecycle")
    coroutine_module = importlib.import_module("infernux.coroutine")
    batch_module = importlib.import_module("infernux.batch")
    instantiate_module = importlib.import_module("infernux.instantiate")
    material_module = importlib.import_module("infernux.core.material")
    texture_module = importlib.import_module("infernux.core.texture")
    render_texture_module = importlib.import_module("infernux.core.render_texture")
    mesh_module = importlib.import_module("infernux.core.mesh")
    shader_module = importlib.import_module("infernux.core.shader")
    ui_module = importlib.import_module("infernux.ui")
    acceptance_module = importlib.import_module("infernux.acceptance")
    audio_clip_module = importlib.import_module("infernux.core.audio_clip")
    physic_material_module = importlib.import_module("infernux.core.physic_material")
    animation_clip_module = importlib.import_module("infernux.core.animation_clip")
    animation_clip3d_module = importlib.import_module("infernux.core.animation_clip3d")
    anim_state_machine_module = importlib.import_module(
        "infernux.core.anim_state_machine"
    )
    assets_module = importlib.import_module("infernux.core.assets")
    data_asset_module = importlib.import_module("infernux.core.data_asset")
    sandbox_files_module = importlib.import_module("infernux.core.sandbox_files")
    asset_ref_module = importlib.import_module("infernux.core.asset_ref")

    core_exports = {
        "Material": material_module.Material,
        "Texture": texture_module.Texture,
        "RenderTexture": render_texture_module.RenderTexture,
        "Mesh": mesh_module.Mesh,
        "Shader": shader_module.Shader,
        "AudioClip": audio_clip_module.AudioClip,
        "PhysicMaterial": physic_material_module.PhysicMaterial,
        "AnimationClip": animation_clip_module.AnimationClip,
        "AnimationFrame": animation_clip_module.AnimationFrame,
        "AnimationClip3D": animation_clip3d_module.AnimationClip3D,
        "ImportedFloatCurve": animation_clip3d_module.ImportedFloatCurve,
        "AnimStateMachine": anim_state_machine_module.AnimStateMachine,
        "AnimState": anim_state_machine_module.AnimState,
        "AnimTransition": anim_state_machine_module.AnimTransition,
        "AnimCondition": anim_state_machine_module.AnimCondition,
        "AnimParameter": anim_state_machine_module.AnimParameter,
        "AssetFile": assets_module.AssetFile,
        "AssetManager": assets_module.AssetManager,
        "DataAsset": data_asset_module.DataAsset,
        "SandboxPath": sandbox_files_module.SandboxPath,
        "TextureRef": asset_ref_module.TextureRef,
        "RenderTextureRef": asset_ref_module.RenderTextureRef,
        "ShaderRef": asset_ref_module.ShaderRef,
        "AudioClipRef": asset_ref_module.AudioClipRef,
        "AnimationClipRef": asset_ref_module.AnimationClipRef,
        "AnimationClip3DRef": asset_ref_module.AnimationClip3DRef,
        "AnimStateMachineRef": asset_ref_module.AnimStateMachineRef,
        "PhysicMaterialRef": asset_ref_module.PhysicMaterialRef,
        "ParticleGraphRef": asset_ref_module.ParticleGraphRef,
        "RenderEffectRef": asset_ref_module.RenderEffectRef,
        "DataAssetRef": asset_ref_module.DataAssetRef,
    }
    for name, value in core_exports.items():
        setattr(core, name, value)
    core.__all__ = tuple(core_exports)

    native_gameplay_exports = (
        "GameObject",
        "Transform",
        "Component",
        "Space",
        "PrimitiveType",
        "PhysicsBackend",
        "LineAlignment",
        "LineTextureMode",
        "LineGradientMode",
        "LineCurveWrapMode",
        "LineColorKey",
        "LineWidthKey",
    )
    for name in native_gameplay_exports:
        if hasattr(lib, name):
            setattr(package, name, getattr(lib, name))
    for name in getattr(math_module, "__all__", ()):
        setattr(package, name, getattr(math_module, name))
    for source in (components, ui_module):
        for name in source.__all__:
            setattr(package, name, getattr(source, name))
    for name in screen_module.__all__:
        setattr(package, name, getattr(screen_module, name))
    gameplay_exports = {
        "Application": application_module.Application,
        "RuntimeAcceptance": acceptance_module.RuntimeAcceptance,
        "RuntimeAcceptanceManifest": acceptance_module.RuntimeAcceptanceManifest,
        "RuntimeAcceptanceTest": acceptance_module.RuntimeAcceptanceTest,
        "InxPreload": lifecycle_public_module.InxPreload,
        "PreloadContext": lifecycle_public_module.PreloadContext,
        "Time": timing_module.Time,
        "Mathf": mathf_module.Mathf,
        "GameObjectQuery": scene_module.GameObjectQuery,
        "LayerMask": scene_module.LayerMask,
        "SceneManager": scene_module.SceneManager,
        "Coroutine": coroutine_module.Coroutine,
        "WaitForSeconds": coroutine_module.WaitForSeconds,
        "WaitForSecondsRealtime": coroutine_module.WaitForSecondsRealtime,
        "WaitForEndOfFrame": coroutine_module.WaitForEndOfFrame,
        "WaitForFrames": coroutine_module.WaitForFrames,
        "WaitForFixedUpdate": coroutine_module.WaitForFixedUpdate,
        "WaitUntil": coroutine_module.WaitUntil,
        "WaitWhile": coroutine_module.WaitWhile,
        "batch_read": batch_module.batch_read,
        "batch_write": batch_module.batch_write,
        "create_batch_handle": batch_module.create_batch_handle,
        "create_component_batch_handle": batch_module.create_component_batch_handle,
        "Instantiate": instantiate_module.Instantiate,
        "Destroy": instantiate_module.Destroy,
        **core_exports,
    }
    for name, value in gameplay_exports.items():
        setattr(package, name, value)
    package.Debug = debug_module.Debug

    def runtime_attribute(name: str) -> Any:
        if name in {"jit", "compute", "components", "input", "lifecycle", "physics", "resources", "ui",
                    "renderstack", "rendergraph"}:
            return importlib.import_module(f"infernux.{name}")
        if name == "RenderStack":
            value = importlib.import_module("infernux.renderstack").RenderStack
            setattr(package, name, value)
            return value
        if name in {"warmup", "JIT_AVAILABLE"}:
            return getattr(importlib.import_module("infernux.jit"), name)
        if name in {"buffer", "Buffer"}:
            compute_module = importlib.import_module("infernux.compute")
            value = getattr(compute_module, name)
            setattr(package, name, value)
            return value
        raise AttributeError(f"module 'infernux' has no attribute {name!r}")

    package.__getattr__ = runtime_attribute
    from infernux.components.registry import ensure_engine_component_catalog_loaded

    ensure_engine_component_catalog_loaded()
    package.__all__ = tuple(
        sorted(
            {
                "Debug",
                "input", "physics", "resources", "ui", "components", "lifecycle",
                *screen_module.__all__,
                *getattr(math_module, "__all__", ()),
                *components.__all__,
                *ui_module.__all__,
                *gameplay_exports,
                *(name for name in native_gameplay_exports if hasattr(lib, name)),
            }
        )
    )
    _runtime_api_installed = True


def _prepare_player_asset_contract() -> None:
    global _player_initial_scene_path, _player_runtime_manifest
    global _player_runtime_catalog, _player_build_manifest, _player_asset_database
    global _player_asset_count, _player_type_count, _player_initial_scene_name

    if _player_runtime_catalog is not None:
        return
    if not _runtime_data_root:
        raise RuntimeError("Web Player has no mounted runtime data root")
    os.environ["_INFERNUX_PLAYER_MODE"] = "1"
    os.environ["_INFERNUX_PLAYER_DATA_ROOT"] = _runtime_package_root
    _persistent_root = "/infernux-player-data"
    os.makedirs(_persistent_root, exist_ok=True)
    os.environ["_INFERNUX_PLAYER_PERSISTENT_DATA_ROOT"] = _persistent_root
    # Loose files are an explicit capability and never share an identity or
    # writable root with cooked assets, bundled Python, or host executables.
    # Keep the Player executable-directory abstraction inside the persistent
    # browser data tree so SandboxPath cannot mutate /infernux/player.
    _loose_root = os.path.join(_persistent_root, "loose")
    os.makedirs(_loose_root, exist_ok=True)
    os.environ["_INFERNUX_PLAYER_INSTALL_ROOT"] = _loose_root
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True

    import _Infernux as native_module

    _install_platform_runtime_api(native_module)
    _stage_web_project_modules()
    from _InfernuxWebHost import initialize_runtime_assets
    from infernux.engine.player_service_graph import (
        PlayerRuntimeAssetCatalog,
        RuntimeProductManifest,
    )
    from infernux.engine.project_context import set_project_root
    from infernux.engine.runtime_type_registry import install_runtime_type_registry
    from infernux.lib import AssetRegistry

    set_project_root(_runtime_data_root)
    manifest_document = _read_json(
        os.path.join(_runtime_package_root, "Player.inxmanifest")
    )
    from _InfernuxWebHost import read_entry

    catalog_document = json.loads(
        bytes(read_entry(
            os.path.join(_runtime_package_root, "AssetCatalog.inxcat"),
            "RuntimeAssetCatalog.json",
        )).decode("utf-8")
    )
    build_manifest_document = json.loads(
        bytes(read_entry(
            os.path.join(_runtime_package_root, "AssetCatalog.inxcat"),
            "BuildManifest.json",
        )).decode("utf-8")
    )
    if not isinstance(build_manifest_document, dict):
        raise RuntimeError("Web Player sealed BuildManifest root is invalid")
    records_path = os.path.join(
        _runtime_data_root, "Library", "RuntimeAssetRecords.json"
    )
    records_document = _read_json(records_path)
    if (
        records_document.get("$schema") != "infernux.runtime_asset_records"
        or set(records_document) != {"$schema", "entries"}
        or not isinstance(records_document.get("entries"), list)
    ):
        raise RuntimeError("Web Player runtime asset records use an unsupported schema")
    type_registry_path = os.path.join(
        _runtime_data_root, "Library", "RuntimeTypeRegistry.json"
    )
    scene_guids = build_manifest_document.get("scene_guids")
    if (
        not isinstance(scene_guids, list)
        or not scene_guids
        or not isinstance(scene_guids[0], str)
    ):
        raise RuntimeError("Web Player BuildManifest has no initial scene GUID")

    asset_count = int(initialize_runtime_assets(_runtime_data_root, records_path))
    print(f"INFERNUX_WEB_ASSET_REGISTRY_READY assets={asset_count}")
    database = AssetRegistry.instance().get_asset_database()
    if database is None or database.asset_count != asset_count:
        raise RuntimeError("Web Player runtime asset database was not published")
    print("INFERNUX_WEB_ASSET_DATABASE_READY")
    type_count = install_runtime_type_registry(type_registry_path)
    print(f"INFERNUX_WEB_TYPE_REGISTRY_READY types={type_count}")
    runtime_manifest = RuntimeProductManifest.from_document(manifest_document)
    runtime_catalog = PlayerRuntimeAssetCatalog.from_documents(
        _runtime_data_root,
        catalog_document,
        records_document,
    )
    print("INFERNUX_WEB_RUNTIME_CONTRACT_READY")
    import infernux.components as runtime_components

    if not hasattr(runtime_components, "ParticleSystem"):
        raise RuntimeError("Web Player component surface omitted ParticleSystem")
    print(
        "INFERNUX_WEB_COMPONENT_SURFACE_READY "
        "audio=true particle=true"
    )
    scene_path = runtime_catalog.resolve_scene(scene_guids[0])
    if scene_path is None:
        raise RuntimeError(
            "Web Player runtime catalog cannot resolve initial scene GUID: "
            f"{scene_guids[0]}"
        )
    _player_initial_scene_path = scene_path
    _player_runtime_manifest = runtime_manifest
    _player_runtime_catalog = runtime_catalog
    _player_build_manifest = build_manifest_document
    _player_asset_database = database
    _player_asset_count = asset_count
    _player_type_count = type_count
    _player_initial_scene_name = scene_guids[0]


def _prepare_player_runtime() -> None:
    global _player_session, _player_host, _player_scene_manager, _player_plugin_manager

    if _player_session is not None:
        return
    _prepare_player_asset_contract()
    from infernux.engine.platform_player_host import PlatformPlayerHost
    from infernux.lib import SceneManager
    from infernux.plugins import PluginManager
    from infernux.resources import engine_font_cjk_path, engine_font_path
    import _InfernuxWebHost as host
    from infernux.engine.build_settings import load_build_settings, normalize_build_settings

    # Install the bundled face before scene loading or user lifecycle hooks can
    # create retained text geometry. The browser has no desktop GUI bootstrap.
    host.screen_ui_set_default_font(engine_font_path, engine_font_cjk_path)

    _player_host = PlatformPlayerHost(
        asset_database=_player_asset_database, frame_work=host.frame_work(),
        compute_host=host.acquire_compute_host(), process_input=_process_screen_ui_events, native_services=host,
        initial_world_count=normalize_build_settings(load_build_settings(_runtime_data_root))["player_initial_world_count"])
    session = _player_host.get_player_runtime()
    from infernux.application import Application
    from infernux.core.assets import AssetManager

    # Bind the platform session before project code or the initial scene can
    # query assets. AssetManager receives only the runtime database installed
    # from RuntimeAssetRecords; managed paths are resolved by the frozen
    # catalog configured immediately below, never by source filesystem scans.
    Application._bind_engine(_player_host, "player")
    AssetManager.initialize(_player_host)
    session.configure_runtime_contract(
        _player_runtime_manifest, _player_runtime_catalog
    )
    session.configure_startup_warmup(_runtime_data_root)
    _player_plugin_manager = PluginManager.startup(
        _runtime_data_root,
        runtime=True,
    )
    scene_manager = SceneManager.instance()
    scene_guid = _player_initial_scene_name
    print(f"INFERNUX_WEB_SCENE_LOADING scene={scene_guid}")
    # Keep the build-authored GUID authoritative across the runtime scene
    # boundary.  The cooked path retained above is only for host-owned JSON
    # inspection (for example the RenderStack bootstrap); PlayerSceneService
    # resolves this GUID exactly once through RuntimeAssetCatalog.
    if not session.queue_initial_scene(scene_guid):
        raise RuntimeError(
            "Web Player could not load its initial scene: "
            f"{session.last_scene_error or scene_guid}"
        )
    _player_session = session
    _player_scene_manager = scene_manager


class _WebSplashPlayer:
    """Engine-canvas splash playback for the WebGPU Player."""

    def __init__(self, items: list[dict[str, Any]], data_root: str) -> None:
        import _InfernuxWebHost as host

        self._host = host
        self._data_root = os.path.abspath(data_root)
        self._items = [self._validate_item(item) for item in items]
        self._index = 0
        self._elapsed = 0.0
        self._holding_image = False
        self._texture_id = 0
        self._width = 0
        self._height = 0
        self._video_payload = b""
        self._video_frames: tuple[tuple[int, int], ...] = ()
        self._video_fps = 0.0
        self._video_frame = -1
        self._loaded = False

    @property
    def is_finished(self) -> bool:
        return self._index >= len(self._items)

    def _validate_item(self, source: Any) -> dict[str, Any]:
        if not isinstance(source, dict):
            raise RuntimeError("Web Player splash entries must be objects")
        required = {"type", "path", "layout", "duration", "fade_in", "fade_out"}
        if set(source) != required:
            raise RuntimeError("Web Player splash entry must use the current exact field set")
        item_type = str(source["type"])
        if item_type not in {"image", "video"}:
            raise RuntimeError(f"Web Player splash type is unsupported: {item_type!r}")
        layout = str(source["layout"])
        if layout not in {"logo", "contain", "cover"}:
            raise RuntimeError(f"Web Player splash layout is unsupported: {layout!r}")
        if item_type == "video" and layout != "cover":
            raise RuntimeError("Web Player video splash must use cover layout")
        relative = str(source["path"])
        normalized = os.path.normpath(relative).replace("\\", "/")
        if not relative or normalized.startswith("../") or os.path.isabs(relative):
            raise RuntimeError("Web Player splash path is invalid")
        path = os.path.abspath(os.path.join(self._data_root, *normalized.split("/")))
        from infernux.engine.platform_player_bootstrap import project_file_exists

        if os.path.commonpath((self._data_root, path)) != self._data_root or not project_file_exists(path):
            raise RuntimeError(f"Web Player splash asset is missing: {relative}")
        duration = float(source["duration"])
        fade_in = float(source["fade_in"])
        fade_out = float(source["fade_out"])
        if (
            not math.isfinite(duration)
            or duration <= 0.0
            or not math.isfinite(fade_in)
            or fade_in < 0.0
            or not math.isfinite(fade_out)
            or fade_out < 0.0
        ):
            raise RuntimeError("Web Player splash timing is invalid")
        return {
            "type": item_type,
            "path": path,
            "layout": layout,
            "duration": duration,
            "fade_in": fade_in,
            "fade_out": fade_out,
        }

    def _upload_image(self, encoded: bytes) -> None:
        texture_id, width, height = self._host.screen_ui_upload_image(
            encoded, self._texture_id
        )
        self._texture_id = int(texture_id)
        self._width = int(width)
        self._height = int(height)

    def _load_item(self) -> None:
        item = self._items[self._index]
        from infernux.engine.platform_player_bootstrap import read_project_bytes

        payload = read_project_bytes(item["path"])
        if item["type"] == "image":
            self._upload_image(payload)
        else:
            if len(payload) < 24 or payload[:8] != b"INFSPLSH":
                raise RuntimeError("Web Player video splash header is invalid")
            count, fps, width, height = struct.unpack_from("<IfII", payload, 8)
            index_end = 24 + int(count) * 8
            if (
                count == 0
                or not math.isfinite(float(fps))
                or fps <= 0.0
                or width == 0
                or height == 0
                or index_end > len(payload)
            ):
                raise RuntimeError("Web Player video splash metadata is invalid")
            frames: list[tuple[int, int]] = []
            frame_data_bytes = len(payload) - index_end
            for frame_index in range(int(count)):
                offset, size = struct.unpack_from("<II", payload, 24 + frame_index * 8)
                if size == 0 or offset > frame_data_bytes or size > frame_data_bytes - offset:
                    raise RuntimeError("Web Player video splash frame index is invalid")
                frames.append((index_end + int(offset), int(size)))
            self._video_payload = payload
            self._video_frames = tuple(frames)
            self._video_fps = float(fps)
            self._video_frame = 0
            self._upload_video_frame(0)
        self._loaded = True

    def _upload_video_frame(self, frame_index: int) -> None:
        offset, size = self._video_frames[frame_index]
        self._upload_image(self._video_payload[offset : offset + size])

    def _duration(self, item: dict[str, Any]) -> float:
        if item["type"] == "video":
            return len(self._video_frames) / self._video_fps
        return float(item["duration"])

    @staticmethod
    def _alpha(elapsed: float, duration: float, fade_in: float, fade_out: float) -> float:
        if elapsed < fade_in:
            return elapsed / fade_in if fade_in > 0.0 else 1.0
        if elapsed > duration - fade_out:
            return max(0.0, duration - elapsed) / fade_out if fade_out > 0.0 else 0.0
        return 1.0

    @staticmethod
    def _layout_rect(
        layout: str, view_width: int, view_height: int, image_width: int, image_height: int
    ):
        if layout == "logo":
            scale = min(view_width * 0.45 / image_width, view_height * 0.45 / image_height)
        elif layout == "contain":
            scale = min(view_width / image_width, view_height / image_height)
        elif layout == "cover":
            scale = max(view_width / image_width, view_height / image_height)
        else:
            raise RuntimeError(f"Web Player splash layout is unsupported: {layout!r}")
        width = image_width * scale
        height = image_height * scale
        return ((view_width - width) * 0.5, (view_height - height) * 0.5, width, height)

    def _release_item(self) -> None:
        self._video_payload = b""
        self._video_frames = ()
        self._video_fps = 0.0
        self._video_frame = -1
        self._loaded = False

    @property
    def allows_activation(self) -> bool:
        return self.is_finished or self._holding_image

    def update(self, delta_time: float, view_width: int, view_height: int, game_ready: bool) -> bool:
        if self.is_finished:
            return False
        if not self._loaded:
            self._load_item()
        item = self._items[self._index]
        duration = self._duration(item)
        last_image = item["type"] == "image" and self._index + 1 == len(self._items)
        if last_image and game_ready:
            return False
        if item["type"] == "video":
            frame_index = min(
                int(self._elapsed * self._video_fps), len(self._video_frames) - 1
            )
            if frame_index != self._video_frame:
                self._upload_video_frame(frame_index)
                self._video_frame = frame_index

        alpha = self._alpha(
            min(self._elapsed, duration), duration, float(item["fade_in"]),
            0.0 if last_image else float(item["fade_out"]),
        )
        x, y, width, height = self._layout_rect(
            item["layout"], view_width, view_height, self._width, self._height
        )
        self._host.screen_ui_begin_frame(view_width, view_height)
        self._host.screen_ui_add_filled_rect(
            1, 0.0, 0.0, float(view_width), float(view_height), 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, False, False
        )
        self._host.screen_ui_add_image(
            1,
            self._texture_id,
            x,
            y,
            x + width,
            y + height,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            alpha,
            0.0,
            False,
            False,
            0.0,
        )
        self._elapsed += max(0.0, float(delta_time))
        if self._elapsed >= duration:
            if last_image:
                self._holding_image = True
                return True
            self._release_item()
            self._index += 1
            self._elapsed = 0.0
        return not self.is_finished

    def close(self) -> None:
        if self._texture_id:
            self._host.screen_ui_release_texture(self._texture_id)
            self._texture_id = 0
        self._release_item()


def _activate_web_player_session() -> None:
    scene = _player_scene_manager.get_active_scene()
    print(
        "INFERNUX_WEB_SCENE_READY "
        f"assets={_player_asset_count} types={_player_type_count} "
        f"objects={len(scene.get_all_objects())} scene={_player_initial_scene_name}"
    )
    if not _player_session.activate():
        raise RuntimeError("Web Player runtime session could not be activated")


def _create_web_splash() -> _WebSplashPlayer | None:
    manifest = _player_build_manifest
    if not isinstance(manifest, dict):
        raise RuntimeError("Web Player sealed BuildManifest is unavailable")
    items = manifest.get("splash_items", [])
    if not isinstance(items, list):
        raise RuntimeError("Web Player splash_items must be an array")
    return _WebSplashPlayer(items, _runtime_data_root) if items else None


def infernux_web_ready(details: dict[str, Any]) -> None:
    """Receive the browser graphics and viewport contract from the native host."""

    global _screen_width, _screen_height, _screen_ui_renderer, _screen_ui_texture_cache
    global _screen_ui_event_processor, _mouse_event_dispatcher, _web_splash

    print(
        "INFERNUX_WEB_HOST_READY "
        f"python=3.13 graphics={details.get('graphics_api')} "
        f"viewport={details.get('width')}x{details.get('height')}"
    )
    if _player_session is None:
        _prepare_player_runtime()
    gpu_physics = _player_build_manifest.get("gpu_physics", {})
    if gpu_physics.get("required"):
        from infernux.lib import Physics

        archive = os.path.join(_runtime_data_root, "Library", "ShaderPrograms", "InxPhyGpu.bin")
        Physics._prepare_startup_gpu_programs(archive)
    _screen_width = max(1, int(details.get("width", 1)))
    _screen_height = max(1, int(details.get("height", 1)))
    _screen_ui_renderer = _WebScreenUIRenderer()
    _screen_ui_texture_cache = _WebScreenUITextureCache()
    from infernux.input import Input
    from infernux.engine.runtime_mouse_events import MouseEventDispatcher
    from infernux.ui.ui_event_system import UIEventProcessor

    Input.set_game_focused(True)
    Input.set_game_viewport_origin(0.0, 0.0)
    _screen_ui_event_processor = UIEventProcessor()
    _mouse_event_dispatcher = MouseEventDispatcher()
    _web_splash = _create_web_splash()
    if _web_splash is not None:
        print(f"INFERNUX_WEB_SPLASH_READY items={len(_web_splash._items)}")
    print("INFERNUX_WEB_AUDIO_USER_ACTIVATION_PENDING")
    return None


def infernux_web_create_render_pipeline():
    """Use the same authored pipeline callback as the desktop Player."""
    from infernux.engine.runtime_screen_ui_pipeline import RuntimeScreenUIRenderPipeline
    from infernux.renderstack._native_pipeline import NativeRenderPipeline
    from infernux.renderstack.render_stack_pipeline import RenderStackPipeline

    return RuntimeScreenUIRenderPipeline(_WebRuntimeUISubmission(), NativeRenderPipeline(RenderStackPipeline()))


def infernux_web_activate(audio_ready: bool) -> bool:
    """Acknowledge the trusted browser gesture used to unlock WebAudio."""

    global _pending_audio_activation
    if not audio_ready:
        raise RuntimeError("Web Player audio did not unlock from the user gesture")
    if _player_session is None or not _player_session.is_playing:
        _pending_audio_activation = True
        print("INFERNUX_WEB_AUDIO_USER_ACTIVATION_QUEUED")
        return True
    print("INFERNUX_WEB_AUDIO_USER_ACTIVATED")
    return True


def infernux_web_input(kind: str, payload: dict[str, Any]) -> None:
    """Queue one normalized browser event for the engine input adapter."""

    global _screen_width, _screen_height
    if kind == "viewport":
        _screen_width = max(1, int(payload.get("width", _screen_width)))
        _screen_height = max(1, int(payload.get("height", _screen_height)))
    _events.append((kind, payload))
    if kind not in _seen_event_kinds:
        _seen_event_kinds.add(kind)
        print(f"INFERNUX_WEB_INPUT_READY kind={kind}")


def infernux_web_runtime_diagnostic(probe: int, argument: int) -> float:
    """Return one numeric, read-only runtime probe for browser acceptance."""

    from infernux.input import Input

    if probe == 0:
        return float(Input.get_key(int(argument)))
    if probe == 5:
        return float(Input.touch_count)
    if 6 <= probe <= 10:
        touch = Input.get_touch(int(argument))
        if probe == 6:
            return float(touch.finger_id)
        if probe == 7:
            return float(touch.normalized_position[0])
        if probe == 8:
            return float(touch.normalized_position[1])
        if probe == 9:
            return float(touch.is_primary)
        phase_codes = {
            "began": 0,
            "moved": 1,
            "stationary": 2,
            "ended": 3,
            "canceled": 4,
        }
        return float(phase_codes[touch.phase.value])
    if _player_session is None:
        return float("nan")
    scheduler = _player_session.execution_scheduler
    if probe == 1:
        return float(len(scheduler.phase_plan("fixed_update")))
    if probe == 2:
        return float(len(scheduler.phase_plan("update")))
    counters = scheduler.profiler_snapshot()
    if probe == 3:
        return float(counters.get("native_phase_dispatches", 0))
    if probe == 4:
        return float(counters.get("phase_errors", 0))
    if probe == 11:
        return float(len(scheduler.phase_plan("physics_pre_step")))
    if probe == 12:
        return float(counters.get("native_fixed_callbacks", 0))
    if probe in (13, 14):
        from infernux.compute import statistics

        compute = statistics()
        if probe == 13:
            return float(compute.cpu_submit_ms)
        return float(compute.dispatch_count)
    return float("nan")


def infernux_web_drain_input() -> tuple[tuple[str, dict[str, Any]], ...]:
    """Return and clear pending events without exposing the mutable queue."""

    events = tuple(_events)
    _events.clear()
    return events


class _WebScreenUIList:
    Camera = 0
    Overlay = 1
    World = 2


class _WebScreenUIRenderer:
    """Python protocol adapter for the engine-owned WebGPU UI consumer."""

    def __init__(self) -> None:
        import _InfernuxWebHost as host

        self._host = host

    def begin_frame(self, width: int, height: int) -> None:
        self._host.screen_ui_begin_frame(width, height)

    def add_filled_rect(
        self, ui_list: int, min_x: float, min_y: float, max_x: float, max_y: float,
        r: float = 1.0, g: float = 1.0, b: float = 1.0, a: float = 1.0, rounding: float = 0.0,
        rotation: float = 0.0, mirror_h: bool = False, mirror_v: bool = False,
    ) -> None:
        self._host.screen_ui_add_filled_rect(
            ui_list, min_x, min_y, max_x, max_y, r, g, b, a, rounding, rotation, mirror_h, mirror_v,
        )

    def set_material_binding(
        self, ui_list: int, guid: str, generation: int, pipeline_key: str,
        color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        alpha_clip_enabled: bool = False, alpha_clip_threshold: float = 0.0,
    ) -> None:
        self._host.screen_ui_set_material_binding(
            ui_list, guid, generation, pipeline_key, color,
            alpha_clip_enabled, alpha_clip_threshold,
        )

    def begin_world_object(
        self, game_object: Any, pivot_x: float, pivot_y: float,
        always_on_top: bool, billboard: bool, constant_screen_size: bool,
        ignored_occluder_id: int = 0,
    ) -> None:
        from infernux.ui.inx_ui_screen_component import _world_ui_pose_matrix

        self._host.screen_ui_begin_world_element(
            tuple(_world_ui_pose_matrix(game_object.transform)),
            pivot_x, pivot_y, int(game_object.layer), always_on_top,
            billboard, constant_screen_size, ignored_occluder_id,
        )

    def end_world_element(self) -> None:
        self._host.screen_ui_end_world_element()

    def push_clip_rect(self, *arguments: Any) -> None:
        self._host.screen_ui_push_clip_rect(*arguments)

    def pop_clip_rect(self, *arguments: Any) -> None:
        self._host.screen_ui_pop_clip_rect(*arguments)

    def add_image(self, *arguments: Any) -> None:
        self._host.screen_ui_add_image(*arguments)

    def add_text(self, *arguments: Any) -> None:
        self._host.screen_ui_add_text(*arguments)

    def add_text_geometry(self, ui_list, min_x, min_y, max_x, max_y, geometry,
                          r=1.0, g=1.0, b=1.0, a=1.0, align_x=0.0, align_y=0.0,
                          scale=1.0, rotation=0.0, mirror_h=False, mirror_v=False, clip=False, opacity=1.0):
        self._host.screen_ui_add_text_geometry(
            ui_list, min_x, min_y, max_x, max_y, geometry, r, g, b, a,
            align_x, align_y, scale, rotation, mirror_h, mirror_v, clip, opacity,
        )

    def measure_text(self, *arguments: Any) -> tuple[float, float]:
        measured = self._host.screen_ui_measure_text(*arguments)
        return float(measured[0]), float(measured[1])


class _WebScreenUITextureCache:
    """GUID-resolved bridge from runtime UI assets to WebGPU texture handles."""

    def __init__(self) -> None:
        import _InfernuxWebHost as host

        self._host = host
        self._textures: dict[str, int] = {}
        self._pending: set[str] = set()
        self._checked: set[str] = set()

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    @property
    def guids(self) -> tuple[str, ...]:
        return tuple(self._textures)

    def get(self, source: Any) -> int:
        guid = str(getattr(source, "guid", source) or "").strip()
        if not guid:
            return 0
        if guid not in self._checked:
            self._checked.add(guid)
            resolved = int(self._host.screen_ui_resolve_texture(guid))
            if resolved == 0:
                self._pending.add(guid)
            self._textures[guid] = max(0, resolved)
        return self._textures[guid]

    def begin_capture(self) -> None:
        self._textures.clear()
        self._checked.clear()
        self._pending.clear()


class _WebUICommands:
    def __init__(self):
        from infernux.ui.ui_render_dispatch import _UICommandDependencies

        self.dependencies = _UICommandDependencies()
        self.signature = None
        self.commands = None
        self.textures = ()


class _WebRuntimeUISubmission:
    """Collect the Web draw commands inside the shared World/view callback."""

    def __init__(self):
        from infernux.ui.ui_command_packets import UIFrameViewCache

        self._views = UIFrameViewCache(_WebUICommands)
        self._submitted = None

    def retire_world(self, world):
        self._views.retire_world(world)

    def collect_presentation_pose_objects(self):
        from infernux.engine.runtime_screen_ui import RuntimeScreenUISubmission

        return RuntimeScreenUISubmission.collect_presentation_pose_objects()

    def submit(self, *, world_id, target_size, camera_size, world_only=False, include_world=True,
               capture_key=None, completed_view=None, **_capture):
        from infernux.engine.runtime_screen_ui import RuntimeScreenUISubmission, _collect_world_ui_elements
        from infernux.ui.ui_canvas_utils import collect_sorted_runtime_canvases
        from infernux.ui.enums import RenderMode
        from infernux.ui.ui_canvas_utils import runtime_ui_scenes
        from infernux.ui.ui_render_dispatch import _can_retain_runtime_commands, _runtime_ui_signature

        if int(_player_scene_manager._current_runtime_world_id) != int(world_id):
            raise RuntimeError("UI capture is outside its owning World execution scope")
        scenes = runtime_ui_scenes(_player_scene_manager)
        worlds = _collect_world_ui_elements(*scenes) if include_world else ()
        canvases = () if world_only else collect_sorted_runtime_canvases(*scenes)
        renderer = _screen_ui_renderer
        texture_cache = _screen_ui_texture_cache
        texture_cache.begin_capture()
        entry = None
        if capture_key is not None:
            world, epoch, frame, _, camera = capture_key
            entry = self._views.get(world, epoch, frame, camera)
        elif completed_view is not None:
            view = completed_view
            entry = self._views.get(world_id, view.simulation_epoch, view.world_frame, view.camera_id)
        self._submitted = None
        if entry is not None:
            for guid in entry.textures:
                texture_cache.get(guid)

        def signature():
            return camera_size, _runtime_ui_signature(
                None, canvases, *target_size, renderer._host.screen_ui_texture_revision(), worlds,
                None, scenes, entry.dependencies,
            )

        if entry is not None and entry.commands is not None and entry.signature == signature():
            self._submitted = entry
            return

        # Only the textures selected by the new recording can delay its publication.
        texture_cache.begin_capture()
        RuntimeScreenUISubmission.prepare_text_layouts(worlds, (), renderer, *target_size)
        for canvas in canvases:
            extent = RuntimeScreenUISubmission._canvas_size(canvas, target_size, camera_size)
            RuntimeScreenUISubmission.prepare_text_layouts((), (canvas,), renderer, *extent)
        renderer.begin_frame(*target_size)
        for element in worlds:
            RuntimeScreenUISubmission._submit_world_element(element, renderer, texture_cache.get, _WebScreenUIList)
        for canvas in canvases:
            extent = RuntimeScreenUISubmission._canvas_size(canvas, target_size, camera_size)
            RuntimeScreenUISubmission._submit_canvas(
                canvas, renderer, texture_cache.get, *extent, _WebScreenUIList, RenderMode,
            )
        if entry is not None:
            entry.commands = None
            entry.textures = ()
            entry.signature = signature()
            if all(_can_retain_runtime_commands(element) for element in entry.dependencies.elements):
                entry.textures = texture_cache.guids
                self._submitted = entry

    def capture_completed(self, context) -> bool:
        if context._has_screen_ui_snapshot:
            return True
        entry, self._submitted = self._submitted, None
        if _screen_ui_texture_cache.has_pending:
            return False
        retained = entry.commands if entry is not None else None
        commands = _screen_ui_renderer._host.screen_ui_capture_completed(context, retained)
        if entry is not None:
            entry.commands = commands
        return commands is not None


def _process_screen_ui_events(delta_time: float) -> None:
    """Dispatch one browser pointer snapshot through Player UI and scene input."""

    global _input_scene_token
    if (
        _player_scene_manager is None
        or _screen_ui_event_processor is None
        or _mouse_event_dispatcher is None
    ):
        return

    from infernux.engine.runtime_screen_ui import (
        collect_runtime_ui_input_surfaces, map_runtime_ui_pointer,
        map_runtime_ui_pointers,
    )
    from infernux.input import Input, TouchPhase
    from infernux.ui.ui_event_data import PointerType
    from infernux.ui.ui_event_system import UIPointerFrame, _mouse_pointer_frames
    from infernux.ui.ui_canvas_utils import runtime_ui_scenes

    scene = _player_scene_manager.get_active_scene()
    scene_token = (
        int(scene.world_id), int(scene.temporal_discontinuity_revision)
    ) if scene is not None else None
    if scene_token != _input_scene_token:
        _screen_ui_event_processor.discard()
        _mouse_event_dispatcher.discard()
        _input_scene_token = scene_token
    surfaces = collect_runtime_ui_input_surfaces(*runtime_ui_scenes(_player_scene_manager))
    pick_scene = _mouse_event_dispatcher.needs_scene_hit()
    if not surfaces:
        _screen_ui_event_processor.reset()
        if not pick_scene:
            _mouse_event_dispatcher.discard()
            return

    camera = scene.effective_game_camera if scene is not None else None
    mouse_frame = Input.get_game_mouse_frame_state(0)
    mouse_x, mouse_y, scroll_x, scroll_y, held, down, up = mouse_frame
    mapped = map_runtime_ui_pointer(
        surfaces, camera, mouse_x, mouse_y, _screen_width, _screen_height,
        include_scene_hit=pick_scene,
    )
    mouse_positions, scene_hit = mapped if pick_scene else (mapped, None)

    pointers = _mouse_pointer_frames(
        mouse_positions,
        ((held, down, up), Input.get_game_mouse_frame_state(1)[4:],
         Input.get_game_mouse_frame_state(2)[4:]),
        (float(scroll_x), float(scroll_y)),
    )
    touches = tuple(Input.touches)
    touch_points = tuple(
        (
            float(touch.normalized_position[0]) * _screen_width,
            (1.0 - float(touch.normalized_position[1])) * _screen_height,
        )
        for touch in touches
    )
    touch_positions = map_runtime_ui_pointers(
        surfaces, camera, touch_points, _screen_width, _screen_height
    )
    for touch, release_positions in zip(touches, touch_positions):
        normalized_x, normalized_y = touch.normalized_position
        same_frame_terminal = touch.began_this_frame and touch.phase in (
            TouchPhase.ENDED, TouchPhase.CANCELED
        )
        press_positions = ()
        if same_frame_terminal:
            begin_x, begin_y = touch.begin_normalized_position
            press_positions = map_runtime_ui_pointers(
                surfaces,
                camera,
                ((float(begin_x) * _screen_width,
                  (1.0 - float(begin_y)) * _screen_height),),
                _screen_width,
                _screen_height,
            )[0]
        pointers.append(
            UIPointerFrame(
                pointer_id=int(touch.finger_id),
                pointer_type=PointerType.Touch,
                canvas_positions=release_positions,
                down=touch.phase is TouchPhase.BEGAN or same_frame_terminal,
                up=touch.phase in (TouchPhase.ENDED, TouchPhase.CANCELED),
                held=touch.phase in (
                    TouchPhase.BEGAN, TouchPhase.MOVED, TouchPhase.STATIONARY
                ),
                canceled=touch.phase is TouchPhase.CANCELED,
                press_canvas_positions=press_positions,
            )
        )

    _screen_ui_event_processor.process_pointers(
        surfaces, pointers, max(0.0, min(float(delta_time), 0.25))
    )
    if pick_scene:
        _mouse_event_dispatcher.process(
            camera,
            (mouse_x, mouse_y),
            (float(_screen_width), float(_screen_height)),
            hit=scene_hit,
            button_state=(held, down, up),
        )
    else:
        _mouse_event_dispatcher.discard()


def _complete_pending_audio_activation() -> None:
    """Finish a browser gesture that arrived before scene/session readiness."""

    global _pending_audio_activation
    if not _pending_audio_activation or _player_session is None or not _player_session.is_playing:
        return
    _pending_audio_activation = False
    print("INFERNUX_WEB_AUDIO_USER_ACTIVATED_DEFERRED")


def infernux_web_tick(delta_time: float, game_ready: bool) -> bool | None:
    """Service the Python Player on the engine clock."""

    global _frame_count, _web_splash, _web_activation_requested
    if _player_session is None:
        return False
    if _player_host._runtime_is_closing():
        from infernux.application import Application

        exit_code = Application._requested_exit_code()
        _player_host.shutdown(before_resource_release=(
            _player_plugin_manager.shutdown if _player_plugin_manager is not None else None
        ))
        if _web_splash is not None:
            _web_splash.close()
            _web_splash = None
        print(f"INFERNUX_WEB_PLAYER_STOPPED exit_code={exit_code}")
        return None
    _player_host.prepare_frame(float(delta_time))
    if _web_splash is not None and not _web_splash.update(
        max(0.0, min(float(delta_time), 0.25)), _screen_width, _screen_height, game_ready
    ):
        _web_splash.close()
        _web_splash = None
        print("INFERNUX_WEB_SPLASH_COMPLETE")
    if (not _web_activation_requested and _player_session.startup_ready
            and (_web_splash is None or _web_splash.allows_activation)):
        _activate_web_player_session()
        _web_activation_requested = True
    if not _player_session.is_playing:
        return _web_splash is not None
    _complete_pending_audio_activation()
    # UI listeners may replace scenes. Dispatch after hit-test traversal and
    # before collecting the next render submission, matching desktop ownership.
    from infernux.engine.runtime_event_queue import drain

    drain()
    _frame_count += 1
    if _frame_count == 1:
        print("INFERNUX_WEB_STARTUP_WARMUP_READY")
        print("INFERNUX_WEB_RUNTIME_ACTIVE")
    return _web_splash is not None


print("INFERNUX_WEB_PYTHON_READY version=3.13 runtime_stage=scene-prepared")
