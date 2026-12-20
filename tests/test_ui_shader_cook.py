"""Web UI shaders cook through Slang WGSL from the sealed GUID closure, independent of authoring roots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from infernux.engine.build.shader_programs import stage_scene_shader_programs
from infernux.lib import _Infernux as native
from infernux.resources import resources_path


@pytest.fixture(scope="module", autouse=True)
def shader_host(tmp_path_factory):
    from infernux.lib import Infernux, LogLevel, RuntimeMode, lib_dir

    host = Infernux(lib_dir, RuntimeMode.Headless)
    host.set_log_level(LogLevel.Warn)
    host.init_headless(str(tmp_path_factory.mktemp("ui_shader_host")), resources_path)
    try:
        yield host
    finally:
        host.exit()


def _ui_shader_source(shader_id: str, domain: str = "screen_ui", *, broken: bool = False) -> str:
    context = "WorldUIContext" if domain == "world_ui" else "UIContext"
    body = "shader.vec4(1.0, 2.0, 3.0, 4.0, 5.0)" if broken else "ctx.texture_color * ctx.color * ctx.material_color"
    return (
        "import infernux.shader as shader\n\n"
        f"class ScreenShader(shader.{domain}):\n"
        f"    shader_id = {shader_id!r}\n"
        "    tint = shader.material.color()\n"
        f"    def main(self, ctx: shader.{context}) -> shader.vec4:\n"
        f"        return {body} * self.tint\n"
    )


def _meta_entry(guid: str, authored_path: str, resource_type: str, shader_id: str = "") -> dict:
    meta = {
        "guid": {"type": "string", "value": guid},
        "file_path": {"type": "string", "value": authored_path},
        "resource_type": {"type": "enum infernux::ResourceType", "value": resource_type},
    }
    if shader_id:
        meta["shader_id"] = {"type": "string", "value": shader_id}
    return {"metadata": meta}


def _builtin_shader_records() -> tuple[list[dict], dict[str, dict]]:
    import hashlib
    from infernux._compiler.shader_info import read_shader_info

    res_root = Path(resources_path)
    records: list[dict] = []
    source_entries: dict[str, dict] = {}
    for shader_file in sorted((res_root / "shaders").rglob("*.py")):
        rel = shader_file.relative_to(res_root).as_posix()
        guid = hashlib.md5(rel.encode("utf-8")).hexdigest()
        runtime_path = f"infernux/resources/{rel}"
        artifact_id = f"builtin:{guid}"
        shader_id = ""
        if rel.endswith((".frag.py", ".vert.py")):
            info = read_shader_info(shader_file.read_text(encoding="utf-8-sig"), str(shader_file))
            shader_id = str(info.get("shader_id") or "")
        records.append({
            "guid": guid,
            "runtime_path": runtime_path,
            "primary_runtime_artifact_id": artifact_id,
            "runtime_artifact_ids": [artifact_id],
            "runtime_artifacts": [{
                "runtime_artifact_id": artifact_id,
                "runtime_path": runtime_path,
                "package": "Runtime.inxrt",
            }],
            "dependencies": [],
            "metadata": _meta_entry(guid, runtime_path, "Shader", shader_id),
        })
        source_entries[guid] = {"guid": guid, "path": str(shader_file), "dependencies": []}
    return records, source_entries


def _stage_sealed_ui_content(
    tmp_path: Path,
    shader_root: str,
    material_root: str,
    *,
    domain: str = "screen_ui",
    missing_shader_id: bool = False,
    broken_shader: bool = False,
) -> tuple[Path, Path, dict[str, dict], str]:
    data = tmp_path / "staged" / "Game_Data"
    (data / "Library").mkdir(parents=True)

    shader_guid = "a" * 32
    mat_guid = "c" * 32
    scene_guid = "e" * 32

    shader_rel = f"{shader_root}/Screen.frag.py"
    shader_blob_rel = f"Library/Artifacts/Blob/{shader_rel}"
    shader_file = data / shader_blob_rel
    shader_file.parent.mkdir(parents=True, exist_ok=True)
    shader_file.write_text(
        _ui_shader_source("ui/screen_test", domain=domain, broken=broken_shader),
        encoding="utf-8",
    )

    mat_rel = f"{material_root}/Screen.mat"
    mat_doc_rel = f"Library/Artifacts/Document/{mat_guid}.inxdoc"
    mat_file = data / mat_doc_rel
    mat_file.parent.mkdir(parents=True, exist_ok=True)
    frag_ref = {"guid": "", "shader_id": "ui/missing"} if missing_shader_id else {"guid": shader_guid, "shader_id": "ui/screen_test"}
    mat_file.write_bytes(
        native._encode_asset_document({
            "shaders": {
                "vertex": {"guid": "", "shader_id": ""},
                "fragment": frag_ref,
            }
        })
    )

    scene_rel = "Assets/Scenes/Main.scene"
    scene_doc_rel = f"Library/Artifacts/Document/{scene_guid}.inxdoc"
    scene_file = data / scene_doc_rel
    scene_file.write_bytes(
        native._encode_asset_document({
            "environment": {},
            "objects": [{
                "name": "Canvas",
                "components": [{
                    "type_id": "UICanvas",
                    "data": {"material": {"guid": mat_guid, "asset_type": "Material"}},
                }],
                "children": [],
            }],
        })
    )

    records, source_entries = _builtin_shader_records()
    custom_specs = (
        (shader_guid, shader_rel, shader_blob_rel, "Shader", "ui/screen_test", []),
        (mat_guid, mat_rel, mat_doc_rel, "Material", "", [shader_guid] if not missing_shader_id else []),
        (scene_guid, scene_rel, scene_doc_rel, "DefaultText", "", [mat_guid]),
    )
    for guid, authored_path, artifact_path, res_type, shader_id, deps in custom_specs:
        artifact_id = f"artifact:{guid}"
        records.append({
            "guid": guid,
            "runtime_path": authored_path,
            "primary_runtime_artifact_id": artifact_id,
            "runtime_artifact_ids": [artifact_id],
            "runtime_artifacts": [{
                "runtime_artifact_id": artifact_id,
                "runtime_path": artifact_path,
                "package": "Content.inxpkg",
            }],
            "dependencies": deps,
            "metadata": _meta_entry(guid, "Z:/obsolete/absolute/authoring/path", res_type, shader_id),
        })
        source_entries[guid] = {"guid": guid, "path": authored_path, "dependencies": deps}

    catalog_path = data / "Library" / "RuntimeAssetRecords.json"
    catalog_path.write_text(
        json.dumps({"$schema": "infernux.runtime_asset_records", "entries": records}),
        encoding="utf-8",
    )
    return data, catalog_path, source_entries, scene_guid


@pytest.mark.parametrize(
    ("shader_root", "material_root"),
    [
        ("Assets/UI", "Assets/UI"),
        ("Packages/team/ui/runtime", "Packages/team/ui/runtime"),
        ("Packages/team/ui/runtime", "Assets/UI"),
    ],
)
@pytest.mark.parametrize("domain", ["screen_ui", "world_ui"])
def test_ui_shader_cook_uses_only_sealed_guid_closure(tmp_path: Path, shader_root: str, material_root: str, domain: str) -> None:
    data, catalog_path, source_entries, scene_guid = _stage_sealed_ui_content(
        tmp_path, shader_root, material_root, domain=domain
    )
    for root in ("Assets", "Packages/disabled/runtime"):
        broken_dir = tmp_path / root
        broken_dir.mkdir(parents=True, exist_ok=True)
        (broken_dir / "Broken.mat").write_text("invalid material", encoding="utf-8")
        (broken_dir / "Broken.frag.py").write_text("syntax ((( error", encoding="utf-8")

    relocated = tmp_path / "中文 空格 & moved player"
    data.parent.rename(relocated)
    data = relocated / "Game_Data"
    catalog_path = data / "Library" / "RuntimeAssetRecords.json"
    build_cache = tmp_path / "build_cache"
    build_cache.mkdir()

    stage_scene_shader_programs(
        data,
        catalog_path,
        source_entries,
        (scene_guid,),
        resources_path,
        build_cache,
        True,
    )
    packaged_programs = list((data / "Library").rglob("*"))
    assert any(path.is_file() and path.name != "RuntimeAssetRecords.json" for path in packaged_programs)


def test_ui_shader_cook_rejects_missing_or_invalid_shader_contract(tmp_path: Path) -> None:
    data, catalog_path, source_entries, scene_guid = _stage_sealed_ui_content(
        tmp_path, "Assets/UI", "Assets/UI", missing_shader_id=True
    )
    with pytest.raises(ValueError, match="missing or ambiguous"):
        stage_scene_shader_programs(
            data, catalog_path, source_entries, (scene_guid,), resources_path, tmp_path / "cache1", True
        )

    bad_root = tmp_path / "broken_case"
    data2, catalog2, entries2, scene2 = _stage_sealed_ui_content(
        bad_root, "Assets/UI", "Assets/UI", broken_shader=True
    )
    with pytest.raises(native.ShaderCompilationError):
        stage_scene_shader_programs(
            data2, catalog2, entries2, (scene2,), resources_path, tmp_path / "cache2", True
        )
