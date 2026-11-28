"""Generated Slang kernels load without a compiler and reject stale resources."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
from vessel_rays import shaders
from vessel_rays.shaders import RAW_PROFILE_CONSTANTS, Shader, load_shader, raw_profile_shader


def test_reflection_binds_by_name_independently_of_mapping_order():
    shader = raw_profile_shader("wgsl")
    names = [p["name"] for p in shader.metadata["parameters"]]
    buffers = {name: object() for name in reversed(names)}
    bindings = shader.bindings(buffers)
    for parameter in shader.metadata["parameters"]:
        assert bindings[parameter["binding"]["index"]] is buffers[parameter["name"]]
    with pytest.raises(ValueError, match="resources"):
        shader.bindings({name: buffers[name] for name in names[1:]})


@pytest.mark.parametrize("change", ["group", "duplicate", "resource"])
def test_unsupported_reflection_fails_before_gpu_submission(change):
    metadata = copy.deepcopy(raw_profile_shader("wgsl").metadata)
    if change == "group":
        metadata["parameters"][0]["binding"]["space"] = 1
    elif change == "duplicate":
        metadata["parameters"][0]["binding"]["index"] = 1
    else:
        metadata["parameters"][0]["type"]["baseShape"] = "texture2D"
    with pytest.raises(ValueError):
        Shader("changed", "", metadata).bindings(
            {p["name"]: object() for p in metadata["parameters"]}
        )


@pytest.mark.parametrize("target", ["wgsl", "cuda"])
def test_raw_profile_kernel_reflects_packed_scalar_records(target):
    shader = raw_profile_shader(target)
    parameters = {p["name"]: p for p in shader.metadata["parameters"]}
    assert set(parameters) == {
        "config",
        "volume_zyx",
        "lattice",
        "hu",
        "voxel_indices",
        "valid_lengths",
    }
    for name, fields in (
        ("config", ["depth", "height", "width", "rayCount", "samples"]),
        ("lattice", ["originZ", "originY", "originX", "stepZ", "stepY", "stepX"]),
    ):
        reflected = parameters[name]["type"]["resultType"]["fields"]
        assert [f["name"] for f in reflected] == fields
        assert [f["binding"]["offset"] for f in reflected] == list(range(0, 4 * len(fields), 4))
    assert shader.workgroups(65) == 2
    assert set(shader.headers) == ({"slang-cuda-prelude.h"} if target == "cuda" else set())


@pytest.mark.parametrize("change", ["generated", "source", "include", "constants"])
def test_resource_drift_is_rejected_without_a_runtime_compiler(monkeypatch, tmp_path: Path, change):
    root = tmp_path / "webgpu"
    shutil.copytree(shaders._SOURCES, root)
    monkeypatch.setattr(shaders, "_SOURCES", root)
    constants = dict(RAW_PROFILE_CONSTANTS)
    if change == "constants":
        constants["WORKGROUP_SIZE"] *= 2
    else:
        path = (
            root
            / {
                "generated": "generated/raw_profiles.wgsl",
                "source": "raw_profiles.slang",
                "include": "rays.slang",
            }[change]
        )
        path.write_text(path.read_text() + "\n// changed\n")
    with pytest.raises(ValueError, match="digest mismatch|different constants"):
        load_shader(root, "raw_profiles", "wgsl", constants)
