"""ModelP kernel contracts: reflected buffers, config records and dispatch budgets."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from model_p_inference.constants import (
    ATLAS,
    CHUNK_OUTPUTS,
    CONTEXT_FEATURES,
    CONTEXT_INPUT,
    DECODER_INPUTS,
    MAX_WORKGROUPS,
    TILE_SLOTS,
)
from model_p_inference.kernels import (
    ContextCropKernel,
    ContextSampleKernel,
    MergeKernel,
    stride_invocations,
)
from model_p_inference.shaders import context_shader, merge_shader, sample_shader, store_shader
from model_p_inference.tiles import TileLayout, grid_strides
from ray_patch_inference.shader_contract import scalar_config_dtype
from vessel_rays.gpu_sampling import GpuDevice


@pytest.mark.parametrize("target", ["wgsl", "cuda"])
def test_reflected_buffers_and_config_records(target):
    shaders = {
        "context": context_shader(target),
        "store": store_shader(target),
        "sample": sample_shader(target),
        "merge": merge_shader(target),
    }
    buffers = {
        "context": {"volume_zyx", CONTEXT_INPUT},
        "store": {"level", "atlas"},
        "sample": {"ray_geometry", "ray_mask", TILE_SLOTS, *ATLAS, CONTEXT_FEATURES},
        "merge": {*CHUNK_OUTPUTS, *DECODER_INPUTS},
    }
    fields = {
        "context": "depth height width lowerZ lowerY lowerX "
        "contextDepth contextHeight contextWidth invocations",
        "store": "channels levelDepth levelHeight levelWidth coreDepth coreHeight coreWidth "
        "offsetZ offsetY offsetX slot invocations",
        "sample": "rayStart rayCount regionZ regionY regionX tilesZ tilesY tilesX tileCore "
        "channels stride1Z stride1Y stride1X stride2Z stride2Y stride2X invocations",
        "merge": "features voxels firstChunk invocations",
    }
    includes = {
        "context": {"ray_lattice.slang", "rays.slang"},
        "store": set(),
        "sample": {"ray_lattice.slang"},
        "merge": set(),
    }
    for name, shader in shaders.items():
        assert {p["name"] for p in shader.metadata["parameters"]} == {"config", *buffers[name]}
        assert scalar_config_dtype(shader).names == tuple(fields[name].split())
        assert shader.metadata["build"]["include_sha256"].keys() == includes[name]
        assert shader.workgroup_size == 64
    parameters = {p["name"]: p for p in shaders["sample"].metadata["parameters"]}
    geometry = parameters["ray_geometry"]["type"]["resultType"]["fields"]
    assert [f["binding"]["offset"] for f in geometry] == list(range(0, 28, 4))


def test_grid_stride_invocations_respect_the_workgroup_budget():
    shader = merge_shader("wgsl")
    assert stride_invocations(shader, 1, MAX_WORKGROUPS) == 64
    assert stride_invocations(shader, 65, MAX_WORKGROUPS) == 128
    assert stride_invocations(shader, 48**3 * 16, MAX_WORKGROUPS) == 48**3 * 16
    assert stride_invocations(shader, 208**3, MAX_WORKGROUPS) == MAX_WORKGROUPS * 64
    assert stride_invocations(shader, 1000, 2) == 128


def test_grid_stride_loops_reject_wrapping_indices():
    shader = merge_shader("wgsl")
    invocations = MAX_WORKGROUPS * 64
    assert stride_invocations(shader, 2**32 - invocations, MAX_WORKGROUPS) == invocations
    with pytest.raises(OverflowError, match=r"elements \+ invocations <= 2\*\*32"):
        stride_invocations(shader, 2**32 - invocations + 1, MAX_WORKGROUPS)


# A device without allocation methods: the size check must precede every allocation.
UNALLOCATED = cast(GpuDevice[None], SimpleNamespace(shader_target="wgsl"))


@pytest.mark.parametrize(
    ("volume_shape", "context_shape"),
    [((1024, 1024, 2048), (64, 64, 64)), ((64, 64, 64), (2**31, 1, 1))],
)
def test_context_crop_rejects_unaddressable_sizes_before_allocation(volume_shape, context_shape):
    with pytest.raises(OverflowError, match=r"fewer than 2\*\*31"):
        ContextCropKernel(UNALLOCATED, None, volume_shape, None, context_shape)


def test_sampling_rejects_unaddressable_outputs_before_allocation():
    layout = TileLayout(
        64, 16, grid_strides(((2, 2, 2),) * 2), 8, (0, 0, 0), (1, 1, 1), np.zeros((1, 3), int)
    )
    with pytest.raises(OverflowError, match=r"fewer than 2\*\*32 output values"):
        ContextSampleKernel(UNALLOCATED, {}, layout, 2**32 // (3 * 8 * 120) + 1)


def test_merge_rejects_unaddressable_sizes_before_allocation():
    with pytest.raises(OverflowError, match=r"elements \+ invocations <= 2\*\*32"):
        MergeKernel(UNALLOCATED, {}, 48**3, 2**32 // 48**3 + 1)
