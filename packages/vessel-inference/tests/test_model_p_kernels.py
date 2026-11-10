"""ModelP kernel contracts: reflected buffers, config records and dispatch budgets."""

from __future__ import annotations

import pytest
from model_p_inference.constants import (
    CHUNK_OUTPUTS,
    CONTEXT_INPUT,
    CONTEXT_ORIGIN,
    DECODER_INPUTS,
    MAX_WORKGROUPS,
)
from model_p_inference.kernels import stride_invocations
from model_p_inference.shaders import context_shader, merge_shader
from ray_patch_inference.shader_contract import scalar_config_dtype


@pytest.mark.parametrize("target", ["wgsl", "cuda"])
def test_reflected_buffers_and_config_records(target):
    context, merge = context_shader(target), merge_shader(target)
    assert {p["name"] for p in context.metadata["parameters"]} == {
        "config",
        "volume_zyx",
        CONTEXT_INPUT,
        CONTEXT_ORIGIN,
    }
    assert {p["name"] for p in merge.metadata["parameters"]} == {
        "config",
        *CHUNK_OUTPUTS,
        *DECODER_INPUTS,
    }
    assert scalar_config_dtype(context).names == (
        "depth",
        "height",
        "width",
        "lowerZ",
        "lowerY",
        "lowerX",
        "contextDepth",
        "contextHeight",
        "contextWidth",
        "cornerZ",
        "cornerY",
        "cornerX",
        "invocations",
    )
    assert scalar_config_dtype(merge).names == ("features", "voxels", "firstChunk", "invocations")
    assert context.workgroup_size == merge.workgroup_size == 64
    assert context.metadata["build"]["include_sha256"].keys() == {"rays.slang"}
    assert merge.metadata["build"]["include_sha256"] == {}


def test_grid_stride_invocations_respect_the_workgroup_budget():
    shader = merge_shader()
    assert stride_invocations(shader, 1, MAX_WORKGROUPS) == 64
    assert stride_invocations(shader, 65, MAX_WORKGROUPS) == 128
    assert stride_invocations(shader, 48**3 * 16, MAX_WORKGROUPS) == 48**3 * 16
    assert stride_invocations(shader, 208**3, MAX_WORKGROUPS) == MAX_WORKGROUPS * 64
    assert stride_invocations(shader, 1000, 2) == 128
