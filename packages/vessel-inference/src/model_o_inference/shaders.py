"""Load ModelO's generated patch-input kernel with its compile constants."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from vessel_rays.shaders import Shader, ShaderTarget, load_shader

from .constants import SHADER_CONSTANTS


@cache
def patch_shader(target: ShaderTarget = "wgsl") -> Shader:
    """Return the verified kernel that builds ModelO's seven ONNX inputs."""
    return load_shader(Path(__file__).with_name("webgpu"), "patch_inputs", target, SHADER_CONSTANTS)
