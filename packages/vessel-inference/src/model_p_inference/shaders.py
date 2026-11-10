"""Load ModelP's generated context-crop and merge kernels with their compile constants."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from vessel_rays.shaders import Shader, ShaderTarget, load_shader

from .constants import SHADER_CONSTANTS

_SOURCES = Path(__file__).with_name("webgpu")


@cache
def context_shader(target: ShaderTarget = "wgsl") -> Shader:
    """Return the verified kernel implementing ``context.crop_context`` on the resident CT."""
    return load_shader(_SOURCES, "context_crop", target, SHADER_CONSTANTS)


@cache
def merge_shader(target: ShaderTarget = "wgsl") -> Shader:
    """Return the verified kernel implementing ``accumulation.merge_partials``."""
    return load_shader(_SOURCES, "merge_partials", target, SHADER_CONSTANTS)
