"""Load generated Slang kernels without a runtime compiler dependency.

Each kernel directory holds ``<name>.slang`` and the compiler output in
``generated/``. ``tools/packaging/compile_shaders.py`` records the digests and
compile constants that ``load_shader`` verifies.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Final, Literal

from .geometry import FIXED_POINT_SCALE

type ShaderTarget = Literal["wgsl", "cuda"]

# Shared sources that kernels include, and vessel_rays' own kernels.
_SOURCES = Path(__file__).with_name("webgpu")
# Invocations per one-dimensional workgroup of every generated kernel.
WORKGROUP_SIZE: Final[int] = 64
RAW_PROFILE_CONSTANTS: Final[dict[str, int]] = {
    "FIXED_POINT_SCALE": FIXED_POINT_SCALE,
    "WORKGROUP_SIZE": WORKGROUP_SIZE,
}


@dataclass(frozen=True)
class Shader:
    """One generated compute entry point, its reflection and its CUDA headers."""

    name: str
    code: str
    metadata: dict[str, Any]
    headers: dict[str, bytes] = field(default_factory=dict)

    @property
    def entry_point(self) -> str:
        return self.metadata["entryPoints"][0]["name"]

    @property
    def workgroup_size(self) -> int:
        size, y, z = self.metadata["entryPoints"][0]["threadGroupSize"]
        if y != 1 or z != 1:
            raise ValueError("Dispatch requires a one-dimensional workgroup")
        return size

    def workgroups(self, elements: int) -> int:
        return (elements + self.workgroup_size - 1) // self.workgroup_size

    def bindings[Buffer](self, buffers: Mapping[str, Buffer]) -> dict[int, Buffer]:
        """Map named buffers to reflected group-zero storage binding indices."""
        parameters = self.metadata["parameters"]
        if set(buffers) != {p["name"] for p in parameters}:
            raise ValueError("Shader resources do not match supplied buffers")
        bindings = {}
        for parameter in parameters:
            binding = parameter["binding"]
            resource = parameter["type"]
            if (
                binding["kind"] != "descriptorTableSlot"
                or binding.get("space", 0) != 0
                or resource["kind"] != "resource"
                or resource["baseShape"] != "structuredBuffer"
            ):
                raise ValueError("Only group-zero structured storage buffers are supported")
            if binding["index"] in bindings:
                raise ValueError("Duplicate shader binding")
            bindings[binding["index"]] = buffers[parameter["name"]]
        return bindings


def load_shader(
    directory: Path, name: str, target: ShaderTarget, constants: Mapping[str, int]
) -> Shader:
    """Load one generated kernel, rejecting stale sources and changed constants."""
    generated = directory / "generated"
    suffix, reflection = {"wgsl": ("wgsl", ""), "cuda": ("cu", ".cuda")}[target]
    code = (generated / f"{name}.{suffix}").read_bytes()
    metadata = json.loads((generated / f"{name}{reflection}.json").read_text())
    build = metadata["build"]
    _verify(code, build[f"{target}_sha256"], f"generated {name}.{suffix}")
    _verify((directory / f"{name}.slang").read_bytes(), build["source_sha256"], name)
    for include, digest in build["include_sha256"].items():
        _verify((_SOURCES / include).read_bytes(), digest, include)
    headers = {}
    for dependency, digest in build.get("dependencies", {}).items():
        content = (generated / dependency).read_bytes()
        _verify(content, digest, dependency)
        if dependency.endswith(".h"):
            headers[dependency] = content
    if build["constants"] != dict(constants):
        raise ValueError(f"Generated {name} was compiled with different constants")
    if len(metadata["entryPoints"]) != 1 or metadata["entryPoints"][0]["stage"] != "compute":
        raise ValueError("Expected one compute entry point")
    return Shader(name, code.decode(), metadata, headers)


@cache
def raw_profile_shader(target: ShaderTarget) -> Shader:
    """Return the kernel implementing ``CpuRawProfileSampler``'s raw profile contract."""
    return load_shader(_SOURCES, "raw_profiles", target, RAW_PROFILE_CONSTANTS)


def _verify(content: bytes, digest: str, label: str) -> None:
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Shader digest mismatch: {label}")
