"""Device-generic dispatch of ModelP's ray-chunk, context, atlas and merge kernels.

Each wrapper owns its compiled kernels and config buffers and borrows the caller's
tensors, which ONNX sessions bind. ``dispatch`` queues after earlier device work
and returns the uploaded config records; keep them alive until the device
synchronizes. Grid-stride loops keep every dispatch within ``max_workgroups``.
Constructors reject sizes the shaders' 32-bit indices cannot address before they
allocate anything.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from math import prod
from typing import TYPE_CHECKING

import numpy as np
from ray_patch_inference.constants import PATCH_SIZE, RAY_LENGTH
from ray_patch_inference.shader_contract import (
    config_dtype,
    config_record,
    output_specs,
    scalar_config,
    scalar_config_dtype,
)
from ray_patch_inference.shaders import patch_shader

from .constants import (
    ATLAS,
    CHUNK_OUTPUTS,
    CONTEXT_FEATURES,
    CONTEXT_INPUT,
    DECODER_INPUTS,
    LEVELS,
    MAX_WORKGROUPS,
    TILE_SLOTS,
)
from .shaders import context_shader, merge_shader, sample_shader, store_shader

if TYPE_CHECKING:
    from vessel_rays.gpu_sampling import GpuDevice
    from vessel_rays.shaders import Shader

    from .tiles import TileLayout


_AXES = ("Z", "Y", "X")
_EXTENTS = ("Depth", "Height", "Width")


def _zyx(prefix: str, values: Sequence[int], suffixes: Sequence[str] = _AXES) -> dict[str, int]:
    """Name one ZYX triple's config fields."""
    return {prefix + suffix: int(value) for suffix, value in zip(suffixes, values, strict=True)}


def stride_invocations(shader: Shader, elements: int, max_workgroups: int) -> int:
    """Return the whole-workgroup invocation count of a grid-stride loop over ``elements``.

    A uint32 loop index ends below ``elements + invocations``, which must not wrap.
    """
    invocations = min(shader.workgroups(elements), max_workgroups) * shader.workgroup_size
    if elements + invocations > 2**32:
        raise OverflowError("GPU grid-stride loops require elements + invocations <= 2**32")
    return invocations


class _ConfiguredKernel[Buffer]:
    """A kernel whose ``config`` buffer holds one reflected scalar record."""

    def __init__(
        self, device: GpuDevice[Buffer], shader: Shader, buffers: Mapping[str, Buffer]
    ) -> None:
        self._device = device
        self._dtype = scalar_config_dtype(shader)
        with ExitStack() as resources:
            self._config = device.empty((self._dtype.itemsize,), np.uint8)
            resources.callback(device.release, self._config)
            self._kernel = device.kernel(shader, {**buffers, "config": self._config})
            resources.callback(self._kernel.close)
            self._resources = resources.pop_all()

    def run(self, invocations: int, **values: int) -> np.ndarray:
        """Upload one config record and queue ``invocations`` invocations."""
        record = scalar_config(self._dtype, invocations=invocations, **values)
        self._device.upload(self._config, record)
        self._kernel.dispatch(invocations)
        return record

    def close(self) -> None:
        self._resources.close()


class RayChunkKernel[Buffer]:
    """The shared patch-input kernel over one chunk of a patch's resident ``ray_geometry``.

    Output row ``i`` holds geometry row ``ray_start + i``. The chunk at row 0 also
    writes ``ct_patch``; later chunks leave it untouched.
    """

    def __init__(
        self,
        device: GpuDevice[Buffer],
        buffers: Mapping[str, Buffer],
        volume_shape: Sequence[int],
        rays: int,
    ) -> None:
        self._device = device
        depth, height, width = (int(size) for size in volume_shape)
        self._volume_shape = depth, height, width
        self._rays = rays
        names = ("volume_zyx", "ray_geometry", *(spec.name for spec in output_specs(rays)))
        with ExitStack() as resources:
            self._config = device.empty((config_dtype().itemsize,), np.uint8)
            resources.callback(device.release, self._config)
            storage = {name: buffers[name] for name in names}
            self._kernel = device.kernel(
                patch_shader(device.shader_target), {**storage, "config": self._config}
            )
            resources.callback(self._kernel.close)
            self._resources = resources.pop_all()

    def dispatch(self, center_zyx: np.ndarray, h0: float, ray_start: int) -> np.ndarray:
        """Build the chunk whose first row is geometry row ``ray_start`` for this patch."""
        z, y, x = (int(value) for value in np.asarray(center_zyx) - PATCH_SIZE // 2)
        record = config_record(self._volume_shape, self._rays, h0, (z, y, x), ray_start=ray_start)
        self._device.upload(self._config, record)
        self._kernel.dispatch(self._rays + (0 if ray_start else PATCH_SIZE**3))
        return record

    def close(self) -> None:
        self._resources.close()


class ContextCropKernel[Buffer](_ConfiguredKernel[Buffer]):
    """Crop the resident CT into one tile's ``ct_context`` [1, 1, *shape]."""

    def __init__(
        self,
        device: GpuDevice[Buffer],
        volume: Buffer,
        volume_shape: Sequence[int],
        context: Buffer,
        shape_zyx: Sequence[int],
        *,
        max_workgroups: int = MAX_WORKGROUPS,
    ) -> None:
        # Signed voxel coordinates and the crop loop's index stay below 2**31.
        if max(prod(volume_shape), prod(shape_zyx)) >= 2**31:
            raise OverflowError("GPU context crop requires fewer than 2**31 CT and context voxels")
        shader = context_shader(device.shader_target)
        self._volume_shape = tuple(volume_shape)
        self._shape = tuple(shape_zyx)
        self._invocations = stride_invocations(shader, prod(self._shape), max_workgroups)
        super().__init__(device, shader, {"volume_zyx": volume, CONTEXT_INPUT: context})

    def dispatch(self, lower_zyx: Sequence[int] | np.ndarray) -> np.ndarray:
        """Crop from the source voxel ``lower_zyx``."""
        depth, height, width = self._volume_shape
        context_depth, context_height, context_width = self._shape
        lower_z, lower_y, lower_x = (int(value) for value in lower_zyx)
        return self.run(
            self._invocations,
            depth=depth,
            height=height,
            width=width,
            lowerZ=lower_z,
            lowerY=lower_y,
            lowerX=lower_x,
            contextDepth=context_depth,
            contextHeight=context_height,
            contextWidth=context_width,
        )


class AtlasStoreKernel[Buffer]:
    """Copy the kept cores of one encoded tile's ``LEVELS`` into their ``ATLAS`` slot.

    The layout's ``plan_tiles`` guard keeps every atlas level addressable.
    """

    def __init__(
        self,
        device: GpuDevice[Buffer],
        buffers: Mapping[str, Buffer],
        layout: TileLayout,
        *,
        max_workgroups: int = MAX_WORKGROUPS,
    ) -> None:
        shader = store_shader(device.shader_target)
        self._levels: list[tuple[_ConfiguredKernel[Buffer], int, dict[str, int]]] = []
        with ExitStack() as resources:
            for level, (source, target) in enumerate(zip(LEVELS, ATLAS, strict=True)):
                grid, core = layout.level_shapes[level], layout.core_shapes[level]
                offset = [window.start for window in layout.core_window(level)]
                values = {
                    "channels": layout.channels,
                    **_zyx("level", grid, _EXTENTS),
                    **_zyx("core", core, _EXTENTS),
                    **_zyx("offset", offset),
                }
                invocations = stride_invocations(
                    shader, layout.channels * prod(core), max_workgroups
                )
                kernel = _ConfiguredKernel(
                    device, shader, {"level": buffers[source], "atlas": buffers[target]}
                )
                resources.callback(kernel.close)
                self._levels.append((kernel, invocations, values))
            self._resources = resources.pop_all()

    def dispatch(self, slot: int) -> list[np.ndarray]:
        """Store the session's current level outputs as tile ``slot``."""
        return [
            kernel.run(invocations, slot=slot, **values)
            for kernel, invocations, values in self._levels
        ]

    def close(self) -> None:
        self._resources.close()


class ContextSampleKernel[Buffer](_ConfiguredKernel[Buffer]):
    """Sample the atlas at one ray chunk's samples into ``context_features``.

    ``ray_geometry`` is the patch's packed geometry and ``ray_mask`` the patch
    kernel's mask of the same chunk; ``context_features`` is
    [rays, levels * channels, RAY_LENGTH] float32.
    """

    def __init__(
        self,
        device: GpuDevice[Buffer],
        buffers: Mapping[str, Buffer],
        layout: TileLayout,
        rays: int,
        *,
        max_workgroups: int = MAX_WORKGROUPS,
    ) -> None:
        if rays * len(ATLAS) * layout.channels * RAY_LENGTH >= 2**32:
            raise OverflowError("GPU context sampling requires fewer than 2**32 output values")
        shader = sample_shader(device.shader_target)
        self._invocations = stride_invocations(shader, rays * RAY_LENGTH, max_workgroups)
        _, first, second = layout.grid_strides
        self._values = {
            "rayCount": rays,
            **_zyx("region", layout.region_lower),
            **_zyx("tiles", layout.region_tiles),
            "tileCore": layout.core,
            "channels": layout.channels,
            **_zyx("stride1", first),
            **_zyx("stride2", second),
        }
        names = ("ray_geometry", "ray_mask", TILE_SLOTS, *ATLAS, CONTEXT_FEATURES)
        super().__init__(device, shader, {name: buffers[name] for name in names})

    def dispatch(self, ray_start: int) -> np.ndarray:
        """Sample the chunk whose first row is geometry row ``ray_start``."""
        return self.run(self._invocations, rayStart=ray_start, **self._values)


class MergeKernel[Buffer](_ConfiguredKernel[Buffer]):
    """Merge one chunk's ``chunk_*`` deposits into the resident ``feature_*`` accumulators."""

    def __init__(
        self,
        device: GpuDevice[Buffer],
        buffers: Mapping[str, Buffer],
        voxels: int,
        hidden: int,
        *,
        max_workgroups: int = MAX_WORKGROUPS,
    ) -> None:
        shader = merge_shader(device.shader_target)
        self._voxels, self._features = voxels, voxels * hidden
        self._invocations = stride_invocations(shader, self._features, max_workgroups)
        names = (*CHUNK_OUTPUTS, *DECODER_INPUTS)
        super().__init__(device, shader, {name: buffers[name] for name in names})

    def dispatch(self, first_chunk: bool) -> np.ndarray:
        """Assign the first chunk of a patch; merge every later one."""
        return self.run(
            self._invocations,
            features=self._features,
            voxels=self._voxels,
            firstChunk=int(first_chunk),
        )
