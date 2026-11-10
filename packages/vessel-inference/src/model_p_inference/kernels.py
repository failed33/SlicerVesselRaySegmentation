"""Device-generic dispatch of ModelP's context-crop and merge kernels.

Each wrapper owns its compiled kernel and config buffer and borrows the caller's
tensors, which ONNX sessions bind. ``dispatch`` queues after earlier device work
and returns the uploaded config record; keep it alive until the device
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
from ray_patch_inference.shader_contract import scalar_config, scalar_config_dtype

from .constants import CHUNK_OUTPUTS, CONTEXT_INPUT, CONTEXT_ORIGIN, DECODER_INPUTS, MAX_WORKGROUPS
from .shaders import context_shader, merge_shader

if TYPE_CHECKING:
    from vessel_rays.gpu_sampling import GpuDevice
    from vessel_rays.shaders import Shader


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

    def _dispatch(self, invocations: int, **values: int) -> np.ndarray:
        record = scalar_config(self._dtype, invocations=invocations, **values)
        self._device.upload(self._config, record)
        self._kernel.dispatch(invocations)
        return record

    def close(self) -> None:
        self._resources.close()


class ContextCropKernel[Buffer](_ConfiguredKernel[Buffer]):
    """Crop the resident CT into ``ct_context`` [1, 1, *shape] and write its patch-frame origin."""

    def __init__(
        self,
        device: GpuDevice[Buffer],
        volume: Buffer,
        volume_shape: Sequence[int],
        outputs: Mapping[str, Buffer],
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
        super().__init__(
            device,
            shader,
            {
                "volume_zyx": volume,
                **{name: outputs[name] for name in (CONTEXT_INPUT, CONTEXT_ORIGIN)},
            },
        )

    def dispatch(
        self, lower_zyx: Sequence[int] | np.ndarray, corner_zyx: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        """Crop from the source-frame ``lower_zyx`` of the patch at ``corner_zyx``."""
        depth, height, width = self._volume_shape
        context_depth, context_height, context_width = self._shape
        lower_z, lower_y, lower_x = (int(value) for value in lower_zyx)
        corner_z, corner_y, corner_x = (int(value) for value in corner_zyx)
        return self._dispatch(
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
            cornerZ=corner_z,
            cornerY=corner_y,
            cornerX=corner_x,
        )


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
        return self._dispatch(
            self._invocations,
            features=self._features,
            voxels=self._voxels,
            firstChunk=int(first_chunk),
        )
