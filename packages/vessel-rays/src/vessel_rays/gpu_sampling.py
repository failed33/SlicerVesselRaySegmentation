"""Raw ray sampling with the shared Slang kernel on a caller-owned GPU device."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np
from numpy.typing import DTypeLike

from .shaders import Shader, ShaderTarget


class GpuKernel(Protocol):
    """A generated kernel bound to one named buffer set."""

    def dispatch(self, elements: int, /) -> None:
        """Queue one invocation per element after previously submitted work."""
        ...

    def close(self) -> None: ...


class GpuDevice[Buffer](Protocol):
    """A GPU device that runs generated kernels in submission order.

    ``upload`` copies an array whose byte size equals the buffer's; the caller
    may reuse it on return. ``read`` waits for submitted work and returns the
    buffer's bytes as a flat array. ``release`` frees one allocated buffer.
    """

    @property
    def shader_target(self) -> ShaderTarget: ...

    def empty(self, shape: tuple[int, ...], dtype: DTypeLike, /) -> Buffer: ...

    def upload(self, target: Buffer, values: np.ndarray, /) -> None: ...

    def kernel(self, shader: Shader, buffers: Mapping[str, Buffer], /) -> GpuKernel: ...

    def read(self, source: Buffer, dtype: DTypeLike, /) -> np.ndarray: ...

    def release(self, buffer: Buffer, /) -> None: ...

    def synchronize(self) -> None: ...

    def close(self) -> None: ...
