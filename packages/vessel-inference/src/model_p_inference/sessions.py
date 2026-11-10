"""The backend seam of ModelP's device pipeline: typed tensors, bound sessions, readback.

The pipeline itself is written once against ``vessel_rays.gpu_sampling.GpuDevice``;
only ONNX Runtime binding and logits readback differ between Dawn and CUDA.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import DTypeLike
from ray_patch_inference.patch_execution import SupportsClose

if TYPE_CHECKING:
    from vessel_rays.gpu_sampling import GpuDevice


@dataclass(frozen=True)
class Tensor[Buffer]:
    """A device buffer holding one contiguous array of ``shape`` and ``dtype``."""

    buffer: Buffer
    shape: tuple[int, ...]
    dtype: np.dtype


class BoundSession(Protocol):
    """An ONNX session bound to device tensors; ``submit`` queues one run after earlier work."""

    def submit(self) -> object: ...

    def close(self) -> None: ...


class SessionBinder[Buffer, Staged: SupportsClose](Protocol):
    """Backend-specific ORT sessions and readback on the pipeline's device."""

    def bind(
        self,
        model: bytes,
        inputs: Mapping[str, Tensor[Buffer]],
        outputs: Mapping[str, Tensor[Buffer]],
    ) -> BoundSession:
        """Open ``model`` on the device with every input and output bound."""
        ...

    def stage(self, tensor: Tensor[Buffer]) -> Staged:
        """Queue a copy of a float32 tensor that later work may overwrite."""
        ...

    def read(self, staged: Staged) -> np.ndarray:
        """Wait for the copy and return its float32 values, flat."""
        ...


def allocate[Buffer](
    device: GpuDevice[Buffer], resources: ExitStack, shape: tuple[int, ...], dtype: DTypeLike
) -> Tensor[Buffer]:
    """Allocate a tensor that ``resources`` releases."""
    buffer = device.empty(shape, dtype)
    resources.callback(device.release, buffer)
    return Tensor(buffer, shape, np.dtype(dtype))
