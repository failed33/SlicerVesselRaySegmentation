"""Device execution policy and the device-independent patch submission boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from .progress import ProgressObserver

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .preparation import RayContext


@dataclass(frozen=True, kw_only=True)
class _Execution:
    """Patch submissions kept in flight and an optional progress observer."""

    queue_depth: Literal[1, 2, 4] = 1
    observer: ProgressObserver | None = None

    def __post_init__(self) -> None:
        if self.queue_depth not in (1, 2, 4):
            raise ValueError("Queue depth must be 1, 2 or 4")


@dataclass(frozen=True, kw_only=True)
class DawnExecution(_Execution):
    """Run on Dawn with the native WebGPU assets in ``assets``."""

    assets: Path


@dataclass(frozen=True, kw_only=True)
class CudaExecution(_Execution):
    """Run on CUDA device zero with ONNX Runtime's CUDA provider."""


@dataclass(frozen=True, kw_only=True)
class CpuExecution(_Execution):
    """Run on ONNX Runtime's CPU provider, with the kernels' NumPy specifications as inputs."""


# The caller-owned device policy of one ray-patch inference.
type Execution = DawnExecution | CudaExecution | CpuExecution


class SupportsClose(Protocol):
    def close(self) -> None: ...


class PatchPipeline[Case, Pending: SupportsClose](Protocol):
    """One capacity group's owned session; each submission is closed by the caller."""

    def submit(self, case: Case) -> Pending: ...

    def collect(self, pending: Pending) -> NDArray[np.bool_]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class RayRequest:
    """A request's prepared rays and the padded ray count of each patch, in submission order."""

    context: RayContext
    patch_rays: tuple[int, ...]


@dataclass(frozen=True)
class PatchBackend[Case]:
    """An opened device and its ORT provider, holding the request CT for every group pipeline.

    ``prepare``, when present, runs once before the first pipeline opens, for device work
    over the whole request; it returns facts that the result metadata reports.
    """

    name: str
    provider: str
    open_pipeline: Callable[[Case], PatchPipeline[Case, Any]]
    prepare: Callable[[RayRequest], Mapping[str, object]] | None = None
