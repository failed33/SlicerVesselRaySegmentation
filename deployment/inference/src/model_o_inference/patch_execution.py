"""Device-independent patch submission and collection boundary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .inputs import PackedRayCase


class SupportsClose(Protocol):
    def close(self) -> None: ...


class PatchPipeline[Pending: SupportsClose](Protocol):
    """One capacity group's owned session; each submission is closed by the caller."""

    def submit(self, case: PackedRayCase) -> Pending: ...

    def collect(self, pending: Pending) -> NDArray[np.bool_]: ...

    def close(self) -> None: ...


type PatchFactory = Callable[[PackedRayCase], PatchPipeline[Any]]


@dataclass(frozen=True)
class PatchBackend:
    """An opened device and its ORT provider, holding the request CT for every group pipeline."""

    name: str
    provider: str
    open_pipeline: PatchFactory
