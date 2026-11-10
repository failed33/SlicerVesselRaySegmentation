"""Device-independent patch submission and collection boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .preparation import RayContext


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
