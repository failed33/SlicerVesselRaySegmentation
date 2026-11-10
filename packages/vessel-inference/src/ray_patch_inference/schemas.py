"""Polyline request inputs, independent of serving and scene frameworks."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from .constants import PATCH_OVERLAP

__all__ = ["RayPatchParameters"]

FiniteNumber = Annotated[StrictFloat, Field(allow_inf_nan=False)]
PositionZYX = tuple[FiniteNumber, FiniteNumber, FiniteNumber]
PolylineZYX = Annotated[tuple[PositionZYX, ...], Field(min_length=2)]


class RayPatchParameters(BaseModel):
    """Ordered lines of finite ZYX voxel positions in the submitted CT grid.

    Attributes
    ----------
    polylines_zyx
        One or more ordered polylines, each containing at least two finite ZYX
        positions in the native CT grid. Nested coordinates are immutable.
        Inference rejects vertices outside the submitted CT.
    overlap
        Nominal linear patch overlap in the interval [0, 1), defaulting to the
        v6 training overlap 0.5. None selects one patch per ray origin. Ray
        sampling remains 1 mm; planner margins stay those of v6 training.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    polylines_zyx: Annotated[tuple[PolylineZYX, ...], Field(min_length=1)]
    overlap: Annotated[FiniteNumber, Field(ge=0.0, lt=1.0)] | None = Field(
        default=PATCH_OVERLAP,
        description=(
            "Nominal linear patch overlap along each polyline. Ray sampling remains 1 mm; "
            "null selects one patch per ray origin for the dense reference schedule."
        ),
    )
