"""Ray lattice scale, direction selection floor and polyline origin placement policies."""

from typing import Final, Literal

# Q16: the lattice and the Slang kernels' shifts by 16 assume this scale.
FIXED_POINT_SCALE: Final[int] = 1 << 16
# Rejection floor on |sin(angle)| between a ray direction and the vessel tangent.
MIN_TANGENT_WEIGHT: Final[float] = 0.1
OriginSamplingPolicy = Literal["max_spacing", "legacy_serving"]
