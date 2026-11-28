"""Ray lattice scale, direction selection floor and minimum physical ray length."""

from typing import Final

# Q16: the lattice and the Slang kernels' shifts by 16 assume this scale.
FIXED_POINT_SCALE: Final[int] = 1 << 16
# Rejection floor on |sin(angle)| between a ray direction and the vessel tangent.
MIN_TANGENT_WEIGHT: Final[float] = 0.1
# Rays with fewer samples before their first volume exit are dropped.
MIN_RAY_SAMPLES: Final[int] = 2
