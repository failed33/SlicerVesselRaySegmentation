"""Coordinate-independent policies for polyline origin placement."""

from typing import Final, Literal

FIXED_POINT_SCALE: Final[int] = 1 << 16
OriginSamplingPolicy = Literal["max_spacing", "legacy_serving"]
