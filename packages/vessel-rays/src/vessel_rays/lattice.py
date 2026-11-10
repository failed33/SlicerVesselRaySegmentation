"""Fixed-point ray lattice shared by dataset, CPU, and WebGPU paths.

The discrete voxel a ray sample scatters into is part of the sampling
contract. Keep that decision in integer arithmetic so GPU f32 precision and
language-specific float rounding cannot move valid samples between voxels.
"""

from __future__ import annotations

import numpy as np

from .geometry import FIXED_POINT_SCALE


def validate_scale(scale: int) -> None:
    """Require a signed-int64 scale with exact half-to-even tie handling."""
    if type(scale) is not int or not 0 < scale <= np.iinfo(np.int64).max or scale % 2:
        raise ValueError("scale must be a positive even int64 integer")


def quantize_to_fixed(values: np.ndarray, scale: int = FIXED_POINT_SCALE) -> np.ndarray:
    """Quantize voxel-space floats to signed fixed-point ``int32``."""
    validate_scale(scale)
    rounded = np.rint(np.asarray(values, dtype=np.float64) * float(scale))
    info = np.iinfo(np.int32)
    if not np.isfinite(rounded).all():
        raise ValueError("fixed-point coordinates must be finite")
    if rounded.size and (rounded.min() < info.min or rounded.max() > info.max):
        raise OverflowError("fixed-point ray lattice exceeds int32 range")
    return rounded.astype(np.int32)


def fixed_to_float(values: np.ndarray, scale: int = FIXED_POINT_SCALE) -> np.ndarray:
    """Convert fixed-point coordinates back to voxel-space float64."""
    validate_scale(scale)
    return np.asarray(values, dtype=np.float64) / float(scale)


def quantize_ray_lattice(
    origin_zyx: np.ndarray,
    step_zyx_voxel: np.ndarray,
    scale: int = FIXED_POINT_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(origin_fp, step_fp)`` for one ray in canonical fixed-point form."""
    origin = np.asarray(origin_zyx, dtype=np.float64)
    step = np.asarray(step_zyx_voxel, dtype=np.float64)
    if origin.shape != (3,):
        raise ValueError(f"origin_zyx must have shape (3,), got {origin.shape}")
    if step.shape != (3,):
        raise ValueError(f"step_zyx_voxel must have shape (3,), got {step.shape}")
    return quantize_to_fixed(origin, scale), quantize_to_fixed(step, scale)


def round_fixed_to_voxel(values_fp: np.ndarray, scale: int = FIXED_POINT_SCALE) -> np.ndarray:
    """Round fixed-point coordinates to integer voxels using half-to-even.

    This is the integer equivalent of NumPy's ``round`` for values represented in
    Q-format. It is deliberately independent of floating-point precision.
    """
    validate_scale(scale)
    values = np.asarray(values_fp, dtype=np.int64)
    quotient = values // scale
    remainder = values % scale
    half = scale // 2
    above = remainder > half
    tie_to_odd = (remainder == half) & ((quotient & 1) != 0)
    return quotient + (above | tie_to_odd).astype(np.int64)


def ray_positions_from_lattice(
    origin_fp: np.ndarray,
    step_fp: np.ndarray,
    n_steps: int,
    scale: int = FIXED_POINT_SCALE,
) -> np.ndarray:
    """Return fixed-lattice sample positions as ``(n_steps, 3)`` float64."""
    positions_fp = ray_positions_fixed(origin_fp, step_fp, n_steps)
    return fixed_to_float(positions_fp, scale)


def ray_positions_fixed(origin_fp: np.ndarray, step_fp: np.ndarray, n_steps: int) -> np.ndarray:
    """Return fixed-point ray sample positions as ``(n_steps, 3)`` int64."""
    if type(n_steps) is not int or n_steps < 0:
        raise ValueError(f"n_steps must be non-negative; got {n_steps}")
    origin = np.asarray(origin_fp, dtype=np.int64)
    step = np.asarray(step_fp, dtype=np.int64)
    if origin.shape != (3,):
        raise ValueError(f"origin_fp must have shape (3,), got {origin.shape}")
    if step.shape != (3,):
        raise ValueError(f"step_fp must have shape (3,), got {step.shape}")
    validate_position_range(origin, step, n_steps)
    offsets = np.arange(1, n_steps + 1, dtype=np.int64).reshape(-1, 1)
    return origin.reshape(1, 3) + offsets * step.reshape(1, 3)


def validate_position_range(
    origins: np.ndarray, steps: np.ndarray, length: int, dtype: type[np.signedinteger] = np.int64
) -> None:
    """Reject trajectories whose integer multiplication or addition overflows ``dtype``."""
    name = np.dtype(dtype).name
    maximum = int(np.iinfo(dtype).max)
    if length > maximum - 1:
        raise OverflowError(f"ray length exceeds {name} range")
    if not origins.size or not length:
        return
    # Python integers avoid overflow while bounding the vectorized int64 arithmetic.
    origin_bound = max(abs(int(origins.min())), abs(int(origins.max())))
    step_bound = max(abs(int(steps.min())), abs(int(steps.max())))
    if origin_bound + length * step_bound > maximum:
        raise OverflowError(f"fixed-point ray positions exceed {name} range")


def ray_voxels_from_lattice(
    origin_fp: np.ndarray,
    step_fp: np.ndarray,
    n_steps: int,
    scale: int = FIXED_POINT_SCALE,
) -> np.ndarray:
    """Return fixed-lattice sample voxels as ``(n_steps, 3)`` int64."""
    return round_fixed_to_voxel(ray_positions_fixed(origin_fp, step_fp, n_steps), scale)


__all__ = [
    "FIXED_POINT_SCALE",
    "fixed_to_float",
    "quantize_ray_lattice",
    "quantize_to_fixed",
    "ray_positions_fixed",
    "ray_positions_from_lattice",
    "ray_voxels_from_lattice",
    "round_fixed_to_voxel",
]
