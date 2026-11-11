"""Packed Q16 patch geometry and the NumPy specification of the patch kernel's inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.lattice import patch_voxel_indices
from vessel_rays.sampling import sample_lattice

from .constants import PATCH_SIZE, RAY_LENGTH
from .shader_contract import output_specs


@dataclass(frozen=True)
class PackedRayCase:
    """Patch metadata and already packed HU/Q16 geometry for native inference."""

    volume: np.ndarray
    spacing: tuple[float, float, float]
    geometry: np.ndarray
    center: np.ndarray
    h0: float

    @property
    def n_rays(self) -> int:
        return len(self.geometry)

    @property
    def packed_geometry(self) -> np.ndarray:
        return self.geometry


def pack_ray_geometry(lattice_fp: np.ndarray, origin_hu: np.ndarray) -> np.ndarray:
    """Pack float32 HU and six int32 Q16 coordinates without float conversion."""
    if lattice_fp.dtype != np.int32 or lattice_fp.ndim != 2 or lattice_fp.shape[1] != 6:
        raise ValueError("Ray lattice must contain six int32 Q16 coordinates per ray")
    if origin_hu.dtype != np.float32 or origin_hu.shape != (len(lattice_fp),):
        raise ValueError("Ray origin HU must contain one float32 value per ray")
    return np.column_stack([origin_hu.view(np.uint32), lattice_fp.view(np.uint32)])


def unpack_ray_geometry(geometry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the int32 Q16 lattice and float32 origin HU views of packed geometry."""
    return geometry[:, 1:].view(np.int32), geometry[:, 0].view(np.float32)


def reference_patch_inputs(
    volume: np.ndarray,
    lattice_fp: np.ndarray,
    origin_hu: np.ndarray,
    center_zyx: np.ndarray,
    h0: float,
) -> dict[str, np.ndarray]:
    """Return the seven ONNX inputs that the patch kernel must produce.

    Rays keep their full physical prefix up to the first volume exit, also
    beyond the patch. Samples outside that prefix or outside the patch carry
    voxel index -1. Features are ``hu / max(|origin HU|, 1)`` and
    ``k / max(length - 1, 1)`` over the physical length, zero beyond it. The
    patch corner is ``center - PATCH_SIZE // 2``; the CT crop is zero outside the
    volume and divided by ``h0`` when ``h0`` exceeds 1e-6. Float32 operations
    follow the training batch adapter, so its tensors compare exactly.
    """
    corner = np.asarray(center_zyx, dtype=np.int64) - PATCH_SIZE // 2
    profiles = sample_lattice(volume, lattice_fp, RAY_LENGTH, FIXED_POINT_SCALE)
    mask = np.arange(RAY_LENGTH) < profiles.valid_lengths[:, None]
    hu_scale = np.maximum(np.abs(origin_hu.astype(np.float32)), np.float32(1))
    position = (
        np.arange(RAY_LENGTH, dtype=np.float32)
        / np.maximum(profiles.valid_lengths - 1, 1).astype(np.float32)[:, None]
    )
    features = np.stack([profiles.hu / hu_scale[:, None], position], axis=-1) * mask[..., None]
    local_origin = lattice_fp[:, :3].astype(np.int64) - corner * FIXED_POINT_SCALE
    return dict(
        zip(
            [spec.name for spec in output_specs(len(lattice_fp))],
            (
                features,
                mask,
                _fixed_to_float32(local_origin) / np.float32(PATCH_SIZE),
                _fixed_to_float32(lattice_fp[:, 3:]) / np.float32(PATCH_SIZE),
                patch_voxel_indices(lattice_fp[:, :3], lattice_fp[:, 3:], mask, corner, PATCH_SIZE),
                profiles.hu,
                _ct_patch(volume, corner, h0)[None],
            ),
            strict=True,
        )
    )


def _fixed_to_float32(values: np.ndarray) -> np.ndarray:
    return (values.astype(np.float64) / FIXED_POINT_SCALE).astype(np.float32)


def _ct_patch(volume: np.ndarray, corner: np.ndarray, h0: float) -> np.ndarray:
    lower = np.maximum(corner, 0)
    upper = np.minimum(corner + PATCH_SIZE, volume.shape)
    patch = np.zeros((PATCH_SIZE,) * 3, np.float32)
    if np.all(upper > lower):
        source = tuple(slice(int(lo), int(hi)) for lo, hi in zip(lower, upper, strict=True))
        target = tuple(
            slice(int(lo - c), int(hi - c)) for lo, hi, c in zip(lower, upper, corner, strict=True)
        )
        patch[target] = volume[source]
    if h0 > 1e-6:
        patch /= h0
    return patch
