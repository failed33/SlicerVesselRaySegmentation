"""Cut one case down to the box that its cleanup reads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from vessel_rays.branches import bounding_box, compute_branch_volume
from vessel_rays.geometry import MIN_RAY_SAMPLES

from ._settings import LabelSettings

TISSUE_SHELL = (2, 4)
"""The tissue around a label lies between these two dilations of it, in voxels."""


@dataclass(frozen=True)
class Scan:
    """One case inside ``box`` of its CT. Voxel coordinates count from the start of the box."""

    ct: np.ndarray
    label: np.ndarray
    branches: np.ndarray
    """Index of the nearest centerline per label voxel, -1 elsewhere."""
    centerlines: list[np.ndarray]
    spacing: np.ndarray
    box: tuple[slice, ...]
    full_shape: tuple[int, ...]

    @property
    def start(self) -> np.ndarray:
        return np.array([axis.start for axis in self.box])

    def restore(self, mask: np.ndarray) -> np.ndarray:
        """Put a mask of the box back on the grid of the CT."""
        full = np.zeros(self.full_shape, dtype=bool)
        full[self.box] = mask
        return full


def crop_scan(
    ct: np.ndarray,
    label: np.ndarray,
    centerlines: Sequence[np.ndarray],
    spacing_zyx: Sequence[float],
    settings: LabelSettings,
) -> Scan:
    """Check the arrays and keep the label with its centerlines and surroundings.

    The margin holds the tissue around the label and the first samples of every ray, even of
    one that leaves the label at once. The box starts at an even multiple of the cell width,
    so cells and rounded half voxels stay where they are in the whole CT.
    """
    if ct.ndim != 3 or label.shape != ct.shape or label.dtype != bool:
        raise ValueError("The CT and its Boolean label must share one three-dimensional grid")
    label_box = bounding_box(label)
    if not label_box[0].stop:
        raise ValueError("The label is empty")
    spacing = np.asarray(spacing_zyx, dtype=float)
    first_samples = max(MIN_RAY_SAMPLES, settings.calcium.rays.stable_min_length)
    reach = np.ceil(first_samples * settings.casting.step_mm / spacing).astype(int) + 1
    margin = np.maximum(reach, TISSUE_SHELL[1])
    corners = np.array([(axis.start, axis.stop) for axis in label_box]).T
    points = np.vstack([corners, *centerlines])
    grid = 2 * settings.calcium.graph.cell_stride
    lower = np.maximum(np.floor(points.min(axis=0)).astype(int) - margin, 0) // grid * grid
    upper = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 1 + margin, ct.shape)
    box = tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper, strict=True))
    local_label = np.ascontiguousarray(label[box])
    local_lines = [np.asarray(line, dtype=float) - lower for line in centerlines]
    return Scan(
        ct=np.ascontiguousarray(ct[box]),
        label=local_label,
        branches=compute_branch_volume(local_label, local_lines, spacing),
        centerlines=local_lines,
        spacing=spacing,
        box=box,
        full_shape=ct.shape,
    )
