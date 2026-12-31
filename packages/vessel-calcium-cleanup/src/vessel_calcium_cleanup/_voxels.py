"""Voxel neighborhoods and boxes shared by the cleanup steps."""

from __future__ import annotations

from typing import cast

import numpy as np
from scipy import ndimage

FACES = ndimage.generate_binary_structure(3, 1)
"""A voxel and its 6 face neighbors."""
NEIGHBORS = ndimage.generate_binary_structure(3, 3)
"""A voxel and all its 26 neighbors."""


def padded(box: tuple[slice, ...], margin: int | np.ndarray) -> tuple[slice, ...]:
    """Grow a box by ``margin`` voxels per side, from the start of the grid."""
    return tuple(
        slice(max(axis.start - int(pad), 0), axis.stop + int(pad))
        for axis, pad in zip(box, np.broadcast_to(margin, len(box)), strict=True)
    )


def piece_boxes(pieces: np.ndarray, margin: int | np.ndarray) -> list[tuple[slice, ...]]:
    """Box every piece numbered by ``ndimage.label``, in order, with a margin around it."""
    boxes = cast(list[tuple[slice, ...]], ndimage.find_objects(pieces))
    return [padded(box, margin) for box in boxes]
