"""Size-ranked islands of a binary vessel mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ISLANDS_EFFECT = "Vessel islands"  # Segment Editor selects effects by name


@dataclass(frozen=True)
class Islands:
    """26-connected islands inside the mask's bounding box; label 0 is background."""

    box: tuple[slice, slice, slice]
    labels: np.ndarray
    sizes: np.ndarray  # voxels per label; sizes[0] is the background and always 0

    def keep(self, minimum_size: int) -> np.ndarray:
        """Return the box mask of islands with at least ``minimum_size`` voxels."""
        retained = self.sizes >= minimum_size
        retained[0] = False
        return retained[self.labels]


def find_islands(mask: np.ndarray) -> Islands:
    """Label islands with the centerline step's 26-connectivity.

    Centerline extraction bridges diagonal contacts before meshing, so each island
    found here becomes one surface component and one VMTK network.
    """
    from scipy import ndimage

    found = ndimage.find_objects(mask.astype(np.uint8))
    box = found[0] if found else (slice(0, 0), slice(0, 0), slice(0, 0))
    labels = np.zeros(mask[box].shape, np.int32)  # ndimage.label's default output type
    ndimage.label(mask[box], ndimage.generate_binary_structure(3, 3), output=labels)
    sizes = np.bincount(labels.ravel(), minlength=1)
    sizes[0] = 0
    return Islands(box, labels, sizes)
