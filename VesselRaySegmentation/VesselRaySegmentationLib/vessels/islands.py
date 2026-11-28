"""Size-ranked islands of a binary vessel mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ISLANDS_EFFECT = "Vessel islands"  # Segment Editor selects effects by name


@dataclass(frozen=True)
class SizeScale:
    """Island sizes on a log10 scale from one voxel to ``10 ** log_maximum`` voxels."""

    log_maximum: float = 1.0

    @staticmethod
    def position(size: int) -> float:
        return float(np.log10(max(size, 1)))

    def fraction(self, size: int) -> float:
        """The size's share of the scale, at most 1."""
        return min(self.position(size) / self.log_maximum, 1.0)

    def size(self, fraction: float) -> int:
        return round(10 ** (fraction * self.log_maximum))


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

    @property
    def largest(self) -> int:
        """Voxels of the largest island, 1 when there is none."""
        return int(self.sizes[1:].max(initial=1))

    @property
    def scale(self) -> SizeScale:
        """The scale up to the largest island, and at least up to two voxels."""
        return SizeScale(float(np.log10(max(self.largest, 2))))

    def histogram(self, bins: int) -> tuple[np.ndarray, np.ndarray]:
        """Bin starts on the size scale and log10(1 + voxels in the bin).

        Bins count voxels rather than islands, and the logarithm keeps a single-voxel
        speck visible next to the main vessel tree.
        """
        sizes = self.sizes[1:]
        voxels, edges = np.histogram(
            np.log10(sizes), bins=bins, range=(0, self.scale.log_maximum), weights=sizes
        )
        return edges[:-1], np.log10(1 + voxels)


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
