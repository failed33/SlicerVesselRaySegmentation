"""Join voxels that touch only at an edge or corner, so a mesher sees one vessel."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import numpy as np

_OFFSETS = np.array([offset for offset in itertools.product((-1, 0, 1), repeat=3) if any(offset)])
_FACES = _OFFSETS[np.abs(_OFFSETS).sum(axis=1) == 1]
_FORWARD = _OFFSETS[len(_OFFSETS) // 2 :]  # one offset of each +/- pair
_DIAGONALS = _FORWARD[np.abs(_FORWARD).sum(axis=1) >= 2]


def bridge_diagonal_contacts(mask: np.ndarray) -> np.ndarray:
    """Add minimal face paths so the 6-connected components equal the 26-connected ones.

    Flying edges only joins face-adjacent voxels, so vessels touching at an edge or corner
    would mesh as separate surfaces. Bridges form a spanning forest over the contact graph,
    edge contacts first: none closes a loop or joins a third 26-component, and a contact
    without such a bridge stays split. Dataset generation applies the same bridging.
    """
    from scipy import ndimage

    if not mask.any():
        return mask.copy()
    occupied = (np.flatnonzero(mask.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1)))
    box = tuple(slice(axis[0], axis[-1] + 1) for axis in occupied)
    crop = np.pad(mask[box], 1)
    labels, regions = np.zeros(crop.shape, np.int32), np.zeros(crop.shape, np.int32)
    ndimage.label(crop, ndimage.generate_binary_structure(3, 1), output=labels)
    ndimage.label(crop, ndimage.generate_binary_structure(3, 3), output=regions)
    strides = np.array(crop.strides) // crop.itemsize
    faces, neighbours = strides @ _FACES.T, strides @ _OFFSETS.T
    parent = np.arange(labels.max() + 1)

    def root(label: Any) -> int:
        label = int(label)
        while parent[label] != label:
            parent[label] = label = int(parent[parent[label]])
        return label

    for path, start, end in _contact_paths(crop, labels, strides):
        if crop.flat[path].any() or root(labels.flat[start]) == root(labels.flat[end]):
            continue
        touched = np.unique(labels.flat[(path[:, None] + faces).ravel()])
        roots = {root(label) for label in touched[touched > 0]}
        near = (path[:, None] + neighbours).ravel()
        if len(roots) < np.count_nonzero(touched) or np.any(
            regions.flat[near[crop.flat[near]]] != regions.flat[start]
        ):
            continue
        crop.flat[path] = True
        labels.flat[path], regions.flat[path] = labels.flat[start], regions.flat[start]
        parent[list(roots)] = root(labels.flat[end])
    bridged = mask.copy()
    bridged[box] = crop[1:-1, 1:-1, 1:-1]
    return bridged


def _contact_paths(
    crop: np.ndarray, labels: np.ndarray, strides: np.ndarray
) -> Iterator[tuple[np.ndarray, int, int]]:
    """Yield every empty face path across a diagonal contact between two 6-components.

    Order is deterministic: path length (edge before corner), axis-stepping order, offset,
    then flat voxel index.
    """
    voxels = np.flatnonzero(crop)
    candidates = []
    for index, offset in enumerate(_DIAGONALS):
        step = int(strides @ offset)
        starts = voxels[
            crop.flat[voxels + step] & (labels.flat[voxels + step] != labels.flat[voxels])
        ]
        for rank, axes in enumerate(itertools.permutations(np.flatnonzero(offset))):
            moves = np.cumsum([offset[axis] * strides[axis] for axis in axes[:-1]])
            candidates += [
                (len(moves), rank, index, start, start + moves, start + step) for start in starts
            ]
    for _, _, _, start, path, end in sorted(candidates, key=lambda item: item[:4]):
        yield path, int(start), int(end)
