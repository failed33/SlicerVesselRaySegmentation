"""Complete-source seed qualification and growth across owner and tile seams."""

from __future__ import annotations

from itertools import product

import numpy as np

from ._components import DENSE_RATIO, body_support, sparse_components
from ._config import EvidenceConfig
from ._geometry import component_groups
from ._types import EVIDENCE_BITS, FusionResult, SourceEvidence, SourceVolume, SparseROI

_NEIGHBORS = np.asarray(list(product((-1, 0, 1), repeat=3)), np.int64)


def fuse_source_evidence(
    source: SourceVolume, evidence: SourceEvidence, config: EvidenceConfig
) -> FusionResult:
    """Qualify complete certified bodies once, then grow across all source seams."""
    hu, spacing = source.hu, source.spacing_zyx
    flags, reference = evidence.flags, evidence.reference_hu
    indices, allowed = _seed_and_growth_indices(flags)
    labels = sparse_components(indices, hu.shape)
    seed_parts = [np.empty(0, np.intp)]
    groups = component_groups(labels)
    component_count = len(groups)
    strides = np.asarray([hu.shape[1] * hu.shape[2], hu.shape[2], 1])
    supported = 0
    for group in groups:
        chosen = indices[group]
        coordinates = np.column_stack(np.unravel_index(chosen, hu.shape))
        nearby = coordinates[:, None, :] + _NEIGHBORS
        nearby = nearby[np.all((nearby >= 0) & (nearby < hu.shape), axis=2)]
        neighbors = np.unique(nearby @ strides)
        normal = neighbors[(flags.ravel()[neighbors] & EVIDENCE_BITS["graph_normal_support"]) != 0]
        observed = np.union1d(chosen, normal)
        candidate = np.isin(observed, chosen, assume_unique=True)
        observed_coordinates = np.column_stack(np.unravel_index(observed, hu.shape))
        roi = SparseROI(
            observed_coordinates,
            candidate,
            hu[tuple(observed_coordinates.T)],
            np.isin(observed, normal, assume_unique=True),
            spacing,
        )
        local_reference = reference.ravel()[observed]
        dense = (
            roi.candidate & np.isfinite(local_reference) & (roi.hu > DENSE_RATIO * local_reference)
        )
        accepted = body_support(roi, dense=dense, min_bulk_voxels=config.minimum_bulk_voxels)
        seed_parts.append(observed[accepted])
        supported += int(accepted.any())
    seeds = np.unique(np.concatenate(seed_parts))
    reached = _growth_indices(allowed, seeds, hu.shape)
    removal = np.zeros(hu.shape, bool)
    removal.ravel()[reached] = True
    removed_count, seed_count = len(reached), len(seeds)
    return FusionResult(
        removal,
        {
            "certified_strong_seed": len(indices),
            "certified_seed_components": component_count,
            "supported_seed_components": supported,
            "strong_core": seed_count,
            "combined_remove": removed_count,
            "growth_added": removed_count - seed_count,
        },
    )


def _seed_and_growth_indices(flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract strong candidates and permitted growth positions on the native grid."""
    if flags.size <= 1_048_576:
        return _flag_indices(flags)
    seeds, allowed = [], []
    for start in range(0, flags.size, 1_048_576):
        block = flags.flat[start : start + 1_048_576]
        strong_indices, growth_indices = _flag_indices(block)
        seeds.append(strong_indices + start)
        allowed.append(growth_indices + start)
    return np.concatenate(seeds), np.concatenate(allowed)


def _flag_indices(flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract both sparse index sets from one bounded block."""
    strong = (
        EVIDENCE_BITS["component"]
        | EVIDENCE_BITS["distribution"]
        | EVIDENCE_BITS["graph_certified"]
    )
    unanchored = (flags & EVIDENCE_BITS["anchor"]) == 0
    seeds = ((flags & strong) == strong) & unanchored
    growth = (
        ((flags & EVIDENCE_BITS["ct_body_envelope"]) != 0)
        & ((flags & (EVIDENCE_BITS["distribution_weak"] | EVIDENCE_BITS["ray"])) != 0)
        & unanchored
    )
    return np.flatnonzero(seeds), np.flatnonzero(growth)


def _growth_indices(allowed: np.ndarray, seeds: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Return native-grid positions reached from the supplied strong seeds."""
    if not len(seeds):
        return np.empty(0, np.intp)
    indices = np.union1d(allowed, seeds)
    labels = sparse_components(indices, shape)
    seeded = np.zeros(int(labels.max()) + 1, bool)
    seeded[labels[np.searchsorted(indices, seeds)]] = True
    return indices[seeded[labels]]
