"""Owner-local evidence computation; source fusion and reporting are separate consumers."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from ._components import DENSE_RATIO, body_support, local_lumen_hu
from ._config import EvidenceConfig
from ._graph import build_cell_graph, propagate
from ._hu import relative_depth
from ._rays import RegionalOnset, find_stable_segment, propose_regional_onset
from ._types import LocalEvidence, PreparedRay, SparseROI


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class _Distribution:
    positive: np.ndarray
    weak: np.ndarray
    reference: np.ndarray
    known: np.ndarray
    certified: np.ndarray
    normal: np.ndarray


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class _Material:
    support: np.ndarray
    dense: np.ndarray
    reference: np.ndarray


def distinct_origin_votes(
    contacts: list[tuple[np.ndarray, tuple]], shape: tuple, label: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    origins: dict[tuple, int] = {}
    pairs = [np.empty(0, np.int64)]
    foreground = label.ravel()
    for coordinates, origin in contacts:
        indices = np.ravel_multi_index(tuple(coordinates.T), shape)
        group = origins.setdefault(origin, len(origins))
        pairs.append(indices[foreground[indices]] + group * label.size)
    distinct = np.unique(np.concatenate(pairs))
    indices, counts = np.unique(distinct % label.size, return_counts=True)
    return indices, counts.astype(np.uint32)


def _lumen_anchors(
    roi: SparseROI, shape: tuple, rays: tuple[PreparedRay, ...], config: EvidenceConfig
) -> np.ndarray:
    seed = np.zeros(shape, bool)
    if not rays:
        return seed
    depth = relative_depth(roi.lumen.reshape(shape), roi.spacing_zyx, 9)
    interior = roi.lumen.reshape(shape) & (depth >= config.anchor_min_depth)
    for ray in rays:
        reference = ray.origin_hu
        if not ray.origin_inside or not np.isfinite(reference):
            continue
        points, inside = ray.voxels, ray.inside
        count = find_stable_segment(
            ray.hu,
            reference,
            config.rays,
        )
        selected = inside & (np.arange(len(points)) < min(count, ray.gt_exit))
        key = tuple(points[selected].T)
        seed[key] = interior[key]
    _reject_bright_anchors(roi, shape, seed, config)
    candidate = interior.ravel() & ~seed.ravel()
    selected = np.flatnonzero(candidate | seed.ravel())
    observed = SparseROI(
        roi.coordinates_zyx[selected],
        candidate[selected],
        roi.hu[selected],
        seed.ravel()[selected],
        roi.spacing_zyx,
    )
    reference = local_lumen_hu(observed)
    tolerance = np.maximum(
        np.abs(reference) * config.rays.stable_max_deviation_fraction,
        config.rays.stable_min_tolerance_hu,
    )
    expanded = (
        observed.candidate & np.isfinite(reference) & (np.abs(observed.hu - reference) < tolerance)
    )
    seed.ravel()[selected[expanded]] = True
    return seed


def _reject_bright_anchors(
    roi: SparseROI, shape: tuple, anchors: np.ndarray, config: EvidenceConfig
) -> None:
    """Reject a separated bright anchor population before it certifies itself.

    Compare only connected foreground within the current owner context.
    Require both a robust upper outlier and a gap exceeding the existing
    strong-calcium margin. A continuous contrast range stays eligible.
    """
    indices = np.flatnonzero(anchors)
    if len(indices) < config.graph_anchor_voxels:
        return
    components, _ = ndimage.label(roi.lumen.reshape(shape))
    labels = components.ravel()[indices]
    for component in np.unique(labels):
        selected = indices[labels == component]
        if len(selected) < config.graph_anchor_voxels:
            continue
        values = roi.hu[selected]
        median = np.median(values)
        mad = max(float(np.median(np.abs(values - median))), config.graph.min_mad)
        margin = max(config.graph.calcium_mad * mad, config.graph.calcium_floor_hu)
        ordered = np.sort(values)
        widths = np.diff(ordered)
        gaps = np.flatnonzero((widths > margin) & (ordered[1:] > median + margin))
        if len(gaps):
            boundary = gaps[np.argmax(widths[gaps])]
            anchors.ravel()[selected[values >= ordered[boundary + 1]]] = False


def _distribution_evidence(
    hu: np.ndarray,
    claimed: np.ndarray,
    anchors: np.ndarray,
    config: EvidenceConfig,
) -> _Distribution:
    if np.count_nonzero(anchors) < config.graph_anchor_voxels:
        zero = np.zeros(hu.shape, bool)
        return _Distribution(
            positive=zero,
            weak=zero,
            reference=np.full(hu.shape, np.nan, np.float32),
            known=zero,
            certified=zero,
            normal=anchors.copy(),
        )
    graph = build_cell_graph(hu, claimed, config.graph, trusted=anchors)
    cells = graph.cell_of_voxel
    support = np.bincount(cells[anchors], minlength=graph.size)
    seeds = np.flatnonzero(support >= config.graph_anchor_voxels)
    transport = propagate(graph, seeds, config.graph_budget_hu)
    usable = transport.reference >= 0
    references, origins = np.maximum(transport.reference, 0), np.maximum(transport.origin, 0)
    median = graph.median[references]
    sigma = np.maximum(graph.mad[references], config.graph.min_mad)
    high = (
        median + np.maximum(config.graph.calcium_mad * sigma, config.graph.calcium_floor_hu)
    ).astype(np.float32)
    growth_high = (
        median + np.maximum(config.growth_calcium_mad * sigma, config.growth_calcium_floor_hu)
    ).astype(np.float32)
    anchored = (
        usable
        & (transport.origin >= 0)
        & (support[origins] >= config.graph_anchor_voxels)
        & transport.certified[references]
    )
    safe = np.maximum(cells, 0)
    known = claimed & anchored[safe]
    positive, weak = (
        known & ~anchors & (hu > high[safe]),
        known & ~anchors & (hu > growth_high[safe]),
    )
    if config.regional_ratio is not None:
        above_ratio = hu > config.regional_ratio * median[safe]
        positive &= above_ratio
        weak &= above_ratio
    certified = claimed & transport.certified[safe]
    return _Distribution(
        positive=positive,
        weak=weak,
        reference=np.where(known, median[safe], np.nan),
        known=known,
        certified=certified,
        normal=(known & certified & ~weak) | anchors,
    )


def _component_evidence(
    roi: SparseROI, anchors: np.ndarray, distribution: _Distribution, config: EvidenceConfig
) -> _Material:
    reference = distribution.reference.ravel().astype(np.float64)
    unknown = roi.candidate & ~distribution.known.ravel()
    if unknown.any():
        fallback = local_lumen_hu(replace(roi, candidate=unknown, lumen=anchors.ravel()))
        reference[unknown] = fallback[unknown]
    eligible = roi.lumen & ~anchors.ravel() & np.isfinite(reference) & (reference > 0)
    dense = eligible & (roi.hu > DENSE_RATIO * reference)
    normal = distribution.normal.ravel() & ~dense
    selected = np.flatnonzero(dense | normal)
    observed = SparseROI(
        roi.coordinates_zyx[selected],
        dense[selected],
        roi.hu[selected],
        normal[selected],
        roi.spacing_zyx,
    )
    support = np.zeros(len(roi.hu), bool)
    support[selected] = body_support(
        observed,
        dense=observed.candidate,
        min_bulk_voxels=config.minimum_bulk_voxels,
    )
    return _Material(support=support, dense=dense, reference=reference)


def _regional_ray_contacts(
    rays: tuple[PreparedRay, ...],
    lumen_support: np.ndarray,
    material: _Material,
    claimed: np.ndarray,
    config: EvidenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    contacts = []
    covered = np.zeros_like(claimed)
    component = material.support.reshape(claimed.shape)
    reference = material.reference.reshape(claimed.shape)
    for ray in rays:
        points, inside = ray.voxels, ray.inside
        count = ray.gt_exit
        sampled_lumen, sampled_material = (
            np.zeros(len(points), bool),
            np.zeros(len(points), bool),
        )
        key = tuple(points[inside].T)
        sampled_lumen[inside] = lumen_support[key]
        sampled_material[inside] = component[key]
        covered[tuple(points[:count][inside[:count]].T)] = True
        contact = int(sampled_material[:count].argmax()) if count else 0
        local_reference = (
            float(reference[tuple(points[contact])])
            if count and sampled_material[contact]
            else None
        )
        proposal = propose_regional_onset(
            ray,
            reference_hu=local_reference,
            lumen=sampled_lumen,
            material=sampled_material,
            config=config.rays,
        )
        if isinstance(proposal, RegionalOnset):
            start, stop = proposal.interval
            contacts.append((points[start:stop][inside[start:stop]], ray.origin))
    indices, counts = distinct_origin_votes(contacts, claimed.shape, claimed)
    votes = np.zeros(claimed.shape, np.uint32)
    votes.ravel()[indices] = counts
    return votes, covered


def compute_local_evidence(
    hu: np.ndarray,
    claimed: np.ndarray,
    spacing: np.ndarray,
    rays: tuple[PreparedRay, ...],
    config: EvidenceConfig,
    *,
    coordinates: np.ndarray,
) -> LocalEvidence:
    """Compute owner-local evidence once; never perform body fusion or build reports."""
    roi = SparseROI(coordinates, claimed.ravel(), hu.ravel(), claimed.ravel(), spacing)
    anchors = _lumen_anchors(roi, claimed.shape, rays, config)
    distribution = _distribution_evidence(hu, claimed, anchors, config)
    material = _component_evidence(roi, anchors, distribution, config)
    dense = material.dense.reshape(claimed.shape)
    normal = distribution.normal & ~dense
    votes, covered = _regional_ray_contacts(rays, normal, material, claimed, config)
    reference = distribution.reference
    return LocalEvidence(
        anchor=anchors,
        component=material.support.reshape(claimed.shape),
        distribution=distribution.positive,
        distribution_weak=distribution.weak,
        ray=(votes >= config.ray_min_origins) & ~anchors,
        ct_body_envelope=dense,
        graph_certified=distribution.certified,
        distribution_known=distribution.known,
        graph_normal_support=normal,
        ray_covered=covered & claimed,
        reference_hu=reference,
    )
