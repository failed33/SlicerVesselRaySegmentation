"""Collect owner-local evidence and merge each native core exactly once."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from ._agreement import compute_local_evidence
from ._config import CleanupRecipe
from ._sampling import SourceRays, owner_tile, source_tiles
from ._types import EVIDENCE_BITS, CleanupTile, LocalEvidence, SourceEvidence, SourceVolume

_OWNER_WORKERS = 4
type _OwnerResult = tuple[LocalEvidence, tuple[np.ndarray, ...], tuple[np.ndarray, ...], int]


def collect_source_evidence(
    source: SourceVolume, rays: SourceRays, recipe: CleanupRecipe
) -> SourceEvidence:
    """Commit owner-local evidence only inside its unique native core."""
    flags = np.zeros(source.hu.shape, np.uint16)
    reference = np.full(source.hu.shape, np.nan, np.float32)
    counts: Counter = Counter(dict.fromkeys(EVIDENCE_BITS, 0))
    pending: deque[tuple[CleanupTile, Future[_OwnerResult]]] = deque()
    with ThreadPoolExecutor(max_workers=_OWNER_WORKERS) as executor:
        for tile, branch, candidates in _owner_jobs(source, rays, recipe, counts):
            pending.append(
                (
                    tile,
                    executor.submit(
                        _owner_evidence, source, rays, recipe, tile, branch, candidates
                    ),
                )
            )
            if len(pending) >= _OWNER_WORKERS:
                _commit_next(pending, flags, reference, counts)
        while pending:
            _commit_next(pending, flags, reference, counts)
    counts.setdefault("owned_foreground", 0)
    counts["distribution_unknown"] = counts["owned_foreground"] - counts["distribution_known"]
    return SourceEvidence(flags, reference, dict(counts))


def _owner_jobs(
    source: SourceVolume, rays: SourceRays, recipe: CleanupRecipe, counts: Counter
) -> Iterator[tuple[CleanupTile, int, np.ndarray]]:
    """Enumerate original owner/core order without materializing pending contexts."""
    hu, owners, spacing = source.hu, source.owners, source.spacing_zyx
    config = recipe.algorithm
    for tile in source_tiles(hu.shape, spacing, config.graph.cell_stride, recipe.sampling):
        core_owners = owners[tile.core]
        if core_owners.max() < 0:
            continue
        branches = np.unique(core_owners)
        branches = branches[branches >= 0]
        counts["foreground_tiles"] += 1
        candidates = rays.candidates(tile)
        ray_owners = rays.samples.owners[candidates]
        for branch in branches:
            yield tile, int(branch), candidates[ray_owners == branch]


def _owner_evidence(
    source: SourceVolume,
    rays: SourceRays,
    recipe: CleanupRecipe,
    tile: CleanupTile,
    branch: int,
    candidates: np.ndarray,
) -> _OwnerResult:
    """Compute one owner independently; no shared output or counter writes."""
    config = recipe.algorithm
    selected = rays.select(tile, candidates, budget=recipe.sampling.rays_per_owner_core)
    claimed = source.owners[tile.context] == branch
    context = owner_tile(tile, claimed, config.graph.cell_stride)
    offset = context.context_lower - tile.context_lower
    bounds = tuple(
        slice(int(start), int(stop))
        for start, stop in zip(offset, context.context_upper - tile.context_lower, strict=True)
    )
    claimed = np.ascontiguousarray(claimed[bounds])
    coordinates = np.indices(claimed.shape).reshape(3, -1).T
    coordinates += offset
    result = compute_local_evidence(
        source.hu[context.context],
        claimed,
        source.spacing_zyx,
        rays.capture(selected, context, source.owners),
        config,
        coordinates=coordinates,
    )
    key = np.nonzero(source.owners[tile.core] == branch)
    context_key = tuple(
        indices + start
        for indices, start in zip(key, tile.lower - context.context_lower, strict=True)
    )
    return result, key, context_key, len(selected)


def _commit_next(
    pending: deque[tuple[CleanupTile, Future[_OwnerResult]]],
    flags: np.ndarray,
    reference: np.ndarray,
    counts: Counter,
) -> None:
    """Wait and commit in original order, keeping native-grid writes on the caller."""
    tile, future = pending.popleft()
    result, key, context_key, ray_count = future.result()
    _commit_owner(flags[tile.core], reference[tile.core], result, key, context_key, counts)
    counts["owner_contexts"] += 1
    counts["selected_ray_contexts"] += ray_count


def _commit_owner(
    flags: np.ndarray,
    reference: np.ndarray,
    result: LocalEvidence,
    key: tuple[np.ndarray, ...],
    context_key: tuple[np.ndarray, ...],
    counts: Counter,
) -> None:
    """Pack and commit only owned core positions, with one native-grid write."""
    packed = np.zeros(len(key[0]), np.uint16)
    for name, bit in EVIDENCE_BITS.items():
        values = getattr(result, name)[context_key]
        packed[values] |= bit
        counts[name] += int(np.count_nonzero(values))
    flags[key] |= packed
    reference[key] = result.reference_hu[context_key]
    counts["owned_foreground"] += len(key[0])
