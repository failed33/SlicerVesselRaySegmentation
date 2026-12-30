"""Source tiling, owner-local evidence and global seed/body connectivity invariants."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from vessel_calcium_cleanup import (
    CleanupRecipe,
    EvidenceConfig,
    SamplingConfig,
    SourceVolume,
    load_recipe,
    read_ray_samples,
)
from vessel_calcium_cleanup import _source as cleanup
from vessel_calcium_cleanup._fusion import fuse_source_evidence
from vessel_calcium_cleanup._sampling import SourceRays, source_tiles
from vessel_calcium_cleanup._types import (
    EVIDENCE_BITS,
    CleanupTile,
    LocalEvidence,
    PreparedRay,
    SourceEvidence,
    SparseROI,
)
from vessel_rays.lattice import ray_positions_fixed, round_fixed_to_voxel


def _anchor_case(hu: np.ndarray, claimed: np.ndarray, origins: list[tuple[int, int, int]]):
    shape = hu.shape
    rays = []
    for origin in origins:
        voxels = np.array([(z, origin[1], origin[2]) for z in range(origin[0] + 1, shape[0])])
        rays.append(
            PreparedRay(
                hu=hu[tuple(voxels.T)],
                voxels=voxels,
                inside=np.ones(len(voxels), bool),
                gt_exit=len(voxels),
                origin=tuple(value * 65536 for value in origin),
                origin_inside=True,
                origin_hu=float(hu[origin]),
            )
        )
    roi = SparseROI(
        np.indices(shape).reshape(3, -1).T,
        claimed.ravel(),
        hu.ravel(),
        claimed.ravel(),
        np.ones(3),
    )
    return roi, tuple(rays)


def test_dense_plaque_cannot_protect_itself_as_a_stable_lumen_anchor() -> None:
    from vessel_calcium_cleanup._agreement import _lumen_anchors

    shape = (24, 9, 9)
    claimed = np.zeros(shape, bool)
    claimed[:, 1:8, 1:8] = True
    hu = np.full(shape, 300.0, np.float32)
    plaque = np.zeros(shape, bool)
    plaque[10:15, 3:6, 3:6] = True
    hu[plaque] = 1200
    roi, rays = _anchor_case(hu, claimed, [(1, 4, 4), (10, 4, 4)])
    anchors = _lumen_anchors(roi, shape, rays, load_recipe().algorithm)
    assert anchors[4, 4, 4]
    assert not anchors[plaque].any()
    assert hu[12, 4, 4] == 1200


@pytest.mark.parametrize("level,slope", [(300.0, 0.0), (1200.0, 0.0), (200.0, 5.0)])
def test_uniform_bright_lumen_and_gradual_bolus_remain_trusted(level, slope) -> None:
    from vessel_calcium_cleanup._agreement import _lumen_anchors, compute_local_evidence

    shape = (24, 9, 9)
    claimed = np.zeros(shape, bool)
    claimed[:, 1:8, 1:8] = True
    hu = np.broadcast_to(level + slope * np.arange(shape[0])[:, None, None], shape).copy()
    roi, rays = _anchor_case(hu, claimed, [(1, 4, 4), (10, 4, 4)])
    anchors = _lumen_anchors(roi, shape, rays, load_recipe().algorithm)
    assert anchors[4, 4, 4] and anchors[12, 4, 4]
    evidence = compute_local_evidence(
        hu, claimed, np.ones(3), rays, load_recipe().algorithm, coordinates=roi.coordinates_zyx
    )
    assert not evidence.distribution.any()
    flags = np.zeros(shape, np.uint16)
    for name, bit in EVIDENCE_BITS.items():
        flags[getattr(evidence, name)] |= bit
    source = SourceVolume(hu, claimed, np.where(claimed, 0, -1), np.ones(3))
    removal = fuse_source_evidence(
        source, SourceEvidence(flags, evidence.reference_hu, {}), load_recipe().algorithm
    ).removal
    assert not removal.any()


def test_disconnected_lumen_regions_do_not_share_an_anchor_intensity_cutoff() -> None:
    from vessel_calcium_cleanup._agreement import _lumen_anchors

    shape = (24, 9, 20)
    claimed = np.zeros(shape, bool)
    claimed[:, 1:8, 1:8] = True
    claimed[:, 1:8, 12:19] = True
    hu = np.full(shape, 300.0, np.float32)
    hu[:, :, 12:] = 1200
    roi, rays = _anchor_case(hu, claimed, [(1, 4, 4), (1, 4, 15)])
    anchors = _lumen_anchors(roi, shape, rays, load_recipe().algorithm)
    assert anchors[4, 4, 4] and anchors[4, 4, 15]


def test_continuous_bright_contrast_tail_is_not_a_separate_plaque_population() -> None:
    from vessel_calcium_cleanup._agreement import _reject_bright_anchors

    values = np.r_[np.linspace(90, 140, 100), np.linspace(160, 320, 30), [397, 410, 441, 446]]
    shape = (len(values), 1, 1)
    claimed = np.ones(shape, bool)
    roi = SparseROI(
        np.indices(shape).reshape(3, -1).T, claimed.ravel(), values, claimed.ravel(), np.ones(3)
    )
    anchors = claimed.copy()
    _reject_bright_anchors(roi, shape, anchors, load_recipe().algorithm)
    np.testing.assert_array_equal(anchors, claimed)


def test_dense_population_is_separated_from_lumen_despite_lower_tissue_leakage() -> None:
    from vessel_calcium_cleanup._agreement import _reject_bright_anchors

    values = np.r_[np.full(40, 80.0), np.full(12, 300.0), np.full(5, 1000.0)]
    shape = (len(values), 1, 1)
    claimed = np.ones(shape, bool)
    roi = SparseROI(
        np.indices(shape).reshape(3, -1).T, claimed.ravel(), values, claimed.ravel(), np.ones(3)
    )
    anchors = claimed.copy()
    _reject_bright_anchors(roi, shape, anchors, load_recipe().algorithm)
    np.testing.assert_array_equal(anchors.ravel(), values < 1000)


def test_native_tiles_cover_every_voxel_once_and_keep_absolute_cell_alignment() -> None:
    shape = (17, 101, 93)
    coverage = np.zeros(shape, np.uint8)
    for tile in source_tiles(shape, np.asarray([4.0, 0.4, 0.5]), 6, SamplingConfig()):
        coverage[tile.core] += 1
        assert np.all(tile.context_lower % 6 == 0)
        assert np.all(tile.context_lower <= tile.lower)
        assert np.all(tile.context_upper >= tile.upper)
    np.testing.assert_array_equal(coverage, 1)


def _rays() -> dict:
    origins = np.repeat(np.asarray([[12, 12, 12], [12, 12, 13], [12, 13, 12]]), 60, axis=0) * 65536
    origins[0, 2] += 32768
    directions = np.tile(np.asarray([[0, 0, 32768], [0, 32768, 0], [32768, 0, 0]]), (60, 1))
    lengths = np.full(len(origins), 24)
    return {
        "offsets": np.r_[0, np.cumsum(lengths)],
        "ray_origin_zyx_fp": origins,
        "ray_step_zyx_fp": directions,
        "ray_branch_idx": np.zeros(len(origins), np.int32),
        "hu_flat": np.full(lengths.sum(), 200, np.float32),
        "gt_flat": np.tile(np.arange(24) < 16, len(origins)),
        "ray_origin_hu": np.full(len(origins), 200, np.float32),
        "ray_lattice_scale": np.asarray(65536),
    }


def test_spatial_index_matches_frozen_absolute_q16_origin_spread_selection() -> None:
    archive = _rays()
    index = SourceRays(read_ray_samples(archive), np.ones(3))
    tile = CleanupTile(
        np.full(3, 12, np.int64),
        np.full(3, 18, np.int64),
        np.zeros(3, np.int64),
        np.full(3, 24, np.int64),
    )
    expected = _reference_selection(archive, tile, 128)
    selected = index.select(tile, index.candidates(tile), budget=128)
    assert selected == expected
    assert len(selected) == 128
    context = CleanupTile(tile.lower, tile.upper, np.full(3, 6, np.int64), tile.context_upper)
    captured = index.capture(selected, context, np.zeros((24,) * 3, np.int16))
    assert len(captured) == 128
    assert all(len(ray.hu) == 24 and ray.gt_exit == 16 for ray in captured)
    np.testing.assert_array_equal(
        [ray.origin for ray in captured], archive["ray_origin_zyx_fp"][selected]
    )
    expected_voxels = (
        round_fixed_to_voxel(
            ray_positions_fixed(
                archive["ray_origin_zyx_fp"][selected[0]],
                archive["ray_step_zyx_fp"][selected[0]],
                24,
            )
        )
        - context.context_lower
    )
    np.testing.assert_array_equal(captured[0].voxels, expected_voxels)


def test_each_owner_core_commits_once_with_its_own_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shape = (49, 25, 25)
    owners = np.zeros(shape, np.int16)
    owners[:, :, 13:] = 1
    hu = np.where(owners == 0, 200, 400).astype(np.float32)

    class Rays:
        samples = SimpleNamespace(owners=np.asarray([0, 1]))
        queries = 0

        def candidates(self, tile: CleanupTile) -> np.ndarray:
            self.queries += 1
            return np.asarray([0, 1])

        def select(self, tile: CleanupTile, candidates: np.ndarray, *, budget: int) -> list[int]:
            return candidates.tolist()

        def capture(self, selected: list[int], tile: CleanupTile, owners: np.ndarray) -> tuple:
            return _batch(200 + selected[0] * 200)

    def kernel(
        hu: np.ndarray,
        claimed: np.ndarray,
        spacing: np.ndarray,
        rays: tuple[PreparedRay, ...],
        config: object,
        *,
        coordinates: np.ndarray,
    ) -> LocalEvidence:
        zero = np.zeros(hu.shape, bool)
        reference = np.full(hu.shape, rays[0].origin_hu, np.float32)
        return LocalEvidence(
            anchor=claimed,
            component=claimed,
            distribution=claimed,
            distribution_weak=claimed,
            ray=claimed,
            ct_body_envelope=claimed,
            graph_certified=claimed,
            distribution_known=claimed,
            graph_normal_support=zero,
            ray_covered=claimed,
            reference_hu=reference,
        )

    monkeypatch.setattr(cleanup, "compute_local_evidence", kernel)
    source = SourceVolume(hu, np.ones(shape, bool), owners, np.ones(3))
    index = Rays()
    evidence = cleanup.collect_source_evidence(
        source,
        cast(SourceRays, index),
        CleanupRecipe(EvidenceConfig(), SamplingConfig()),
    )
    flags, references, coverage = evidence.flags, evidence.reference_hu, evidence.coverage
    np.testing.assert_array_equal(references, hu)
    assert np.all(flags & EVIDENCE_BITS["anchor"])
    assert coverage["anchor"] == int(np.prod(shape))
    assert coverage["owner_contexts"] > 2
    assert index.queries == coverage["foreground_tiles"]


def test_owner_workers_are_bounded_and_commits_stay_on_caller(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock, get_ident

    caller = get_ident()
    state = {"pending": 0, "peak": 0, "threads": set()}
    lock = Lock()

    def submit(executor, *args, **kwargs):
        assert get_ident() == caller
        state["pending"] += 1
        state["peak"] = max(state["peak"], state["pending"])
        assert state["pending"] <= 4
        return ThreadPoolExecutor.submit(executor, *args, **kwargs)

    Executor = type("Executor", (ThreadPoolExecutor,), {"submit": submit})

    class Rays:
        samples = SimpleNamespace(owners=np.arange(8))

        def candidates(self, tile):
            return np.arange(8)

        def select(self, tile, candidates, *, budget):
            return candidates.tolist()

        def capture(self, selected, tile, owners):
            return _batch(200 + selected[0])

    original_commit = cleanup._commit_next

    def commit(*args):
        assert get_ident() == caller
        original_commit(*args)
        state["pending"] -= 1

    def kernel(hu, claimed, spacing, rays, config, *, coordinates):
        assert get_ident() != caller
        with lock:
            state["threads"].add(get_ident())
        return LocalEvidence(
            anchor=claimed,
            component=claimed,
            distribution=claimed,
            distribution_weak=claimed,
            ray=claimed,
            ct_body_envelope=claimed,
            graph_certified=claimed,
            distribution_known=claimed,
            graph_normal_support=np.zeros_like(claimed),
            ray_covered=claimed,
            reference_hu=np.full(hu.shape, rays[0].origin_hu, np.float32),
        )

    monkeypatch.setattr(cleanup, "ThreadPoolExecutor", Executor)
    monkeypatch.setattr(cleanup, "_OWNER_WORKERS", 4)
    monkeypatch.setattr(cleanup, "_commit_next", commit)
    monkeypatch.setattr(cleanup, "compute_local_evidence", kernel)
    shape = (1, 1, 8)
    source = SourceVolume(
        np.full(shape, 200), np.ones(shape, bool), np.arange(8).reshape(shape), np.ones(3)
    )
    result = cleanup.collect_source_evidence(source, cast(SourceRays, Rays()), load_recipe())
    np.testing.assert_array_equal(result.reference_hu, (200 + np.arange(8)).reshape(shape))
    assert result.coverage["anchor"] == 8 and result.coverage["owner_contexts"] == 8
    assert state["pending"] == 0 and state["peak"] == 4
    assert state["threads"] and caller not in state["threads"]


def test_global_body_growth_keeps_a_weak_tail_beyond_the_only_seeds_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shape = (96, 12, 12)
    hu = np.full(shape, 200, np.float32)
    hu[4:88, 4:7, 4:7] = 500
    owners = np.zeros(shape, np.int16)

    class Rays:
        samples = SimpleNamespace(owners=np.empty(0, int))
        lower = np.zeros(3, int)

        def candidates(self, tile: CleanupTile) -> np.ndarray:
            return np.empty(0, int)

        def select(self, tile: CleanupTile, candidates: np.ndarray, *, budget: int) -> list[int]:
            return []

        def capture(self, selected: list[int], tile: CleanupTile, owners: np.ndarray) -> tuple:
            self.lower = tile.context_lower
            return _batch()

    index = Rays()

    def kernel(
        hu: np.ndarray,
        claimed: np.ndarray,
        spacing: np.ndarray,
        rays: tuple[PreparedRay, ...],
        config: object,
        *,
        coordinates: np.ndarray,
    ) -> LocalEvidence:
        dense = hu > 300
        z = np.arange(hu.shape[0]) + index.lower[0]
        strong = dense & ((z >= 4) & (z < 7))[:, None, None]
        zero = np.zeros(hu.shape, bool)
        reference = np.full(hu.shape, 200, np.float32)
        return LocalEvidence(
            anchor=zero,
            component=dense,
            distribution=strong,
            distribution_weak=dense,
            ray=zero,
            ct_body_envelope=dense,
            graph_certified=strong,
            distribution_known=claimed,
            graph_normal_support=~dense,
            ray_covered=zero,
            reference_hu=reference,
        )

    monkeypatch.setattr(cleanup, "compute_local_evidence", kernel)
    config = EvidenceConfig()
    source = SourceVolume(hu, np.ones(shape, bool), owners, np.ones(3))
    evidence = cleanup.collect_source_evidence(
        source, cast(SourceRays, index), CleanupRecipe(config, SamplingConfig())
    )
    removed = fuse_source_evidence(source, evidence, config).removal
    assert removed[5, 5, 5]
    assert removed[80, 5, 5], (
        "growth must cross contexts that cannot observe the original strong seed"
    )
    np.testing.assert_array_equal(removed, hu > 300)


def _evidence() -> tuple[np.ndarray, np.ndarray, dict, dict]:
    shape = (18, 24, 24)
    body = np.zeros(shape, bool)
    body[8:11, 9:12, 8:18] = True
    certified = np.zeros(shape, bool)
    # A coherent seed spans an owner seam at x11. Growth crosses a tile seam at x12.
    certified[8:11, 9:12, 10:13] = True
    hu = np.where(body, 500, 200).astype(np.float32)
    masks = {
        "anchor": np.zeros(shape, bool),
        "component": body.copy(),
        "distribution": certified,
        "distribution_weak": body.copy(),
        "ray": np.zeros(shape, bool),
    }
    features = {
        "graph_certified": certified.copy(),
        "graph_reference_hu": np.full(shape, 200, np.float32),
        "distribution_known": np.ones(shape, bool),
        "graph_normal_support": ~certified,
        "ct_body_envelope": body,
    }
    # This matches the final dense-fusion normal rule, which excludes HU-dense voxels.
    flags = np.zeros(shape, np.uint16)
    for key, bit in EVIDENCE_BITS.items():
        value = masks.get(key, features.get(key))
        if value is not None:
            if key == "graph_normal_support":
                value = np.logical_and(value, ~body)
            flags[value] |= bit
    return hu, flags, masks, features


def test_sparse_complete_seed_qualification_and_global_growth_match_shared_dense_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hu, flags, _masks, features = _evidence()
    config = EvidenceConfig()
    expected = features["ct_body_envelope"]
    assert expected.any()
    # The full-source path must never request a volume-sized coordinate grid.
    native_indices = np.indices

    def bounded_indices(shape: tuple, *args: Any, **kwargs: Any) -> np.ndarray:
        assert tuple(shape) != hu.shape, "source-sized dense coordinate allocation"
        return native_indices(shape, *args, **kwargs)

    monkeypatch.setattr(cleanup.np, "indices", bounded_indices)
    source = SourceVolume(hu, np.ones(hu.shape, bool), np.zeros(hu.shape, np.int16), np.ones(3))
    result = fuse_source_evidence(
        source, SourceEvidence(flags, features["graph_reference_hu"], {}), config
    )
    actual, receipt = result.removal, result.counts
    np.testing.assert_array_equal(actual, expected)
    assert actual[9, 10, 11] and actual[9, 10, 16]
    assert receipt["growth_added"] > 0
    assert receipt["combined_remove"] == int(actual.sum())


def test_real_owner_contexts_clean_material_on_both_sides_of_a_native_tile_seam() -> None:
    from scipy.ndimage import map_coordinates
    from vessel_rays.lattice import ray_positions_fixed

    y, x = np.meshgrid(np.arange(48) - 24, np.arange(48) - 24, indexing="ij")
    label = np.broadcast_to(y * y + x * x <= 64, (72, 48, 48)).copy()
    owners = np.where(label, 0, -1).astype(np.int16)
    hu = np.where(label, 200, 40).astype(np.float32)
    hu[30:54, 17:22, 21:27] = 480
    origins = np.asarray([[z, yy, 24] for z in range(18, 60, 2) for yy in range(22, 27)]) * 65536
    steps = np.tile([0, 0, 32768], (len(origins), 1))
    profiles, targets = [], []
    for origin, step in zip(origins, steps, strict=True):
        positions = ray_positions_fixed(origin, step, 40)
        voxels = round_fixed_to_voxel(positions)
        inside = label[tuple(voxels.T)]
        first_exit = int(np.flatnonzero(~inside)[0])
        profiles.append(map_coordinates(hu, (positions / 65536).T, order=1))
        targets.append(np.arange(40) < first_exit)
    archive = {
        "ray_origin_zyx_fp": origins,
        "ray_step_zyx_fp": steps,
        "ray_branch_idx": np.zeros(len(origins), np.int32),
        "ray_origin_hu": np.full(len(origins), 200),
        "ray_lattice_scale": 65536,
        "offsets": np.arange(len(origins) + 1) * 40,
        "hu_flat": np.asarray(profiles).ravel(),
        "gt_flat": np.asarray(targets).ravel(),
    }
    spacing = np.asarray([0.5] * 3)
    recipe = load_recipe()
    source = SourceVolume(hu, label, owners, spacing)
    evidence = cleanup.collect_source_evidence(
        source, SourceRays(read_ray_samples(archive), spacing), recipe
    )
    result = fuse_source_evidence(source, evidence, recipe.algorithm)
    removed, counts, coverage = result.removal, result.counts, evidence.coverage
    assert removed[:42].any() and removed[42:].any()
    assert not (removed & ~label).any()
    assert counts["combined_remove"] > 0
    assert coverage["owned_foreground"] == int(label.sum())
    assert coverage["foreground_tiles"] == 2


def _batch(reference: float = 200) -> tuple[PreparedRay, ...]:
    return (
        PreparedRay(
            hu=np.zeros(1),
            voxels=np.zeros((1, 3), int),
            inside=np.ones(1, bool),
            gt_exit=1,
            origin=(0, 0, 0),
            origin_inside=True,
            origin_hu=reference,
        ),
    )


@pytest.mark.parametrize("spacing", [(0.5, 0.546875, 0.546875), (0.7, 0.81, 1.3)])
@pytest.mark.parametrize("z_start", [0, 8, 15])
def test_owner_crop_preserves_every_local_evidence_field(spacing, z_start):
    from dataclasses import fields, replace

    from vessel_calcium_cleanup._agreement import compute_local_evidence
    from vessel_calcium_cleanup._sampling import owner_tile

    shape = (24, 24, 24)
    claimed = np.zeros(shape, bool)
    claimed[z_start : z_start + 9, 8:17, 8:17] = True
    hu = np.where(claimed, 200.0, 40.0).astype(np.float32)
    hu[z_start : z_start + 9, 8:17, 14:17] = 900.0
    rays = []
    for y in [11, 12]:
        points = np.column_stack(
            (np.full(24, z_start + 4), np.full(24, y), np.rint(8 + np.arange(1, 25) / 2))
        ).astype(int)
        prefix = int(np.flatnonzero(~claimed[tuple(points.T)])[0])
        rays.append(
            PreparedRay(
                hu=hu[tuple(points.T)],
                voxels=points,
                inside=np.ones(24, bool),
                gt_exit=prefix,
                origin=((z_start + 4) * 65536, y * 65536, 8 * 65536),
                origin_inside=True,
                origin_hu=200.0,
            )
        )
    recipe = load_recipe()
    spacing = np.asarray(spacing)
    full = compute_local_evidence(
        hu,
        claimed,
        spacing,
        tuple(rays),
        recipe.algorithm,
        coordinates=np.indices(shape).reshape(3, -1).T,
    )
    tile = CleanupTile(np.zeros(3, int), np.full(3, 24), np.zeros(3, int), np.full(3, 24))
    cropped_tile = owner_tile(tile, claimed, recipe.algorithm.graph.cell_stride)
    bounds = cropped_tile.context
    offset = cropped_tile.context_lower
    cropped_rays = tuple(
        replace(
            ray,
            voxels=ray.voxels - offset,
            inside=np.all(
                (ray.voxels >= offset) & (ray.voxels < cropped_tile.context_upper), axis=1
            ),
        )
        for ray in rays
    )
    crop_mask = np.ascontiguousarray(claimed[bounds])
    coordinates = np.indices(crop_mask.shape).reshape(3, -1).T + offset
    actual = compute_local_evidence(
        hu[bounds], crop_mask, spacing, cropped_rays, recipe.algorithm, coordinates=coordinates
    )
    assert full.anchor.any() and full.ct_body_envelope.any()
    for field in fields(LocalEvidence):
        np.testing.assert_array_equal(
            getattr(actual, field.name), getattr(full, field.name)[bounds]
        )


def _reference_selection(archive: dict, tile: CleanupTile, budget: int) -> list[int]:
    groups = defaultdict(list)
    for row, (origin, step) in enumerate(
        zip(archive["ray_origin_zyx_fp"], archive["ray_step_zyx_fp"], strict=True)
    ):
        points = round_fixed_to_voxel(ray_positions_fixed(origin, step, 16))
        hits = int(np.all((points >= tile.lower) & (points < tile.upper), axis=1).sum())
        if hits:
            groups[tuple(origin)].append((-hits, row))
    ranked = sorted((sorted(rows) for rows in groups.values()), key=lambda rows: rows[0])
    return [
        rows[rank][1]
        for rank in range(max(map(len, ranked)))
        for rows in ranked
        if rank < len(rows)
    ][:budget]
