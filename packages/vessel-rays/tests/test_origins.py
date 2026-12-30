"""Branch ownership and the ray origins planned on owned centerlines."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest
from vessel_rays.branches import bounding_box, compute_branch_volume
from vessel_rays.origins import OriginRays, iter_origin_chunks, join_origin_rays, plan_origins

UNIT = (1.0, 1.0, 1.0)


def test_every_foreground_voxel_belongs_to_its_nearest_path() -> None:
    foreground = np.zeros((30, 30, 30), dtype=bool)
    foreground[15, 10:20, 15] = foreground[15, 15, 10:20] = True

    owners = compute_branch_volume(
        foreground, [np.array([[15, 10, 15], [15, 19, 15]]), np.array([[15, 15, 10], [15, 15, 19]])]
    )

    assert owners.dtype == np.int16
    assert owners[15, 12, 15] == 0 and owners[15, 15, 12] == 1
    np.testing.assert_array_equal(owners >= 0, foreground)


def test_ownership_uses_physical_distance_on_thick_slices() -> None:
    foreground = np.ones((3, 1, 5), dtype=bool)
    paths = [np.array([[0, 0, 0], [0, 0, 1]]), np.array([[2, 0, 4], [2, 0, 3]])]

    assert compute_branch_volume(foreground, paths)[0, 0, 4] == 1
    assert compute_branch_volume(foreground, paths, (5.0, 0.5, 0.5))[0, 0, 4] == 0


def test_masks_without_voxels_or_paths_have_no_owner() -> None:
    empty = np.zeros((4, 5, 6), dtype=bool)
    assert bounding_box(empty) == (slice(0, 0),) * 3
    assert (compute_branch_volume(~empty, []) == -1).all()
    assert (compute_branch_volume(empty, [np.ones((1, 3))]) == -1).all()


@pytest.mark.parametrize("origin,expected", [(1.5, False), (2.5, False), (3.5, True)])
def test_origin_admission_rounds_ties_to_the_even_voxel(origin: float, expected: bool) -> None:
    foreground = np.zeros((8, 8, 8), bool)
    foreground[3, 3, 4] = True
    owners = np.where(foreground, 0, -1)

    plan = plan_origins(
        np.zeros((8, 8, 8), np.float32),
        foreground,
        owners,
        [np.array([[3, 3, origin]])],
        UNIT,
        sample_spacing_mm=1.0,
        short_branch_fallback=False,
    )

    assert bool(plan.origins) is expected


def test_short_path_falls_back_to_its_owned_vertex() -> None:
    owners = np.ones((8, 8, 8), np.int16)
    owners[3, 3, 2] = 0
    paths = [np.array([[3, 3, 1], [3, 3, 2], [3, 4, 3]])]

    def plan(fallback: bool):
        return plan_origins(
            np.zeros(owners.shape, np.float32),
            owners >= 0,
            owners,
            paths,
            (0.25, 0.25, 0.25),
            sample_spacing_mm=1.0,
            short_branch_fallback=fallback,
        )

    assert not plan(False).origins
    (origin,) = plan(True).origins
    np.testing.assert_array_equal(origin.position_zyx, [3, 3, 2])
    assert plan(True).counts["short_branch_fallback_origins"] == 1


def test_chunk_size_changes_neither_rays_nor_their_order() -> None:
    shape = (8, 8, 16)
    plan = plan_origins(
        np.zeros(shape, np.float32),
        np.ones(shape, bool),
        np.zeros(shape, np.int16),
        [np.array([[4, 4, 2], [4, 4, 12]])],
        UNIT,
        sample_spacing_mm=1.0,
    )

    def rays(chunk_rays: int) -> list[OriginRays]:
        return list(
            iter_origin_chunks(plan.origins, UNIT, num_rays=8, step_mm=0.25, chunk_rays=chunk_rays)
        )

    narrow = rays(5)
    assert {len(chunk.lattice) for chunk in narrow[:-1]} == {5}
    (whole,) = rays(4096)
    assert len(whole.lattice) == 8 * len(plan.origins)
    for field in fields(OriginRays):
        np.testing.assert_array_equal(
            getattr(join_origin_rays(narrow), field.name), getattr(whole, field.name)
        )
