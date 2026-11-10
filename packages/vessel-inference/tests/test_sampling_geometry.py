"""Serving preparation and the shared planner follow the v6 training contract."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from ray_patch_inference.constants import NUM_RAYS, V6_RAY_GEOMETRY
from ray_patch_inference.geometry import RayGeometryConfig
from ray_patch_inference.planning import (
    V6_PATCH_SETTINGS,
    PatchPlan,
    PatchSettings,
    build_patch_plans,
)
from ray_patch_inference.preparation import (
    PolylineOutsideVolume,
    RayContext,
    prepare_ray_context,
    require_polylines_inside,
)
from vessel_rays.geometry import FIXED_POINT_SCALE, MIN_RAY_SAMPLES
from vessel_rays.lattice import fixed_to_float, inside_volume, round_fixed_to_voxel
from vessel_rays.polylines import sample_polylines
from vessel_rays.sampling import physical_lengths


def _dense(patch_size: int = 48, gather: int = 0) -> PatchSettings:
    return PatchSettings(patch_size, None, 0, gather)


def _sparse(
    overlap: float, patch_size: int = 48, context: int = 0, gather: int = 0
) -> PatchSettings:
    return PatchSettings(patch_size, overlap, context, gather)


def test_preparation_uses_max_spacing_q16_positions_and_float32_origin_hu() -> None:
    z, y, x = np.indices((24, 24, 24))
    volume = (100 + 40 * z + 2 * y + x * 0.25).astype(np.float32)
    paths = [np.array([[12.123456, 12, 12.1], [12.123456, 12, 16.8]])]
    spacing = (0.8, 0.5, 0.5)
    context = prepare_ray_context(
        paths, volume, RayGeometryConfig(8, 1.5, 0.1, 1, 0.25, 2), spacing
    )
    assert len(context.sample_positions) == 4
    for sample, rows in enumerate(context.sample_ray_indices):
        origin_fp = context.ray_lattice_fp[rows, :3]
        np.testing.assert_array_equal(origin_fp, np.repeat(origin_fp[:1], 8, axis=0))
        np.testing.assert_array_equal(
            context.sample_positions[sample], fixed_to_float(origin_fp[0])
        )
        assert context.sample_hu[sample] == context.ray_origin_hu[rows[0]]
    samples = sample_polylines(paths, volume, 1, spacing)
    expected_hu = np.asarray([s["initial_hu"] for s in samples], dtype=np.float32)
    np.testing.assert_array_equal(context.ray_origin_hu, np.repeat(expected_hu, 8))
    assert context.ray_lattice_fp.dtype == np.int32
    assert context.ray_origin_hu.dtype == np.float32


def test_preparation_drops_outside_origins_short_rays_and_empty_origins() -> None:
    volume = np.zeros((6, 6, 6), dtype=np.float32)
    geometry = V6_RAY_GEOMETRY
    # Origins at z = -1.3, -0.3, 0.7, 1.7 and 2.7: the first rounds outside the volume.
    context = prepare_ray_context([[[-1.3, 3, 3], [2.7, 3, 3]]], volume, geometry, (1, 1, 1))
    voxels = round_fixed_to_voxel(context.ray_lattice_fp[:, :3])
    assert inside_volume(voxels, volume.shape).all()
    lengths = physical_lengths(context.ray_lattice_fp, volume.shape, 120, FIXED_POINT_SCALE)
    assert lengths.min() >= MIN_RAY_SAMPLES
    np.testing.assert_allclose(context.sample_positions[:, 0], [-0.3, 0.7, 1.7, 2.7], atol=1e-4)
    counts = [len(rows) for rows in context.sample_ray_indices]
    # Rays below z = -0.5 within two 0.25 mm steps are dropped near the face.
    assert 0 < counts[0] < NUM_RAYS and counts[1:] == [NUM_RAYS] * 3
    assert np.concatenate(context.sample_ray_indices).tolist() == list(range(context.n_rays))
    # Every 0.5-voxel step pair leaves a single voxel, so its origin keeps no ray.
    empty = prepare_ray_context(
        [[[0.0, 0, 0], [0.0, 0, 0]]], np.zeros((1, 1, 1), np.float32), geometry, (0.5, 0.5, 0.5)
    )
    assert empty.n_rays == 0 and empty.sample_positions.shape == (0, 3)
    assert empty.sample_ray_indices == [] and len(empty.sample_hu) == 0


@pytest.mark.parametrize(
    "vertex,inside",
    [(-0.5, True), (-0.5 - 1 / FIXED_POINT_SCALE, False), (3.4, True), (3.5, False)],
)
def test_polyline_vertices_must_round_inside_the_volume(vertex: float, inside: bool) -> None:
    polylines = [[[1.0, 1, 1], [1.0, 1, 2]], [[1.0, 1, 1], [vertex, 1, 1]]]
    if inside:
        require_polylines_inside(polylines, (4, 4, 4))
    else:
        with pytest.raises(PolylineOutsideVolume, match="Polyline 1"):
            require_polylines_inside(polylines, (4, 4, 4))


def test_v6_settings_are_the_training_recipe_values() -> None:
    assert V6_PATCH_SETTINGS == PatchSettings(48, 0.5, 12, 1)
    assert (V6_PATCH_SETTINGS.core_size, V6_PATCH_SETTINGS.gather_size) == (24, 50)
    dense = replace(V6_PATCH_SETTINGS, overlap=None)
    assert dense.context_margin_voxels == 12 and dense.gather_margin_voxels == 1


@pytest.mark.parametrize("overlap", [None, 0.5])
def test_patch_plans_preserve_branch_identity_and_same_branch_gathers(
    overlap: float | None,
) -> None:
    positions = np.array([[1.9, 2.1, 3.7], [2.9, 2.1, 3.7], [1.9, 2.1, 3.7]])
    context = RayContext(
        np.zeros(6, dtype=np.float32),
        np.zeros((6, 6), dtype=np.int32),
        positions,
        np.array([0, 0, 2], dtype=np.int32),
        np.array([-12.3, 100, 9]),
        [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])],
    )
    paths = [positions[:2], np.empty((0, 3)), positions[2:]]
    plans = build_patch_plans(context, PatchSettings(4, overlap, 0, 0), polylines_zyx=paths)
    assert [p.branch_id for p in plans] == ([0, 0, 2] if overlap is None else [0, 2])
    for plan in plans:
        np.testing.assert_array_equal(plan.center_zyx, [1, 2, 3] if plan.h0 != 100 else [2, 2, 3])
        np.testing.assert_array_equal(
            plan.ray_indices, [0, 1, 2, 3] if plan.branch_id == 0 else [4, 5]
        )
    assert plans[0].h0 == 12.3
    assert PatchPlan(np.zeros(3), np.array([], dtype=np.int64), 1).branch_id == 0


def _planner_context(positions: np.ndarray, branches: np.ndarray | None = None) -> RayContext:
    count = len(positions)
    return RayContext(
        np.zeros(count * 2, dtype=np.float32),
        np.zeros((count * 2, 6), dtype=np.int32),
        positions,
        np.zeros(count, dtype=np.int32) if branches is None else branches,
        np.arange(1, count + 1, dtype=np.float64),
        [np.array([index * 2, index * 2 + 1]) for index in range(count)],
    )


@pytest.mark.parametrize(
    "overlap,nominal",
    [
        (0.0, [0, 48, 96, 100]),
        (0.25, [0, 36, 72, 100]),
        (0.5, [0, 24, 48, 72, 96, 100]),
        (0.9, list(range(0, 101, 4))),
    ],
)
def test_context_core_preserves_nominal_stride_and_adds_only_existing_centers(
    overlap: float, nominal: list[int]
) -> None:
    positions = np.column_stack([np.arange(101), np.zeros((101, 2))])
    context = _planner_context(positions)
    plain = build_patch_plans(context, _sparse(overlap))
    assert [int(plan.center_zyx[0]) for plan in plain] == nominal
    inner = build_patch_plans(context, _sparse(overlap, context=12))
    assert set(nominal) <= {int(plan.center_zyx[0]) for plan in inner}
    for plan in inner:
        np.testing.assert_array_equal(plan.center_zyx, positions[int(plan.h0) - 1])
    if overlap >= 0.5:
        assert [int(plan.center_zyx[0]) for plan in inner] == nominal


def test_inner_core_matches_independent_smaller_box_selection_with_full_width_gathers() -> None:
    straight = np.column_stack([np.arange(41), np.zeros((41, 2))])
    curved = np.column_stack([np.arange(51), 0.25 * np.arange(51), np.zeros(51)]) + 0.375
    positions = np.concatenate([straight, curved])
    context = _planner_context(positions, np.repeat([0, 2], [len(straight), len(curved)]))
    paths = [straight, np.empty((0, 3)), curved]
    baseline = build_patch_plans(context, _sparse(0.5), polylines_zyx=paths)
    core = build_patch_plans(context, _sparse(0.0, 24), polylines_zyx=paths)
    actual = build_patch_plans(context, _sparse(0.5, context=12), polylines_zyx=paths)
    dense = {plan.h0: plan for plan in build_patch_plans(context, _dense())}
    assert sum(plan.branch_id == 0 for plan in baseline) == 1
    assert sum(plan.branch_id == 0 for plan in actual) == 3
    assert [plan.h0 for plan in actual] == [plan.h0 for plan in core]
    for plan in actual:
        reference = dense[plan.h0]
        np.testing.assert_array_equal(plan.center_zyx, reference.center_zyx)
        np.testing.assert_array_equal(plan.ray_indices, reference.ray_indices)
        assert plan.branch_id == reference.branch_id
        owners = context.sample_edges[plan.ray_indices // 2]
        assert np.all(owners == plan.branch_id)


@pytest.mark.parametrize("gather_margin", [0, 1, 2, 8])
def test_dense_context_is_unchanged_and_explicit_gather_matches_wider_native_box(
    gather_margin: int,
) -> None:
    positions = np.column_stack([np.arange(65) + 0.25, np.zeros((65, 2))])
    context = _planner_context(positions)
    expected = build_patch_plans(context, _dense(48 + 2 * gather_margin))
    actual = build_patch_plans(context, PatchSettings(48, None, 12, gather_margin))
    assert len(actual) == len(positions)
    for plan, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(plan.center_zyx, reference.center_zyx)
        np.testing.assert_array_equal(plan.ray_indices, reference.ray_indices)
        assert plan.h0 == reference.h0


@pytest.mark.parametrize("gather_margin", [1, 2, 8])
def test_wider_sparse_gather_keeps_core_centers_and_matches_dense_origin_geometry(
    gather_margin: int,
) -> None:
    positions = np.column_stack([np.arange(101) + 0.375, np.zeros((101, 2))])
    context = _planner_context(positions)
    baseline = build_patch_plans(context, _sparse(0.5, context=12))
    plans = build_patch_plans(context, _sparse(0.5, context=12, gather=gather_margin))
    dense = {plan.h0: plan for plan in build_patch_plans(context, _dense(48 + 2 * gather_margin))}
    assert [plan.h0 for plan in plans] == [plan.h0 for plan in baseline]
    for plan, original in zip(plans, baseline, strict=True):
        np.testing.assert_array_equal(plan.center_zyx, original.center_zyx)
        np.testing.assert_array_equal(plan.ray_indices, dense[plan.h0].ray_indices)
        assert set(original.ray_indices) <= set(plan.ray_indices)


def test_gather_halo_uses_continuous_center_and_signed_half_open_boundaries() -> None:
    unit = 1 / FIXED_POINT_SCALE
    positions = np.array(
        [
            [-0.5, 0, 0],
            [-3.5, 0, 0],
            [2.5 - unit, 0, 0],
            [2.5, 0, 0],
            [-3.5 - unit, 0, 0],
            [-0.5, 0, 0],
        ]
    )
    context = _planner_context(positions, np.array([0, 0, 0, 0, 0, 1], dtype=np.int32))
    plans = build_patch_plans(context, _dense(4, gather=1))
    np.testing.assert_array_equal(plans[0].center_zyx, [0, 0, 0])
    np.testing.assert_array_equal(plans[0].ray_indices, np.arange(6))
    np.testing.assert_array_equal(plans[-1].ray_indices, [10, 11])


@pytest.mark.parametrize(
    "endpoint,covered",
    [
        (-12.0, True),
        (12.0 - 1 / FIXED_POINT_SCALE, True),
        (12.0, False),
        (-12.0 - 1 / FIXED_POINT_SCALE, False),
    ],
)
def test_sparse_core_endpoint_coverage_uses_existing_origins_and_half_open_output_box(
    endpoint: float, covered: bool
) -> None:
    context = _planner_context(np.array([[0.0, 0, 0]]))
    path = [np.array([[0.0, 0, 0], [endpoint, 0, 0]])]
    assert len(build_patch_plans(context, _sparse(0.5), polylines_zyx=path)) == 1
    if covered:
        plans = build_patch_plans(context, _sparse(0.5, context=12), polylines_zyx=path)
        assert len(plans) == 1
        np.testing.assert_array_equal(plans[0].center_zyx, [0, 0, 0])
    else:
        with pytest.raises(ValueError, match="endpoint cannot be covered"):
            build_patch_plans(context, _sparse(0.5, context=12), polylines_zyx=path)


@pytest.mark.parametrize("value", [-1, 0.5, 1.0, True, float("nan"), float("inf"), "1", None])
@pytest.mark.parametrize("name", ["patch_size", "context_margin_voxels", "gather_margin_voxels"])
def test_planner_sizes_require_nonnegative_integers(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        replace(V6_PATCH_SETTINGS, **{name: cast(int, value)})


@pytest.mark.parametrize("overlap", [-0.1, 1.0, float("nan"), float("inf")])
def test_planner_overlap_must_lie_in_the_unit_interval(overlap: float) -> None:
    with pytest.raises(ValueError, match="overlap"):
        replace(V6_PATCH_SETTINGS, overlap=overlap)


def test_context_margin_retains_at_least_two_voxels_for_truncated_centers() -> None:
    context = _planner_context(np.array([[0.9, -0.9, 0.0]]))
    assert len(build_patch_plans(context, _sparse(0.5, context=23))) == 1
    with pytest.raises(ValueError, match="at least two voxels"):
        _sparse(0.5, context=24)
