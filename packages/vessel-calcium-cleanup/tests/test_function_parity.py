"""Independent bounded oracles for changed integer and statistical operations."""

import numpy as np
import pytest
from vessel_calcium_cleanup import RaySamples, load_recipe
from vessel_calcium_cleanup._graph import _cell_statistics
from vessel_calcium_cleanup._hu import BIN_EDGES, cell_of
from vessel_calcium_cleanup._sampling import SourceRays
from vessel_calcium_cleanup._types import CleanupTile
from vessel_rays.lattice import round_fixed_to_voxel


def _packed_rays(
    origins: np.ndarray,
    steps: np.ndarray,
    offsets: np.ndarray,
    positive_prefix: np.ndarray,
    scale: int = 65536,
) -> RaySamples:
    """Validated rays whose HU and owners play no part in the operation under test."""
    return RaySamples(
        origins,
        steps,
        offsets,
        np.zeros(len(positive_prefix), np.float32),
        positive_prefix,
        np.zeros(len(origins), np.int32),
        np.zeros(len(origins), np.float32),
        scale,
    )


class _IndexGeometry(RaySamples):
    """Ray geometry for oracles of private index methods, which read no packed samples."""

    def __post_init__(self) -> None:
        """Accept stationary rays: the geometric oracles cover them, the packed contract not."""


def _index_geometry(origins: np.ndarray, steps: np.ndarray, scale: int = 65536) -> RaySamples:
    count = len(origins)
    empty = np.zeros(count, np.float32)
    return _IndexGeometry(
        origins,
        steps,
        np.arange(count + 1),
        empty,
        empty,
        np.zeros(count, np.int32),
        empty,
        scale,
    )


def test_empty_origin_index_has_no_candidates():
    samples = _packed_rays(
        np.empty((0, 3), np.int32),
        np.empty((0, 3), np.int32),
        np.array([0], np.int64),
        np.empty(0, np.uint8),
    )
    index = SourceRays(samples, np.ones(3))
    tile = CleanupTile(np.zeros(3, int), np.ones(3, int), np.zeros(3, int), np.ones(3, int))
    np.testing.assert_array_equal(index.candidates(tile), np.empty(0, np.int64))


def test_origin_group_bounds_preserve_candidate_order():
    rng = np.random.default_rng(419)
    count, length = 128, 32
    origins = np.repeat(rng.integers(-12, 13, (16, 3)) * 32768, 8, axis=0)
    steps = rng.integers(-2, 3, (count, 3)) * 32768
    steps[~steps.any(axis=1), 0] = 32768
    prefix = rng.integers(0, length + 1, count)
    samples = _packed_rays(
        origins,
        steps,
        np.arange(count + 1) * length,
        (np.arange(length) < prefix[:, None]).ravel(),
    )
    index = SourceRays(samples, np.array([0.5, 0.81, 1.3]))
    for _ in range(16):
        lower = rng.integers(-10, 10, 3)
        upper = lower + rng.integers(1, 8, 3)
        tile = CleanupTile(lower, upper, lower, upper)
        center = (lower + upper - 1) / 2
        radius = np.linalg.norm((upper - lower) * index.spacing / 2) + index.reach_mm
        groups = index.tree.query_ball_point(center * index.spacing, np.nextafter(radius, np.inf))
        rows = np.concatenate(
            [index.order[index.group_offsets[g] : index.group_offsets[g + 1]] for g in groups]
        )
        expected = rows[
            (index.prefix[rows] > 0)
            & np.all(
                (index.prefix_upper[rows] >= lower) & (index.prefix_lower[rows] < upper), axis=1
            )
        ]
        np.testing.assert_array_equal(index.candidates(tile), expected)


def test_candidate_geometry_matches_complete_geometry_at_candidates():
    from dataclasses import fields

    from vessel_calcium_cleanup._geometry import ComponentGeometry, component_geometry
    from vessel_calcium_cleanup._types import SparseROI

    rng = np.random.default_rng(933)
    coordinates = np.indices((12, 13, 14)).reshape(3, -1).T
    for density in [0, 0.01, 0.15, 0.5, 1]:
        candidate = rng.random(len(coordinates)) < density
        lumen = (rng.random(len(coordinates)) < 0.3) & ~candidate
        roi = SparseROI(coordinates, candidate, np.zeros(len(candidate)), lumen, np.ones(3))
        expected = component_geometry(roi)
        actual = component_geometry(roi, candidate_bounds=True)
        for field in fields(ComponentGeometry):
            np.testing.assert_array_equal(
                getattr(actual, field.name)[candidate], getattr(expected, field.name)[candidate]
            )


def test_chunked_ray_index_matches_full_numeric_operations():
    rng = np.random.default_rng(515)
    lengths = rng.integers(1, 13, 2051)
    prefix = rng.integers(0, lengths + 1)
    offsets = np.r_[0, np.cumsum(lengths)]
    origins = rng.integers(-12 * 65536, 12 * 65536, (len(lengths), 3), dtype=np.int64)
    steps = rng.integers(-65536, 65537, origins.shape, dtype=np.int64)
    samples = _packed_rays(
        origins,
        steps,
        offsets,
        np.concatenate([np.arange(n) < p for n, p in zip(lengths, prefix)]),
    )
    spacing = np.array([0.5, 0.546875, 0.546875])
    actual = SourceRays(samples, spacing)
    np.testing.assert_array_equal(actual.prefix, prefix)
    first = round_fixed_to_voxel(origins + steps)
    last = round_fixed_to_voxel(origins + steps * prefix[:, None])
    np.testing.assert_array_equal(actual.prefix_lower, np.minimum(first, last))
    np.testing.assert_array_equal(actual.prefix_upper, np.maximum(first, last))
    assert actual.reach_mm == np.max(np.linalg.norm(steps / 65536 * spacing, axis=1) * prefix)


def test_numeric_origin_deduplication_matches_set_witnesses():
    from collections import defaultdict

    from vessel_calcium_cleanup._agreement import distinct_origin_votes

    rng = np.random.default_rng(928)
    shape = (4, 5, 6)
    label = rng.random(shape) < 0.7
    contacts = [(rng.integers(0, shape, (16, 3)), (row % 8, 0, 0)) for row in range(128)]
    expected = defaultdict(set)
    for points, origin in contacts:
        for point in points:
            if label[tuple(point)]:
                expected[np.ravel_multi_index(point, shape)].add(origin)
    indices, counts = distinct_origin_votes(contacts, shape, label)
    np.testing.assert_array_equal(indices, sorted(expected))
    np.testing.assert_array_equal(counts, [len(expected[i]) for i in sorted(expected)])
    empty_indices, empty_counts = distinct_origin_votes([], shape, label)
    assert not len(empty_indices) and not len(empty_counts)


def test_sparse_growth_matches_dense_propagation():
    from scipy import ndimage
    from vessel_calcium_cleanup._fusion import _growth_indices

    rng = np.random.default_rng(71)
    shape = (8, 9, 10)
    for density in (0.0, 0.02, 0.4, 1.0):
        for _ in range(12):
            allowed = rng.random(shape) < density
            seeds = rng.random(shape) < 0.01
            expected = ndimage.binary_propagation(
                seeds, structure=np.ones((3, 3, 3), bool), mask=allowed | seeds
            )
            actual = _growth_indices(np.flatnonzero(allowed), np.flatnonzero(seeds), shape)
            np.testing.assert_array_equal(actual, np.flatnonzero(expected))
    np.testing.assert_array_equal(_growth_indices(np.array([0]), np.array([], int), shape), [])


def test_native_connectivity_matches_dense_labels():
    from scipy import ndimage
    from vessel_calcium_cleanup._components import sparse_components

    rng = np.random.default_rng(124)
    shape = (16, 17, 18)
    for density in (0.005, 0.1, 0.5, 1.0):
        mask = rng.random(shape) < density
        indices = np.flatnonzero(mask)
        expected, _ = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
        np.testing.assert_array_equal(sparse_components(indices, shape), expected[mask] - 1)


def test_flag_extraction_preserves_chunk_boundaries_and_noncontiguous_input():
    from vessel_calcium_cleanup._fusion import _seed_and_growth_indices
    from vessel_calcium_cleanup._types import EVIDENCE_BITS as bits

    flags = np.zeros((2, 2, 262145), np.uint16).transpose(0, 2, 1)
    strong = bits["component"] | bits["distribution"] | bits["graph_certified"]
    chosen = [0, 1048575, 1048576, 1048579]
    flags.flat[chosen] = strong | bits["ct_body_envelope"] | bits["ray"]
    flags.flat[1048576] |= bits["anchor"]
    seeds, growth = _seed_and_growth_indices(flags)
    np.testing.assert_array_equal(seeds, [0, 1048575, 1048579])
    np.testing.assert_array_equal(growth, seeds)


def test_fusion_grows_only_from_qualified_component():
    from vessel_calcium_cleanup import SourceVolume
    from vessel_calcium_cleanup._fusion import fuse_source_evidence
    from vessel_calcium_cleanup._types import EVIDENCE_BITS as bits
    from vessel_calcium_cleanup._types import SourceEvidence

    shape = (9, 9, 9)
    body = np.zeros(shape, bool)
    body[1:6, 1:6, 1:6] = True
    hu = np.where(body, 900.0, 200.0).astype(np.float32)
    hu[7, 7, 7] = 900.0
    source = SourceVolume(hu, np.ones(shape, bool), np.zeros(shape, np.int16), np.ones(3))
    flags = np.zeros(shape, np.uint16)
    flags[~body] = bits["graph_normal_support"]
    flags[body] = bits["ct_body_envelope"] | bits["distribution_weak"]
    flags[7, 7, 7] = bits["ct_body_envelope"] | bits["distribution_weak"]
    flags[1:4, 1:4, 1:4] |= bits["component"] | bits["distribution"] | bits["graph_certified"]
    result = fuse_source_evidence(
        source,
        SourceEvidence(flags, np.full(shape, 200.0, np.float32), {}),
        load_recipe().algorithm,
    )
    np.testing.assert_array_equal(result.removal, body)
    assert result.counts == {
        "certified_strong_seed": 27,
        "certified_seed_components": 1,
        "supported_seed_components": 1,
        "strong_core": 27,
        "combined_remove": 125,
        "growth_added": 98,
    }


@pytest.mark.parametrize("scale", [2, 4, 16, 65536])
def test_prefix_intervals_match_sample_enumeration(scale):
    rng = np.random.default_rng(72)
    index = SourceRays.__new__(SourceRays)
    for _ in range(8):
        index.prefix = rng.integers(0, 32, 32).astype(np.int32)
        index.samples = _index_geometry(
            rng.integers(-10 * scale, 10 * scale, (32, 3)),
            rng.integers(-scale, scale + 1, (32, 3)),
            scale,
        )
        lower = rng.integers(-10, 5, 3)
        upper = lower + rng.integers(1, 10, 3)
        tile = CleanupTile(lower, upper, lower, upper)
        times = np.arange(1, 32)
        points = round_fixed_to_voxel(
            index.samples.origins_zyx_fixed[:, None]
            + index.samples.steps_zyx_fixed[:, None] * times[None, :, None],
            scale,
        )
        expected = (
            np.all((points >= lower) & (points < upper), axis=2) & (times <= index.prefix[:, None])
        ).sum(axis=1)
        np.testing.assert_array_equal(index._prefix_hits(tile, np.arange(32)), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_grouped_statistics_match_numpy_per_cell(dtype):
    rng = np.random.default_rng(43)
    config = load_recipe().algorithm.graph
    for _ in range(12):
        values = rng.uniform(-250, 1300, 216).astype(dtype)
        values[: len(BIN_EDGES)] = BIN_EDGES
        assignment = rng.integers(0, 8, len(values))
        trusted = rng.random(len(values)) < 0.4
        # Include an untrusted cell and an empty cell.
        trusted[assignment == 0] = False
        actual = _cell_statistics(values, assignment, trusted, 9, config)
        histogram = np.zeros((9, len(BIN_EDGES) - 1), np.int64)
        median, mad = np.zeros(9, np.float32), np.zeros(9, np.float32)
        for cell in range(9):
            sample = values[assignment == cell]
            reference = values[(assignment == cell) & trusted]
            sample_reference = reference if len(reference) else sample
            histogram[cell] = np.histogram(sample, bins=BIN_EDGES)[0]
            if len(sample_reference):
                median[cell] = np.median(sample_reference)
                mad[cell] = max(np.median(np.abs(sample_reference - median[cell])), config.min_mad)
        for result, expected in zip(actual, (histogram, median, mad), strict=True):
            np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "coordinates", [np.empty((0, 3), int), np.array([[9, -3, 7], [-1, 8, 9], [9, -3, 7]])]
)
def test_scalar_cell_keys_preserve_lexicographic_order(coordinates):
    expected_blocks, expected_assignment = np.unique(coordinates // 6, axis=0, return_inverse=True)
    assignment, blocks = cell_of(coordinates, 6)
    np.testing.assert_array_equal(assignment, expected_assignment)
    np.testing.assert_array_equal(blocks, expected_blocks)


def test_odd_float32_median_does_not_add_identical_endpoints():
    values = np.full(3, np.finfo(np.float32).max, np.float32)
    _, median, mad = _cell_statistics(
        values, np.zeros(3, int), np.zeros(3, bool), 1, load_recipe().algorithm.graph
    )
    np.testing.assert_array_equal(median, [np.finfo(np.float32).max])
    np.testing.assert_array_equal(mad, [8.0])


def test_empty_prefix_batch():
    index = SourceRays.__new__(SourceRays)
    index.prefix = np.empty(0, np.int32)
    index.samples = _index_geometry(np.empty((0, 3), np.int32), np.empty((0, 3), np.int32))
    tile = CleanupTile(np.zeros(3, int), np.ones(3, int), np.zeros(3, int), np.ones(3, int))
    np.testing.assert_array_equal(index._prefix_hits(tile, np.empty(0, int)), np.empty(0, int))


@pytest.mark.parametrize("lengths", [[1, 2, 5], [5, 1, 2]])
def test_packed_capture_preserves_variable_lengths_and_signed_ties(lengths):
    from vessel_calcium_cleanup import RaySamples
    from vessel_rays.lattice import ray_positions_fixed

    origins = np.array([[0, 0, -32768], [0, 0, 65536], [0, 0, 512 * 65536 + 1]], np.int64)
    steps = np.tile([0, 0, 32768], (3, 1))
    offsets = np.r_[0, np.cumsum(lengths)]
    hu = np.arange(offsets[-1], dtype=np.float32)
    samples = RaySamples(
        origins,
        steps,
        offsets,
        hu,
        np.ones(len(hu), bool),
        np.zeros(3, np.int32),
        np.full(3, 200.0),
    )
    index = SourceRays(samples, np.ones(3))
    tile = CleanupTile(
        np.zeros(3, int), np.array([1, 1, 4]), np.array([0, 0, 1]), np.array([1, 1, 4])
    )
    rays = index.capture([2, 0, 1], tile, np.zeros((1, 1, 4), np.int16))
    for ray, row in zip(rays, [2, 0, 1], strict=True):
        expected = (
            round_fixed_to_voxel(ray_positions_fixed(origins[row], steps[row], lengths[row]))
            - tile.context_lower
        )
        np.testing.assert_array_equal(ray.voxels, expected)
        np.testing.assert_array_equal(ray.hu, hu[offsets[row] : offsets[row + 1]])
        np.testing.assert_array_equal(
            ray.inside, np.all((expected >= 0) & (expected < [1, 1, 3]), axis=1)
        )
        assert ray.origin_inside == (row != 2)
        assert ray.gt_exit == lengths[row]


def test_packed_capture_does_not_reject_unrelated_origin_length_extremes():
    from vessel_calcium_cleanup import RaySamples

    origins = np.array([[0, 0, np.iinfo(np.int64).max - 4], [0, 0, 0]], np.int64)
    samples = RaySamples(
        origins,
        np.tile([0, 0, 1], (2, 1)),
        np.array([0, 1, 6]),
        np.full(6, 200.0, np.float32),
        np.ones(6, bool),
        np.zeros(2, np.int32),
        np.full(2, 200.0),
    )
    index = SourceRays(samples, np.ones(3))
    tile = CleanupTile(np.zeros(3, int), np.ones(3, int), np.zeros(3, int), np.ones(3, int))
    rays = index.capture([0, 1], tile, np.zeros((1, 1, 1), np.int16))
    np.testing.assert_array_equal(rays[0].voxels, round_fixed_to_voxel(origins[:1] + [0, 0, 1]))
    np.testing.assert_array_equal(rays[1].voxels, np.zeros((5, 3), int))
    assert not rays[0].origin_inside and rays[1].origin_inside


def test_tangent_projection_preserves_original_surround_decisions():
    from vessel_calcium_cleanup._surfaces import _CENTROID_OFFSETS, _surrounds_center

    rng = np.random.default_rng(41)
    for _ in range(20):
        axes = np.linalg.qr(rng.normal(size=(64, 3, 3)))[0][:, :, :2]
        centroids = _CENTROID_OFFSETS * rng.uniform(0.1, 5, 3)
        valid = rng.random((64, len(centroids))) > 0.5
        projected = np.einsum("pi,nij->npj", centroids, axes)
        expected = []
        for selected, points in zip(valid, projected, strict=True):
            selected = selected & (np.linalg.norm(points, axis=1) > 1e-12)
            angles = np.sort(np.arctan2(points[selected, 1], points[selected, 0]))
            gaps = np.diff(np.r_[angles, angles[:1] + 2 * np.pi])
            expected.append(len(angles) >= 3 and gaps.max() < np.pi - 1e-8)
        np.testing.assert_array_equal(_surrounds_center(valid, centroids, axes), expected)


@pytest.mark.parametrize("budget", [0, 1, 7, 128])
def test_array_selection_matches_scalar_origin_round_robin(budget):
    from collections import defaultdict
    from itertools import islice

    rng = np.random.default_rng(221)
    for _ in range(6):
        index = SourceRays.__new__(SourceRays)
        group_ids = rng.integers(0, 8, 64)
        origins = np.column_stack((np.zeros(64, int), group_ids, np.zeros(64, int))) * 65536
        steps = np.column_stack(
            (np.zeros((64, 2), int), rng.choice([-32768, 4096, 8192, 32768], 64))
        )
        index.samples = _index_geometry(origins, steps)
        index.prefix = rng.integers(0, 121, 64).astype(np.int32)
        index.origin_of_ray = group_ids
        first = round_fixed_to_voxel(origins + steps)
        last = round_fixed_to_voxel(origins + steps * index.prefix[:, None])
        index.prefix_lower, index.prefix_upper = (
            np.minimum(first, last),
            np.maximum(first, last),
        )
        tile = CleanupTile(
            np.array([0, 0, 0]), np.array([1, 8, 8]), np.zeros(3, int), np.array([1, 8, 8])
        )
        candidates = rng.permutation(64)
        grouped = defaultdict(list)
        for row in candidates:
            times = np.arange(1, index.prefix[row] + 1)
            points = round_fixed_to_voxel(origins[row] + times[:, None] * steps[row])
            hits = np.all((points >= tile.lower) & (points < tile.upper), axis=1).sum()
            if hits:
                grouped[tuple(origins[row])].append((-int(hits), int(row)))
        ordered = sorted((sorted(rows) for rows in grouped.values()), key=lambda rows: rows[0])
        expected = list(
            islice(
                (
                    rows[rank][1]
                    for rank in range(max(map(len, ordered), default=0))
                    for rows in ordered
                    if rank < len(rows)
                ),
                budget,
            )
        )
        assert index.select(tile, candidates, budget=budget) == expected


@pytest.mark.parametrize("kind", ["empty", "full", "interior", "edge", "random"])
def test_cropped_depth_preserves_existing_boundary_conditions(kind):
    from scipy import ndimage
    from vessel_calcium_cleanup._hu import relative_depth

    mask = np.zeros((13, 14, 15), bool)
    if kind == "full":
        mask[:] = True
    elif kind == "interior":
        mask[3:11, 5:8, 6:10] = True
    elif kind == "edge":
        mask[:, :3, :4] = True
    elif kind == "random":
        mask[:] = np.random.default_rng(40).random(mask.shape) < 0.02
    for window in (1, 4, 9, 15):
        depth = ndimage.distance_transform_edt(mask, sampling=(0.5, 0.546875, 0.546875)).astype(
            np.float32
        )
        radius = ndimage.maximum_filter(depth, size=window)
        expected = np.divide(depth, radius, out=np.zeros_like(depth), where=radius > 0)
        np.testing.assert_array_equal(
            relative_depth(mask, (0.5, 0.546875, 0.546875), window), expected
        )


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.float32])
@pytest.mark.parametrize("position", [59, 1_048_575, 1_048_576])
def test_prefix_validator_rejects_rises_inside_a_ray_across_chunk_boundaries(dtype, position):
    count = 1_048_576 // 120 + 1
    labels = np.tile(np.arange(120) < 8, count).astype(dtype)
    labels[position] = 1
    origins, steps = np.zeros((count, 3), np.int64), np.tile([0, 0, 1], (count, 1))
    with pytest.raises(ValueError, match="monotone"):
        _packed_rays(origins, steps, np.arange(count + 1) * 120, labels)


@pytest.mark.parametrize("value", [2, -1, np.nan])
def test_prefix_validator_still_rejects_nonbinary_values(value):
    labels = np.array([1.0, value, 0.0])
    with pytest.raises(ValueError, match="binary"):
        _packed_rays(
            np.zeros((1, 3), np.int64), np.ones((1, 3), np.int64), np.array([0, 3]), labels
        )
