"""Analytic, bounded numerical contracts; fixture setup is never timed.

Run with ``--benchmark-disable`` for correctness alone. No cleanup, source
collection or full fusion is a performance target. Arrays are generated in RAM.
"""

import numpy as np
import pytest

pytest.importorskip("pytest_benchmark")

from vessel_calcium_cleanup import RaySamples, load_recipe
from vessel_calcium_cleanup._agreement import distinct_origin_votes
from vessel_calcium_cleanup._components import body_support, local_lumen_hu, sparse_components
from vessel_calcium_cleanup._geometry import component_geometry, component_groups
from vessel_calcium_cleanup._graph import (
    CellGraph,
    _adjacency,
    _trimmed_cdf,
    build_cell_graph,
    propagate,
)
from vessel_calcium_cleanup._hu import caliber_mm, cell_of, relative_depth
from vessel_calcium_cleanup._rays import (
    RegionalOnset,
    find_stable_segment,
    propose_regional_onset,
)
from vessel_calcium_cleanup._surfaces import _connected_patch_sizes, coherent_surface_support
from vessel_calcium_cleanup._types import PreparedRay, SparseROI


def _packed_rays(
    origins: np.ndarray, steps: np.ndarray, offsets: np.ndarray, positive_prefix: np.ndarray
) -> RaySamples:
    """Validated rays whose HU and owners play no part in the measured operation."""
    return RaySamples(
        origins,
        steps,
        offsets,
        np.zeros(len(positive_prefix), np.float32),
        positive_prefix,
        np.zeros(len(origins), np.int32),
        np.zeros(len(origins), np.float32),
    )


def _ray_geometry(origins: np.ndarray, steps: np.ndarray) -> RaySamples:
    """One empty sample per ray: the index methods measured read only ray geometry."""
    count = len(origins)
    return _packed_rays(origins, steps, np.arange(count + 1), np.zeros(count, bool))


@pytest.fixture
def lumen_roi():
    """A 512-voxel slab; four nearby lumen witnesses exist only at x=4,5."""
    coordinates = np.indices((8, 8, 8)).reshape(3, -1).T
    lumen = coordinates[:, 2] < 4
    return SparseROI(coordinates, ~lumen, np.full(512, 200.0), lumen, np.ones(3))


def test_local_lumen_hu(benchmark, lumen_roi):
    result = benchmark(local_lumen_hu, lumen_roi)
    expected = np.full(512, np.nan)
    x = lumen_roi.coordinates_zyx[:, 2]
    expected[(x >= 4) & (x < 6)] = 200.0
    np.testing.assert_array_equal(result, expected)


@pytest.fixture
def cell_grid():
    """4x4x4 cells, each 6 cubed; one constant distribution per x-cell."""
    shape = (24, 24, 24)
    coordinates = np.indices(shape)
    ct = (200 + 20 * (coordinates[2] // 6)).astype(np.float32)
    claimed = np.ones(shape, bool)
    assignment = np.ravel_multi_index(tuple(coordinates // 6), (4, 4, 4)).astype(np.int32)
    blocks = np.indices((4, 4, 4)).reshape(3, -1).T
    edges = np.array(
        [
            (i, j)
            for i, a in enumerate(blocks)
            for j, b in enumerate(blocks)
            if i < j and np.abs(a - b).sum() == 1
        ]
    )
    return ct, claimed, assignment, blocks, edges


def test_cell_of(benchmark, cell_grid):
    ct, _, expected, blocks, _ = cell_grid
    actual, actual_blocks = benchmark(cell_of, np.indices(ct.shape).reshape(3, -1).T, 6)
    np.testing.assert_array_equal(actual, expected.ravel())
    np.testing.assert_array_equal(actual_blocks, blocks)


def test_adjacency(benchmark, cell_grid):
    np.testing.assert_array_equal(benchmark(_adjacency, cell_grid[2]), cell_grid[4])


def test_build_cell_graph(benchmark, cell_grid):
    ct, claimed, assignment, blocks, edges = cell_grid
    graph = benchmark(build_cell_graph, ct, claimed, load_recipe().algorithm.graph, trusted=claimed)
    np.testing.assert_array_equal(graph.cell_of_voxel, assignment)
    np.testing.assert_array_equal(graph.median, 200 + 20 * blocks[:, 2])
    np.testing.assert_array_equal(graph.mad, 8)
    np.testing.assert_array_equal(graph.edges, edges)
    np.testing.assert_array_equal(
        graph.edge_cost, np.abs(graph.median[edges[:, 0]] - graph.median[edges[:, 1]])
    )


def test_trimmed_cdf(benchmark):
    histogram = np.array([[0, 2, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]])
    expected = [[0, 1, 1, 1], [0.25, 0.5, 0.75, 1], [0, 0, 0, 0]]
    np.testing.assert_array_equal(benchmark(_trimmed_cdf, histogram, 0.8), expected)


def test_propagate(benchmark):
    graph = CellGraph(
        np.arange(5).reshape(1, 1, 5),
        np.zeros(5),
        np.zeros(5),
        np.array([[0, 1], [1, 2], [2, 3]]),
        np.array([20.0, 30.0, 40.0]),
    )
    result = benchmark(propagate, graph, np.array([0]), 60.0)
    np.testing.assert_array_equal(result.origin, [0, 0, 0, 0, -1])
    np.testing.assert_array_equal(result.reference, [0, 1, 2, 2, -1])
    np.testing.assert_array_equal(result.certified, [True, True, True, False, False])


@pytest.fixture
def cube_roi():
    """A 5 cubed solid with a normal-lumen plane touching its x face."""
    coordinates = np.indices((5, 5, 6)).reshape(3, -1).T
    candidate = coordinates[:, 2] < 5
    return SparseROI(coordinates, candidate, np.full(150, 900.0), ~candidate, np.ones(3))


def test_component_geometry(benchmark, cube_roi):
    geometry = benchmark(component_geometry, cube_roi)
    c = cube_roi.coordinates_zyx
    interior = np.all((c >= 1) & (c <= 3), axis=1)
    np.testing.assert_array_equal(geometry.labels, cube_roi.candidate.astype(int))
    np.testing.assert_array_equal(geometry.interior, interior)
    np.testing.assert_array_equal(geometry.bulk, cube_roi.candidate)
    np.testing.assert_array_equal(geometry.normal_contact, c[:, 2] >= 4)


def test_body_support(benchmark, cube_roi):
    result = benchmark(body_support, cube_roi, dense=cube_roi.candidate, min_bulk_voxels=20)
    np.testing.assert_array_equal(result, cube_roi.candidate)


def test_component_groups(benchmark):
    result = benchmark(component_groups, np.array([2, 1, 2, 0, 1]))
    for actual, expected in zip(result, [[3], [1, 4], [0, 2]], strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_sparse_components(benchmark):
    # Diagonal contact joins the first pair; wrapping a row never joins the last.
    coordinates = np.array([[0, 0, 0], [1, 1, 1], [3, 3, 3], [3, 4, 0]])
    indices = np.ravel_multi_index(tuple(coordinates.T), (5, 5, 5))
    labels = benchmark(sparse_components, indices, (5, 5, 5))
    np.testing.assert_array_equal(labels, [0, 0, 1, 2])


@pytest.fixture
def sheet():
    y, x = np.indices((7, 7))
    return np.column_stack((np.zeros(49, int), y.ravel(), x.ravel()))


def test_surface_support(benchmark, sheet):
    np.testing.assert_array_equal(benchmark(coherent_surface_support, sheet, np.ones(3)), True)


def test_connected_patch_sizes(benchmark, sheet):
    np.testing.assert_array_equal(benchmark(_connected_patch_sizes, sheet, np.ones(49, bool)), 49)


@pytest.fixture
def ray():
    return PreparedRay(
        hu=np.array([320.0] * 8 + [900.0] * 8),
        voxels=np.zeros((16, 3), int),
        inside=np.ones(16, bool),
        gt_exit=16,
        origin=(0, 0, 0),
        origin_inside=True,
        origin_hu=320.0,
    )


def test_stable_segment(benchmark, ray):
    assert benchmark(find_stable_segment, ray.hu, 320.0, load_recipe().algorithm.rays) == 8


def test_regional_onset(benchmark, ray):
    result = benchmark(
        propose_regional_onset,
        ray,
        reference_hu=320.0,
        lumen=np.arange(16) < 8,
        material=np.arange(16) >= 8,
        config=load_recipe().algorithm.rays,
    )
    assert result == RegionalOnset((8, 16), True)


def test_distinct_origin_votes(benchmark):
    contacts = [
        (np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]]), (0, 0, 0)),
        (np.array([[0, 0, 0], [0, 0, 2]]), (1, 0, 0)),
    ]
    indices, counts = benchmark(
        distinct_origin_votes, contacts, (1, 1, 3), np.array([[[True, True, False]]])
    )
    np.testing.assert_array_equal(indices, [0, 1])
    np.testing.assert_array_equal(counts, [2, 1])


def test_distinct_votes_owner_budget(benchmark):
    points = np.column_stack((np.zeros((16, 2), int), np.arange(16)))
    contacts = [(points, (row % 8, 0, 0)) for row in range(128)]
    indices, counts = benchmark(distinct_origin_votes, contacts, (1, 1, 16), np.ones(16, bool))
    np.testing.assert_array_equal(indices, np.arange(16))
    np.testing.assert_array_equal(counts, 8)


@pytest.fixture
def vessel_mask():
    mask = np.zeros((7, 7, 7), bool)
    mask[1:6, 1:6, 1:6] = True
    c = np.indices(mask.shape)
    expected = np.minimum.reduce([c[0], c[1], c[2], 6 - c[0], 6 - c[1], 6 - c[2]])
    return mask, expected.astype(np.float32)


def test_caliber(benchmark, vessel_mask):
    mask, expected = vessel_mask
    np.testing.assert_array_equal(benchmark(caliber_mm, mask, (1.0, 1.0, 1.0)), expected)


def test_relative_depth(benchmark, vessel_mask):
    mask, expected = vessel_mask
    np.testing.assert_array_equal(benchmark(relative_depth, mask, (1.0, 1.0, 1.0), 9), expected / 3)


@pytest.fixture
def prefix_index():
    """32 subvoxel rays crossing a single core; only the prefix-hit method inputs."""
    from vessel_calcium_cleanup._sampling import SourceRays
    from vessel_calcium_cleanup._types import CleanupTile

    index = SourceRays.__new__(SourceRays)
    index.prefix = np.full(32, 512, np.int32)
    index.samples = _ray_geometry(np.zeros((32, 3), np.int32), np.tile([0, 0, 4096], (32, 1)))
    tile = CleanupTile(
        np.array([0, 0, 8]), np.array([1, 1, 16]), np.zeros(3, int), np.array([1, 1, 24])
    )
    return index, tile, np.arange(32)


def test_prefix_hits(benchmark, prefix_index):
    index, tile, rows = prefix_index
    # x=7.5 rounds to even 8 and x=15.5 to even 16: t=120..247.
    np.testing.assert_array_equal(benchmark(index._prefix_hits, tile, rows), 128)


@pytest.mark.parametrize("anchor_count", [0, 3, 4])
def test_distribution_evidence(benchmark, cell_grid, anchor_count):
    from vessel_calcium_cleanup._agreement import _distribution_evidence

    ct, claimed, *_ = cell_grid
    anchors = np.zeros(ct.shape, bool)
    anchors.ravel()[:anchor_count] = True
    result = benchmark(_distribution_evidence, ct, claimed, anchors, load_recipe().algorithm)
    if anchor_count < 4:
        np.testing.assert_array_equal(result.known, False)
        np.testing.assert_array_equal(result.certified, False)
        np.testing.assert_array_equal(result.normal, anchors)
        assert np.isnan(result.reference).all()
    else:
        np.testing.assert_array_equal(result.known, True)
        np.testing.assert_array_equal(result.certified, True)
        np.testing.assert_array_equal(result.normal, True)
        np.testing.assert_array_equal(result.reference, ct)
    np.testing.assert_array_equal(result.positive, False)
    np.testing.assert_array_equal(result.weak, False)


def test_lumen_anchors_without_rays(benchmark, lumen_roi):
    from vessel_calcium_cleanup._agreement import _lumen_anchors

    np.testing.assert_array_equal(
        benchmark(_lumen_anchors, lumen_roi, (8, 8, 8), (), load_recipe().algorithm), False
    )


def test_surrounds_center(benchmark):
    from vessel_calcium_cleanup._surfaces import _surrounds_center

    centroids = np.array([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    axes = np.broadcast_to(np.eye(3)[:, :2], (3, 3, 2))
    valid = np.array([[True] * 4, [True, True, False, False], [True, True, True, False]])
    np.testing.assert_array_equal(
        benchmark(_surrounds_center, valid, centroids, axes), [True, False, False]
    )


def test_plaquette_support(benchmark, sheet):
    from vessel_calcium_cleanup._surfaces import _plaquette_support

    axes = np.broadcast_to(np.eye(3)[:, 1:], (49, 3, 2))
    np.testing.assert_array_equal(
        benchmark(_plaquette_support, sheet, np.ones(3), axes, np.ones(49, bool)), True
    )


@pytest.fixture
def indexed_rays():
    from vessel_calcium_cleanup import RaySamples
    from vessel_calcium_cleanup._sampling import SourceRays
    from vessel_calcium_cleanup._types import CleanupTile

    samples = RaySamples(
        origins_zyx_fixed=np.zeros((4, 3), np.int32),
        steps_zyx_fixed=np.tile([0, 0, 65536], (4, 1)),
        offsets=np.arange(5, dtype=np.int64) * 8,
        hu=np.full(32, 200, np.float32),
        positive_prefix=np.tile(np.arange(8) < 6, 4),
        owners=np.zeros(4, np.int32),
        origin_hu=np.full(4, 200, np.float32),
    )
    tile = CleanupTile(np.zeros(3, int), np.array([1, 1, 8]), np.zeros(3, int), np.array([1, 1, 8]))
    return SourceRays(samples, np.ones(3)), tile


def test_ray_candidates(benchmark, indexed_rays):
    index, tile = indexed_rays
    np.testing.assert_array_equal(benchmark(index.candidates, tile), np.arange(4))


def test_ray_selection(benchmark, indexed_rays):
    index, tile = indexed_rays
    assert benchmark(index.select, tile, np.arange(4), budget=2) == [0, 1]


def test_ray_capture(benchmark, indexed_rays):
    index, tile = indexed_rays
    rays = benchmark(index.capture, [0], tile, np.zeros((1, 1, 8), np.int16))
    assert len(rays) == 1
    np.testing.assert_array_equal(rays[0].hu, 200)
    np.testing.assert_array_equal(
        rays[0].voxels, np.column_stack((np.zeros((8, 2), int), np.arange(1, 9)))
    )
    np.testing.assert_array_equal(rays[0].inside, np.arange(8) < 7)
    assert rays[0].gt_exit == 6
    assert rays[0].origin_inside
    assert rays[0].origin == (0, 0, 0)
    assert rays[0].origin_hu == 200


@pytest.fixture
def embedded_cube_roi():
    """The same 5 cubed body embedded in a 24 cubed owner context."""
    c = np.indices((24, 24, 24)).reshape(3, -1).T
    candidate = np.all((c >= 8) & (c <= 12), axis=1)
    lumen = (c[:, 2] == 13) & np.all((c[:, :2] >= 8) & (c[:, :2] <= 12), axis=1)
    return SparseROI(c, candidate, np.full(len(c), 900.0), lumen, np.ones(3))


def test_embedded_component_geometry(benchmark, embedded_cube_roi):
    roi = embedded_cube_roi
    geometry = benchmark(component_geometry, roi)
    c = roi.coordinates_zyx
    np.testing.assert_array_equal(geometry.labels, roi.candidate.astype(int))
    np.testing.assert_array_equal(geometry.interior, np.all((c >= 9) & (c <= 11), axis=1))
    np.testing.assert_array_equal(geometry.bulk, roi.candidate)
    contact = (c[:, 2] >= 12) & (c[:, 2] <= 14) & np.all((c[:, :2] >= 7) & (c[:, :2] <= 13), axis=1)
    np.testing.assert_array_equal(geometry.normal_contact, contact)


def test_local_covariance(benchmark):
    from vessel_calcium_cleanup._surfaces import _local_covariance

    # Four planar points have covariance diag(1,1,0); all lie within 3 mm.
    points = np.array([[0.0, -1, -1], [0, -1, 1], [0, 1, -1], [0, 1, 1]])
    counts, ratios, axes = benchmark(_local_covariance, points, 3.0)
    np.testing.assert_array_equal(counts, 4)
    np.testing.assert_array_equal(ratios, 1)
    np.testing.assert_array_equal(
        np.einsum("nij,nkj->nik", axes, axes), np.broadcast_to(np.diag([0.0, 1, 1]), (4, 3, 3))
    )


def test_last_supported_start(benchmark):
    from vessel_calcium_cleanup._rays import _last_supported_start

    hu = np.array([320.0] * 3 + [100.0] + [320.0] * 4 + [900.0])
    support = np.ones(9, bool)
    assert (
        benchmark(_last_supported_start, hu, support, 320.0, 8, load_recipe().algorithm.rays) == 4
    )


def test_positive_rise(benchmark, ray):
    from vessel_calcium_cleanup._rays import _positive_rise

    assert benchmark(_positive_rise, ray, 8, 320.0, load_recipe().algorithm.rays) == RegionalOnset(
        (8, 16), True
    )


@pytest.fixture
def grouped_ray_samples():
    from vessel_calcium_cleanup import RaySamples

    # Eight interleaved passes over 128 origins, one sample per ray.
    origins = np.column_stack((np.zeros((1024, 2), np.int32), np.tile(np.arange(128), 8))) * 65536
    return RaySamples(
        origins_zyx_fixed=origins,
        steps_zyx_fixed=np.tile([0, 0, 65536], (1024, 1)),
        offsets=np.arange(1025),
        hu=np.full(1024, 200, np.float32),
        positive_prefix=np.ones(1024, bool),
        owners=np.zeros(1024, np.int32),
        origin_hu=np.full(1024, 200, np.float32),
    )


def test_ray_index(benchmark, grouped_ray_samples):
    from vessel_calcium_cleanup._sampling import SourceRays

    index = benchmark(SourceRays, grouped_ray_samples, np.ones(3))
    np.testing.assert_array_equal(index.order, np.arange(1024).reshape(8, 128).T.ravel())
    np.testing.assert_array_equal(index.group_offsets, np.arange(129) * 8)
    np.testing.assert_array_equal(index.prefix, 1)
    np.testing.assert_array_equal(index.tree.data[:, 2], np.arange(128))
    np.testing.assert_array_equal(
        index.prefix_lower, grouped_ray_samples.origins_zyx_fixed // 65536 + [0, 0, 1]
    )
    np.testing.assert_array_equal(index.prefix_upper, index.prefix_lower)
    assert index.reach_mm == 1.0


def test_ray_capture_batch(benchmark, grouped_ray_samples):
    from vessel_calcium_cleanup._sampling import SourceRays
    from vessel_calcium_cleanup._types import CleanupTile

    index = SourceRays(grouped_ray_samples, np.ones(3))
    tile = CleanupTile(
        np.zeros(3, int), np.array([1, 1, 128]), np.zeros(3, int), np.array([1, 1, 128])
    )
    rays = benchmark(index.capture, list(range(128)), tile, np.zeros((1, 1, 128), np.int16))
    assert len(rays) == 128
    for row, ray in enumerate(rays):
        np.testing.assert_array_equal(ray.hu, [200.0])
        np.testing.assert_array_equal(ray.voxels, [[0, 0, row + 1]])
        np.testing.assert_array_equal(ray.inside, [row < 127])
        assert ray.origin_inside
        assert ray.origin == (0, 0, row * 65536)
        assert ray.origin_hu == 200
        assert ray.gt_exit == 1


@pytest.fixture
def ray_profiles_120():
    from vessel_calcium_cleanup import RaySamples
    from vessel_calcium_cleanup._sampling import SourceRays
    from vessel_calcium_cleanup._types import CleanupTile

    length, count = 120, 128
    samples = RaySamples(
        np.zeros((count, 3), np.int32),
        np.tile([0, 0, 4096], (count, 1)),
        np.arange(count + 1) * length,
        np.tile(200 + np.arange(1, length + 1, dtype=np.float32), count),
        np.ones(count * length, bool),
        np.zeros(count, np.int32),
        np.full(count, 200, np.float32),
    )
    tile = CleanupTile(
        np.zeros(3, int), np.array([4, 4, 16]), np.zeros(3, int), np.array([4, 4, 16])
    )
    return SourceRays(samples, np.ones(3)), tile, np.zeros((4, 4, 16), np.int16)


def test_capture_120_sample_profiles(benchmark, ray_profiles_120):
    index, tile, owners = ray_profiles_120
    rays = benchmark(index.capture, list(range(128)), tile, owners)
    expected = np.column_stack(
        (np.zeros((120, 2), int), np.rint(np.arange(1, 121) / 16).astype(int))
    )
    for ray in rays:
        np.testing.assert_array_equal(ray.voxels, expected)
        np.testing.assert_array_equal(ray.hu, 200 + np.arange(1, 121))
        np.testing.assert_array_equal(ray.inside, True)
        assert ray.origin_inside and ray.gt_exit == 120 and ray.origin_hu == 200


@pytest.fixture
def spatial_query():
    from scipy.spatial import cKDTree

    points = np.indices((16, 16, 16)).reshape(3, -1).T * 0.5
    tree = cKDTree(points)
    queries = points[:2048]
    # The existing single-worker call is the exact ordering/tie oracle.
    expected = tree.query(queries, k=32, distance_upper_bound=np.nextafter(1.5, np.inf), workers=1)
    return tree, queries, expected


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_spatial_query_parallel(benchmark, spatial_query, workers):
    tree, queries, expected = spatial_query
    result = benchmark(
        tree.query,
        queries,
        k=32,
        distance_upper_bound=np.nextafter(1.5, np.inf),
        workers=workers,
    )
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)


def test_surface_neighborhood_lookup(benchmark):
    from vessel_calcium_cleanup._surfaces import _plaquette_support

    y, x = np.indices((21, 21))
    coordinates = np.column_stack((np.zeros(441, int), y.ravel(), x.ravel()))
    axes = np.broadcast_to(np.eye(3)[:, 1:], (441, 3, 2))
    np.testing.assert_array_equal(
        benchmark(_plaquette_support, coordinates, np.ones(3), axes, np.ones(441, bool)), True
    )


def test_covariance_query_chunks(benchmark):
    from scipy.spatial import cKDTree
    from vessel_calcium_cleanup._surfaces import _local_covariance

    y, x = np.indices((46, 46))
    points = np.column_stack((np.zeros(y.size), y.ravel() * 0.5, x.ravel() * 0.5))
    expected_counts = cKDTree(points).query_ball_point(
        points, np.nextafter(1.5, np.inf), return_length=True
    )
    counts, ratios, axes = benchmark(_local_covariance, points, 1.5)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(axes[:, 0], 0)
    assert np.all((ratios > 0) & (ratios <= 1))


def test_regional_contacts_owner_budget(benchmark, ray_profiles_120):
    from vessel_calcium_cleanup._agreement import _Material, _regional_ray_contacts

    index, tile, owners = ray_profiles_120
    from dataclasses import replace

    prepared = index.capture(list(range(128)), tile, owners)
    profile = np.r_[np.full(8, 200.0, np.float32), np.full(112, 900.0, np.float32)]
    rays = tuple(replace(ray, origin=(0, 0, row), hu=profile) for row, ray in enumerate(prepared))
    claimed = np.ones(owners.shape, bool)
    material_mask = np.broadcast_to(np.arange(16) >= 1, owners.shape).copy()
    material = _Material(
        support=material_mask.ravel(),
        dense=material_mask.ravel(),
        reference=np.full(owners.size, 200.0),
    )
    lumen = np.broadcast_to(np.arange(16) == 0, owners.shape).copy()
    votes, covered = benchmark(
        _regional_ray_contacts, rays, lumen, material, claimed, load_recipe().algorithm
    )
    expected_votes = np.zeros(owners.shape, np.uint32)
    expected_votes[0, 0, 1:9] = 128
    expected_covered = np.zeros(owners.shape, bool)
    expected_covered[0, 0, :9] = True
    np.testing.assert_array_equal(votes, expected_votes)
    np.testing.assert_array_equal(covered, expected_covered)


@pytest.fixture
def dense_origin_candidates():
    from vessel_calcium_cleanup._sampling import SourceRays
    from vessel_calcium_cleanup._types import CleanupTile
    from vessel_rays.lattice import round_fixed_to_voxel

    # Eight origins x 1024 directions, matching the captured direction count.
    # Selection needs only lattice metadata and prefix counts, never HU arrays.
    index = SourceRays.__new__(SourceRays)
    groups = np.repeat(np.arange(8), 1024)
    origins = np.column_stack((np.zeros(8192, int), groups, np.zeros(8192, int))) * 65536
    steps = np.column_stack((np.zeros((8192, 2), int), np.tile([1024, 2048, 4096, 8192], 2048)))
    index.samples = _ray_geometry(origins, steps)
    index.prefix = np.full(8192, 120, np.int32)
    index.origin_of_ray = groups.astype(np.int32)
    index.prefix_lower = round_fixed_to_voxel(origins + steps)
    index.prefix_upper = round_fixed_to_voxel(origins + steps * 120)
    tile = CleanupTile(np.zeros(3, int), np.array([1, 8, 8]), np.zeros(3, int), np.array([1, 8, 8]))
    return index, tile


def test_dense_origin_selection(benchmark, dense_origin_candidates):
    index, tile = dense_origin_candidates
    actual = benchmark(index.select, tile, np.arange(8192), budget=128)
    # Counts per repeating four steps: 120,120,119,59. Stable row ties then
    # round-robin origins select offsets 0,1,4,5,...,28,29 per origin.
    best = [4 * (rank // 2) + rank % 2 for rank in range(16)]
    expected = [group * 1024 + offset for offset in best for group in range(8)]
    assert actual == expected


def test_relative_depth_sparse_context(benchmark):
    mask = np.zeros((40, 40, 40), bool)
    mask[4:36, 18:22, 18:22] = True
    z, y, x = np.indices(mask.shape)
    spacing = (0.5, 0.546875, 0.546875)
    expected_depth = np.minimum.reduce(
        [
            (z - 3) * spacing[0],
            (36 - z) * spacing[0],
            (y - 17) * spacing[1],
            (22 - y) * spacing[1],
            (x - 17) * spacing[2],
            (22 - x) * spacing[2],
        ]
    )
    expected = np.where(mask, expected_depth, 0).astype(np.float32) / np.float32(1.09375)
    np.testing.assert_array_equal(benchmark(relative_depth, mask, spacing, 9), expected)


@pytest.fixture(params=[np.bool_, np.uint8], ids=["bool", "uint8"])
def packed_prefix_validation(request):
    from types import SimpleNamespace

    # Smallest rounded ray count that crosses the validator's chunk boundary.
    count = 1_048_576 // 120 + 1
    return SimpleNamespace(
        positive_prefix=np.tile(np.arange(120) < 60, count).astype(request.param),
        offsets=np.arange(count + 1, dtype=np.int64) * 120,
    )


def test_positive_prefix_validation(benchmark, packed_prefix_validation):
    from vessel_calcium_cleanup import RaySamples

    samples = packed_prefix_validation
    before = samples.positive_prefix.copy()
    assert benchmark(RaySamples._validate_positive_prefix, samples) is None
    np.testing.assert_array_equal(samples.positive_prefix, before)


@pytest.fixture
def dense_index_samples():
    from types import SimpleNamespace

    count, length = 8192, 120
    origins = (
        np.column_stack((np.zeros((count, 2), np.int32), np.repeat(np.arange(8), 1024))) * 65536
    )
    return SimpleNamespace(
        origins_zyx_fixed=origins.astype(np.int32),
        steps_zyx_fixed=np.tile([0, 0, 4096], (count, 1)).astype(np.int32),
        positive_prefix=np.tile(np.arange(length) < 32, count).astype(np.uint8),
        offsets=np.arange(count + 1, dtype=np.int64) * length,
        scale=65536,
    )


def test_ray_index_physical_prefixes(benchmark, dense_index_samples):
    from vessel_calcium_cleanup._sampling import SourceRays

    index = benchmark(SourceRays, dense_index_samples, np.array([0.5, 0.546875, 0.546875]))
    np.testing.assert_array_equal(index.prefix, 32)
    np.testing.assert_array_equal(index.origin_of_ray, np.repeat(np.arange(8), 1024))
    expected = dense_index_samples.origins_zyx_fixed // 65536
    np.testing.assert_array_equal(index.prefix_lower, expected)
    np.testing.assert_array_equal(index.prefix_upper, expected + [0, 0, 2])
    assert index.reach_mm == 1.09375


def test_cell_statistics_direct(benchmark):
    from vessel_calcium_cleanup._graph import _cell_statistics
    from vessel_calcium_cleanup._hu import BIN_EDGES

    values = np.tile(np.array([180.0, 200.0, 220.0, 240.0], np.float32), 64)
    assignment = np.repeat(np.arange(64), 4)
    trusted = np.tile([False, True, True, False], 64)
    histogram, median, mad = benchmark(
        _cell_statistics, values, assignment, trusted, 64, load_recipe().algorithm.graph
    )
    expected = np.zeros((64, len(BIN_EDGES) - 1), np.int64)
    expected[:, [19, 20, 21, 22]] = 1
    np.testing.assert_array_equal(histogram, expected)
    np.testing.assert_array_equal(median, 210.0)
    np.testing.assert_array_equal(mad, 10.0)


def test_graph_propagation_lattice(benchmark, cell_grid):
    _, _, assignment, _, edges = cell_grid
    graph = CellGraph(assignment, np.zeros(64), np.zeros(64), edges, np.full(len(edges), 20.0))
    result = benchmark(propagate, graph, np.array([0]), 60.0)
    distance = np.indices((4, 4, 4)).sum(axis=0).ravel() * 20
    np.testing.assert_array_equal(result.origin, 0)
    np.testing.assert_array_equal(result.certified, distance <= 60)
    # In-budget cells speak for themselves, inherited references stay certified.
    np.testing.assert_array_equal(result.reference[distance <= 60], np.flatnonzero(distance <= 60))
    assert np.all(distance[result.reference] <= 60)


def test_connected_body_lattice(benchmark):
    coordinates = np.indices((8, 8, 8)).reshape(3, -1).T
    indices = np.ravel_multi_index(tuple((coordinates + [3, 3, 3]).T), (32, 32, 32))
    np.testing.assert_array_equal(benchmark(sparse_components, indices, (32, 32, 32)), 0)


def test_lumen_anchors_populated(benchmark):
    from vessel_calcium_cleanup._agreement import _lumen_anchors

    shape = (7, 7, 7)
    coordinates = np.indices(shape).reshape(3, -1).T
    mask = np.zeros(shape, bool)
    mask[1:6, 1:6, 1:6] = True
    roi = SparseROI(
        coordinates,
        mask.ravel(),
        np.full(mask.size, 200.0, np.float32),
        mask.ravel(),
        np.ones(3),
    )
    ray = PreparedRay(
        hu=np.full(5, 200.0, np.float32),
        voxels=np.array([[3, 3, x] for x in range(2, 7)]),
        inside=np.ones(5, bool),
        gt_exit=4,
        origin=(3 * 65536, 3 * 65536, 65536),
        origin_inside=True,
        origin_hu=200.0,
    )
    from dataclasses import replace

    cross = replace(
        ray,
        voxels=np.array([[3, y, 3] for y in range(2, 7)]),
        origin=(3 * 65536, 65536, 3 * 65536),
    )
    actual = benchmark(_lumen_anchors, roi, shape, (ray, cross), load_recipe().algorithm)
    expected = np.zeros(shape, bool)
    expected[2:5, 2:5, 2:5] = True
    np.testing.assert_array_equal(actual, expected)


def test_component_evidence_direct(benchmark, cube_roi):
    from vessel_calcium_cleanup._agreement import _component_evidence, _Distribution

    shape = (5, 5, 6)
    normal = cube_roi.lumen.reshape(shape)
    known = np.ones(shape, bool)
    zero = np.zeros(shape, bool)
    distribution = _Distribution(
        positive=zero,
        weak=zero,
        reference=np.full(shape, 200.0, np.float32),
        known=known,
        certified=known,
        normal=normal,
    )
    from dataclasses import replace

    roi = replace(
        cube_roi,
        lumen=np.ones(cube_roi.lumen.shape, bool),
        hu=np.where(cube_roi.lumen, 200.0, 900.0),
    )
    material = benchmark(_component_evidence, roi, normal, distribution, load_recipe().algorithm)
    np.testing.assert_array_equal(material.dense, cube_roi.candidate)
    np.testing.assert_array_equal(material.support, cube_roi.candidate)
    np.testing.assert_array_equal(material.reference, 200.0)


def test_sparse_growth_primitive(benchmark):
    from vessel_calcium_cleanup._fusion import _growth_indices

    shape = (64, 64, 64)
    coordinates = np.array([[1, 1, x] for x in range(1, 13)] + [[20, 20, x] for x in range(20, 24)])
    allowed = np.asarray(np.ravel_multi_index(tuple(coordinates.T), shape))
    seeds = allowed[:1]
    np.testing.assert_array_equal(benchmark(_growth_indices, allowed, seeds, shape), allowed[:12])


def test_evidence_flag_extraction(benchmark):
    from vessel_calcium_cleanup._fusion import _seed_and_growth_indices
    from vessel_calcium_cleanup._types import EVIDENCE_BITS as bits

    flags = np.zeros((4, 32, 32), np.uint16)
    strong = bits["component"] | bits["distribution"] | bits["graph_certified"]
    flags.ravel()[[0, 63, 1024]] = strong
    flags.ravel()[63] |= bits["anchor"]
    flags.ravel()[[1, 2]] = bits["ct_body_envelope"] | bits["distribution_weak"]
    flags.ravel()[62] = bits["ct_body_envelope"] | bits["ray"]
    seeds, allowed = benchmark(_seed_and_growth_indices, flags)
    np.testing.assert_array_equal(seeds, [0, 1024])
    np.testing.assert_array_equal(allowed, [1, 2, 62])


@pytest.fixture
def spatial_origin_groups():
    from vessel_calcium_cleanup._sampling import SourceRays
    from vessel_calcium_cleanup._types import CleanupTile

    count = 8192
    labels = np.zeros((count, 32), np.uint8)
    labels[:, 0] = 1
    labels[:1024] = 1
    samples = _packed_rays(
        np.column_stack(
            (np.zeros((count, 2), np.int32), np.repeat(np.arange(8) * 4 * 65536, 1024))
        ),
        np.tile([0, 0, 65536], (count, 1)).astype(np.int32),
        np.arange(count + 1, dtype=np.int64) * 32,
        labels.ravel(),
    )
    tile = CleanupTile(
        np.array([0, 0, 8]), np.array([1, 1, 12]), np.array([0, 0, 8]), np.array([1, 1, 12])
    )
    return SourceRays(samples, np.ones(3)), tile


def test_spatial_origin_group_candidates(benchmark, spatial_origin_groups):
    index, tile = spatial_origin_groups
    np.testing.assert_array_equal(
        np.sort(benchmark(index.candidates, tile)),
        np.r_[np.arange(1024), np.arange(2048, 3072)],
    )


def test_owner_tile_bounds(benchmark):
    from vessel_calcium_cleanup._sampling import owner_tile
    from vessel_calcium_cleanup._types import CleanupTile

    claimed = np.zeros((24, 24, 24), bool)
    claimed[8:14, 11:17, 0:2] = True
    tile = CleanupTile(
        np.array([6, 6, 6]), np.array([18, 18, 18]), np.zeros(3, int), np.full(3, 24)
    )
    actual = benchmark(owner_tile, tile, claimed, 6)
    np.testing.assert_array_equal(actual.context_lower, [6, 6, 0])
    np.testing.assert_array_equal(actual.context_upper, [18, 18, 6])
    np.testing.assert_array_equal(actual.lower, tile.lower)
    np.testing.assert_array_equal(actual.upper, tile.upper)


def test_body_support_wide_normal_context(benchmark, embedded_cube_roi):
    from dataclasses import replace

    roi = replace(
        embedded_cube_roi,
        lumen=~embedded_cube_roi.candidate,
        hu=np.where(embedded_cube_roi.candidate, 900.0, 200.0),
    )
    np.testing.assert_array_equal(
        benchmark(body_support, roi, dense=roi.candidate, min_bulk_voxels=20), roi.candidate
    )


def test_component_evidence_sparse_foreground(benchmark, embedded_cube_roi):
    from dataclasses import replace

    from vessel_calcium_cleanup._agreement import _component_evidence, _Distribution

    body, normal = embedded_cube_roi.candidate, embedded_cube_roi.lumen
    foreground = body | normal
    roi = replace(
        embedded_cube_roi,
        candidate=foreground,
        lumen=foreground,
        hu=np.where(body, 900.0, 200.0),
    )
    shape = (24, 24, 24)
    zero = np.zeros(shape, bool)
    reference = np.where(foreground, 200.0, np.nan).reshape(shape)
    distribution = _Distribution(
        positive=zero,
        weak=zero,
        reference=reference,
        known=foreground.reshape(shape),
        certified=foreground.reshape(shape),
        normal=normal.reshape(shape),
    )
    actual = benchmark(
        _component_evidence, roi, normal.reshape(shape), distribution, load_recipe().algorithm
    )
    np.testing.assert_array_equal(actual.dense, body)
    np.testing.assert_array_equal(actual.support, body)
    np.testing.assert_array_equal(actual.reference, reference.ravel())
