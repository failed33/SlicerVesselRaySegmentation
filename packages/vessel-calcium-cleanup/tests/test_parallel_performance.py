"""Bounded function throughput, including scheduling and process serialization.

Four independent calls share immutable synthetic inputs. No cleanup, source
collection or clinical arrays are executed. Pools never exceed four workers.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context

import numpy as np
import pytest
from scipy.spatial import cKDTree

pytest.importorskip("pytest_benchmark")

from vessel_calcium_cleanup import _components, _surfaces, load_recipe
from vessel_calcium_cleanup._agreement import _Material, _regional_ray_contacts
from vessel_calcium_cleanup._components import local_lumen_hu
from vessel_calcium_cleanup._graph import build_cell_graph
from vessel_calcium_cleanup._hu import relative_depth
from vessel_calcium_cleanup._surfaces import _local_covariance
from vessel_calcium_cleanup._types import PreparedRay, SparseROI


@pytest.fixture(autouse=True)
def parallel_benchmarks_are_opt_in(request):
    if not request.config.getoption("benchmark_enable"):
        pytest.skip("Use --benchmark-enable for bounded parallel experiments")


def _call_kernel(job) -> tuple[np.ndarray, ...]:
    name, args = job
    if name == "graph":
        graph = build_cell_graph(*args[:3], trusted=args[3])
        return graph.cell_of_voxel, graph.median, graph.mad, graph.edges, graph.edge_cost
    function = {
        "depth": relative_depth,
        "covariance": _local_covariance,
        "contacts": _regional_ray_contacts,
    }[name]
    result = function(*args)
    return (result,) if isinstance(result, np.ndarray) else tuple(result)


def _run_batch(mapper, jobs):
    return tuple(mapper(_call_kernel, jobs))


def _executor(mode):
    workers = int(mode[-1])
    if mode.startswith("threads"):
        return ThreadPoolExecutor(max_workers=workers)
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))


def _check_results(results, expected):
    assert len(results) == 4
    for result in results:
        for actual, reference in zip(result, expected, strict=True):
            np.testing.assert_array_equal(actual, reference)


def _covariance_points():
    y, x = np.indices((46, 46))
    return np.column_stack((np.zeros(y.size), y.ravel() * 0.5, x.ravel() * 0.5))


@pytest.fixture(params=["depth", "covariance", "graph", "contacts"])
def parallel_kernel(request):
    config = load_recipe().algorithm
    name = request.param
    if name == "depth":
        mask = np.zeros((40, 40, 40), bool)
        mask[4:36, 18:22, 18:22] = True
        args = (mask, (0.5, 0.546875, 0.546875), 9)
    elif name == "covariance":
        args = (_covariance_points(), 1.5)
    elif name == "graph":
        _, _, x = np.indices((24, 24, 24))
        hu = (200 + 20 * (x // 6)).astype(np.float32)
        claimed = np.ones(hu.shape, bool)
        args = (hu, claimed, config.graph, claimed)
    else:
        profile = np.r_[np.full(8, 200.0, np.float32), np.full(112, 900.0, np.float32)]
        points = np.column_stack((np.zeros((120, 2), int), np.rint(np.arange(1, 121) / 16)))
        ray = PreparedRay(
            hu=profile,
            voxels=points.astype(int),
            inside=np.ones(120, bool),
            gt_exit=120,
            origin=(0, 0, 0),
            origin_inside=True,
            origin_hu=200.0,
        )
        rays = tuple(replace(ray, origin=(0, 0, row)) for row in range(128))
        shape = (1, 1, 16)
        material = _Material(
            support=np.arange(16) >= 1,
            dense=np.arange(16) >= 1,
            reference=np.full(16, 200.0),
        )
        args = (
            rays,
            (np.arange(16) == 0).reshape(shape),
            material,
            np.ones(shape, bool),
            config,
        )
    job = (name, args)
    expected = _call_kernel(job)
    if name == "contacts":
        np.testing.assert_array_equal(expected[0].ravel(), [0] + [128] * 8 + [0] * 7)
        np.testing.assert_array_equal(expected[1].ravel(), [True] * 9 + [False] * 7)
    return (job,) * 4, expected


@pytest.fixture(params=["serial", "threads2", "threads4", "processes2", "processes4"])
def parallel_mapper(request, parallel_kernel):
    if request.param == "serial":
        yield map
    else:
        with _executor(request.param) as pool:
            jobs, expected = parallel_kernel
            _check_results(_run_batch(pool.map, jobs), expected)
            yield pool.map


def test_parallel_kernel_batch(benchmark, parallel_kernel, parallel_mapper):
    jobs, expected = parallel_kernel
    _check_results(benchmark(_run_batch, parallel_mapper, jobs), expected)


def _cold_batch(mode, jobs):
    with _executor(mode) as pool:
        return _run_batch(pool.map, jobs)


@pytest.mark.parametrize("mode", ["threads2", "threads4", "processes2", "processes4"])
def test_pool_startup_included(benchmark, mode):
    mask = np.zeros((7, 7, 7), bool)
    mask[1:6, 1:6, 1:6] = True
    job = ("depth", (mask, (1.0, 1.0, 1.0), 9))
    z, y, x = np.indices(mask.shape)
    depth = np.minimum.reduce((z, y, x, 6 - z, 6 - y, 6 - x))
    expected = (np.where(mask, depth, 0).astype(np.float32) / np.float32(3.0),)
    actual = benchmark.pedantic(_cold_batch, args=(mode, (job,) * 4), rounds=3, iterations=1)
    _check_results(actual, expected)


class _WorkerTree:
    def __init__(self, points, workers):
        self.tree, self.workers = cKDTree(points), workers

    def query(self, points, **kwargs):
        kwargs["workers"] = self.workers if len(points) >= 2048 else 1
        return self.tree.query(points, **kwargs)


@pytest.fixture(params=["covariance", "lumen"])
def native_kernel(request):
    if request.param == "covariance":
        args = (_covariance_points(), 1.5)
        return _surfaces, _local_covariance, args, _local_covariance(*args)
    coordinates = np.indices((16, 16, 16)).reshape(3, -1).T
    x = coordinates[:, 2]
    roi = SparseROI(coordinates, x >= 8, np.full(4096, 200.0), x < 8, np.full(3, 0.5))
    expected = np.where((x >= 8) & (x <= 12), 200.0, np.nan)
    return _components, local_lumen_hu, (roi,), (expected,)


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_native_kernel_workers(benchmark, monkeypatch, native_kernel, workers):
    module, function, args, expected = native_kernel
    monkeypatch.setattr(module, "cKDTree", lambda points: _WorkerTree(points, workers))
    result = benchmark(function, *args)
    arrays = (result,) if isinstance(result, np.ndarray) else result
    for actual, reference in zip(arrays, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)


def _set_native_workers(workers):
    # A spawned worker is discarded with its pool, so its patch is never undone.
    pytest.MonkeyPatch().setattr(_surfaces, "cKDTree", partial(_WorkerTree, workers=workers))


@pytest.mark.parametrize("mode", ["threads4", "processes4"])
@pytest.mark.parametrize("inner_workers", [1, 2, 4])
def test_nested_covariance_workers(benchmark, monkeypatch, mode, inner_workers):
    job = ("covariance", (_covariance_points(), 1.5))
    expected = _call_kernel(job)
    if mode == "threads4":
        monkeypatch.setattr(_surfaces, "cKDTree", partial(_WorkerTree, workers=inner_workers))
        pool = _executor(mode)
    else:
        pool = ProcessPoolExecutor(
            max_workers=4,
            mp_context=get_context("spawn"),
            initializer=_set_native_workers,
            initargs=(inner_workers,),
        )
    with pool:
        _check_results(_run_batch(pool.map, (job,) * 4), expected)
        _check_results(benchmark(_run_batch, pool.map, (job,) * 4), expected)
