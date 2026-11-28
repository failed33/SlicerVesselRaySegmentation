"""Exact optional Numba parity and bounded worker/state contracts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
import pytest

numba = pytest.importorskip("numba")

from vessel_rays import numba_sampling
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.numba_sampling import NumbaRawProfileSampler
from vessel_rays.sampling import CpuRawProfileSampler, SampledProfiles


def _assert_profiles(actual: SampledProfiles, expected: SampledProfiles) -> None:
    np.testing.assert_array_equal(actual.hu.view(np.uint32), expected.hu.view(np.uint32))
    np.testing.assert_array_equal(actual.voxel_indices, expected.voxel_indices)
    np.testing.assert_array_equal(actual.valid_lengths, expected.valid_lengths)
    assert actual.volume_shape == expected.volume_shape


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
@pytest.mark.parametrize("scale", [2, 6, 16, FIXED_POINT_SCALE])
@pytest.mark.parametrize("length", [1, 120, 160])
def test_random_sampling_is_bitwise_equal(dtype, scale, length):
    rng = np.random.default_rng(231)
    shape = (7, 9, 11)
    volume = rng.integers(-1024, 3500, shape).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        volume += rng.normal(0, 0.3, shape).astype(dtype)
    origins = rng.integers(-scale, np.array(shape) * scale + scale, (32, 3))
    steps = rng.integers(-scale, scale + 1, (32, 3))
    steps[~steps.any(axis=1), 0] = 1
    lattice = np.column_stack((origins, steps)).astype(np.int32)
    before = volume.copy()
    with closing(CpuRawProfileSampler(volume, scale=scale)) as reference:
        expected = reference.sample(lattice, length)
    with closing(NumbaRawProfileSampler(volume, scale=scale)) as sampler:
        _assert_profiles(sampler.sample(lattice, length), expected)
    np.testing.assert_array_equal(volume, before)


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
def test_parallel_sampling_preserves_exact_profiles_and_thread_mask(dtype):
    rng = np.random.default_rng(109)
    volume = rng.integers(-1000, 2000, (2, 2, 520)).astype(dtype)
    rows = np.array(
        [
            [0, 0, -FIXED_POINT_SCALE // 2, 0, 0, 1],
            [0, 0, 512 * FIXED_POINT_SCALE + 1, 0, 0, 4096],
            [0, 0, 519 * FIXED_POINT_SCALE + FIXED_POINT_SCALE // 2, 0, 0, -1],
            [3 * FIXED_POINT_SCALE, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, FIXED_POINT_SCALE],
        ],
        np.int32,
    )
    lattice = np.resize(rows, (1024, 6))
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        with closing(CpuRawProfileSampler(volume, scale=FIXED_POINT_SCALE)) as reference:
            expected = reference.sample(lattice, 160)
        with closing(NumbaRawProfileSampler(volume, scale=FIXED_POINT_SCALE, workers=4)) as sampler:
            _assert_profiles(sampler.sample(lattice, 160), expected)
        assert numba.get_num_threads() == 1
    finally:
        numba.set_num_threads(previous)


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
@pytest.mark.parametrize("workers", [1, 4])
def test_full_length_nonlinear_three_axis_interpolation_is_bitwise_equal(dtype, workers):
    rng = np.random.default_rng(812)
    volume = rng.integers(-1024, 3500, (8, 9, 11)).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        volume += rng.normal(0, 0.3, volume.shape).astype(dtype)
    origins = rng.integers(2 * FIXED_POINT_SCALE, 4 * FIXED_POINT_SCALE, (1024, 3))
    steps = rng.integers(-256, 257, (1024, 3))
    steps[~steps.any(axis=1), 0] = 1
    lattice = np.column_stack((origins, steps)).astype(np.int32)
    with closing(CpuRawProfileSampler(volume, scale=FIXED_POINT_SCALE)) as reference:
        expected = reference.sample(lattice, 160)
    with closing(
        NumbaRawProfileSampler(volume, scale=FIXED_POINT_SCALE, workers=workers)
    ) as sampler:
        actual = sampler.sample(lattice, 160)
    np.testing.assert_array_equal(actual.valid_lengths, 160)
    _assert_profiles(actual, expected)


def test_negative_border_and_first_exit_do_not_reenter():
    volume = np.broadcast_to(np.array([10, 20, 30], np.float32), (2, 2, 3))
    lattice = np.array([[0, 0, -4, 0, 0, 1], [0, 0, 8, 0, 0, 2]], np.int32)
    with closing(NumbaRawProfileSampler(volume, scale=4)) as sampler:
        result = sampler.sample(lattice, 6)
    np.testing.assert_array_equal(result.valid_lengths, [0, 1])
    np.testing.assert_array_equal(result.hu, [[0, 0, 0, 0, 0, 0], [30, 0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(result.voxel_indices, [[-1] * 6, [2, -1, -1, -1, -1, -1]])


def test_borrowed_strided_readonly_ct_long_rays_and_empty_batches():
    original = np.arange(2 * 3 * 640, dtype=np.float32).reshape(2, 3, 640)
    volume = original[::-1, :, ::-1]
    volume.flags.writeable = False
    lattice = np.array([[0, 0, 0, 0, 0, 16]], np.int32)
    sampler = NumbaRawProfileSampler(volume, scale=16)
    assert sampler._volume is volume
    with closing(CpuRawProfileSampler(volume, scale=16)) as reference:
        expected = reference.sample(lattice, 160)
    _assert_profiles(sampler.sample(lattice, 160), expected)
    empty = sampler.sample(np.empty((0, 6), np.int32), 160)
    assert empty.hu.shape == (0, 160)
    assert empty.voxel_indices.dtype == np.int64
    sampler.close()
    sampler.close()
    assert sampler._volume is None
    with pytest.raises(RuntimeError, match="closed"):
        sampler.sample(lattice, 160)


@pytest.mark.parametrize("scale", [0, -2, 3, True, 2.5])
def test_invalid_scale_is_rejected(scale):
    with pytest.raises(ValueError, match="scale"):
        NumbaRawProfileSampler(np.zeros((2, 2, 2)), scale=scale)


@pytest.mark.parametrize("workers", [0, -1, True, 2.5])
def test_invalid_worker_request_is_rejected(workers):
    with pytest.raises(ValueError, match="workers"):
        NumbaRawProfileSampler(np.zeros((2, 2, 2)), scale=FIXED_POINT_SCALE, workers=workers)


@pytest.mark.parametrize("capacity", [0, -1, True, 2.5])
def test_invalid_capacity_is_rejected(capacity):
    with pytest.raises(ValueError, match="capacity"):
        NumbaRawProfileSampler(np.zeros((2, 2, 2)), max_rays=capacity, scale=FIXED_POINT_SCALE)


@pytest.mark.parametrize(
    "volume", [np.zeros((2, 2)), np.zeros((2, 0, 2)), np.full((2, 2, 2), np.nan)]
)
def test_invalid_ct_is_rejected(volume):
    with pytest.raises(ValueError, match="finite scalar"):
        NumbaRawProfileSampler(volume, scale=FIXED_POINT_SCALE)


def test_lattice_validation_and_capacity_run_before_jit(monkeypatch):
    def unexpected(*args):
        raise AssertionError("Invalid input reached a compiled kernel")

    monkeypatch.setattr(numba_sampling, "_sample_serial", unexpected)
    sampler = NumbaRawProfileSampler(np.zeros((2, 2, 2)), max_rays=1, scale=FIXED_POINT_SCALE)
    with pytest.raises(ValueError, match="int32"):
        sampler.sample(np.zeros((1, 6), np.int64), 120)
    with pytest.raises(ValueError, match="nonzero"):
        sampler.sample(np.zeros((1, 6), np.int32), 120)
    with pytest.raises(ValueError, match="capacity"):
        sampler.sample(np.tile(np.array([0, 0, 0, 0, 0, 1], np.int32), (2, 1)), 120)
    with pytest.raises(ValueError, match="positive sample"):
        sampler.sample(np.array([[0, 0, 0, 0, 0, 1]], np.int32), 0)
    with pytest.raises(OverflowError, match="int64"):
        sampler.sample(np.array([[0, 0, 0, 1, 0, 0]], np.int32), 2**63)


@pytest.mark.parametrize("count,workers", [(1023, 4), (1024, 1)])
def test_serial_dispatch_does_not_change_mask(monkeypatch, count, workers):
    calls = []

    def serial(volume, lattice, length, scale, shift):
        calls.append(numba.get_num_threads())
        return (
            np.zeros((len(lattice), length), np.float32),
            np.full((len(lattice), length), -1, np.int64),
            np.zeros(len(lattice), np.int64),
        )

    monkeypatch.setattr(numba_sampling, "_sample_serial", serial)
    monkeypatch.setattr(numba_sampling, "_sample_parallel", lambda *args: pytest.fail("parallel"))
    with closing(
        NumbaRawProfileSampler(np.zeros((2, 2, 2)), scale=FIXED_POINT_SCALE, workers=workers)
    ) as sampler:
        lattice = np.tile(np.array([0, 0, 0, 0, 0, 1], np.int32), (count, 1))
        sampler.sample(lattice, 1)
    assert calls == [numba.get_num_threads()]


def test_parallel_worker_cap_and_mask_are_restored_after_failure(monkeypatch):
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("Parallel failure path requires at least two configured Numba workers")
    requested = []

    def fail(*args):
        requested.append(numba.get_num_threads())
        raise RuntimeError("synthetic kernel failure")

    monkeypatch.setattr(numba_sampling, "_sample_parallel", fail)
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        with closing(
            NumbaRawProfileSampler(np.zeros((2, 2, 2)), scale=FIXED_POINT_SCALE, workers=2**20)
        ) as sampler:
            lattice = np.tile(np.array([0, 0, 0, 0, 0, 1], np.int32), (1024, 1))
            with pytest.raises(RuntimeError, match="synthetic kernel failure"):
                sampler.sample(lattice, 1)
        assert requested == [numba.config.NUMBA_NUM_THREADS]
        assert numba.get_num_threads() == 1
    finally:
        numba.set_num_threads(previous)


def test_metadata_identifies_explicit_cpu_backend():
    with closing(NumbaRawProfileSampler(np.zeros((2, 2, 2)), scale=FIXED_POINT_SCALE)) as sampler:
        assert sampler.info.backend == "numba"
        assert sampler.info.ct_uploads == 0
        assert sampler.info.device == "cpu"
        assert sampler.info.adapter_selection == "explicit_numba_cpu_no_fallback"


def test_noncontiguous_lattice_is_borrowed_without_requiring_layout_conversion():
    volume = np.arange(8 * 9 * 10, dtype=np.int16).reshape(8, 9, 10)
    lattice = np.zeros((2, 12), np.int32)[:, ::2]
    lattice[:] = [
        [FIXED_POINT_SCALE, FIXED_POINT_SCALE, FIXED_POINT_SCALE, 4096, 0, 0],
        [0, 0, 0, 0, FIXED_POINT_SCALE, 0],
    ]
    lattice.flags.writeable = False
    with closing(CpuRawProfileSampler(volume, scale=FIXED_POINT_SCALE)) as reference:
        expected = reference.sample(lattice, 120)
    with closing(NumbaRawProfileSampler(volume, scale=FIXED_POINT_SCALE)) as sampler:
        _assert_profiles(sampler.sample(lattice, 120), expected)


def test_concurrent_sampler_instances_return_exact_profiles_and_restore_masks():
    z, y, x = np.indices((16, 16, 16))
    volume = (200 + 7 * z + 3 * y + x).astype(np.float32)
    lattice = np.tile(
        np.array(
            [4 * FIXED_POINT_SCALE, 4 * FIXED_POINT_SCALE, 4 * FIXED_POINT_SCALE, 0, 0, 4096],
            np.int32,
        ),
        (1024, 1),
    )
    with closing(CpuRawProfileSampler(volume, scale=FIXED_POINT_SCALE)) as reference:
        expected = reference.sample(lattice, 120)

    def collect(sampler):
        previous = numba.get_num_threads()
        try:
            numba.set_num_threads(1)
            result = sampler.sample(lattice, 120)
            assert numba.get_num_threads() == 1
            return result
        finally:
            numba.set_num_threads(previous)

    with (
        closing(NumbaRawProfileSampler(volume, scale=FIXED_POINT_SCALE, workers=4)) as first,
        closing(NumbaRawProfileSampler(volume, scale=FIXED_POINT_SCALE, workers=2)) as second,
    ):
        # Compile both selected paths before simultaneous calls from fresh threads.
        _assert_profiles(first.sample(lattice, 120), expected)
        _assert_profiles(second.sample(lattice, 120), expected)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(collect, [first, second]))
        for result in results:
            _assert_profiles(result, expected)
