"""ModelP's device kernels equal their NumPy specifications on Dawn and CUDA.

Dawn runs when DAWN_ORT_NATIVE_ASSETS names a native asset set; CUDA runs when a
device is present. Shapes are tiny; a two-workgroup budget exercises the
grid-stride loops that keep large dispatches within the workgroup limit.
"""

from __future__ import annotations

import os
import unittest
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from cuda_ort import cuda_runtime_available
from model_p_inference.accumulation import Deposits, merge_partials
from model_p_inference.atlas import build_atlas, sample_atlas
from model_p_inference.constants import (
    ATLAS,
    CHUNK_OUTPUTS,
    CONTEXT_FEATURES,
    DECODER_INPUTS,
    LEVELS,
    MAX_WORKGROUPS,
    TILE_SLOTS,
)
from model_p_inference.context import crop_context
from model_p_inference.kernels import (
    AtlasStoreKernel,
    ContextCropKernel,
    ContextSampleKernel,
    MergeKernel,
)
from model_p_inference.tiles import plan_tiles
from ray_patch_inference.constants import PATCH_SIZE, RAY_LENGTH
from ray_patch_inference.inputs import pack_ray_geometry, reference_patch_inputs
from ray_patch_inference.shader_contract import config_dtype, config_record, output_specs
from ray_patch_inference.shaders import patch_shader
from vessel_rays.geometry import FIXED_POINT_SCALE

_ASSETS = os.environ.get("DAWN_ORT_NATIVE_ASSETS")
_BUDGETS = (MAX_WORKGROUPS, 2)
# WGSL bounds float32 division by 2.5 ulp; CUDA divides with correct rounding.
_WGSL_DIVISION_ULPS = 3


def _dawn() -> Any:
    from dawn_ort import DawnHost

    assert _ASSETS is not None
    return DawnHost(Path(_ASSETS).resolve() / "webgpu.py")


def _cuda() -> Any:
    from cuda_ort.host import CudaHost

    return CudaHost()


_DEVICES: dict[str, Callable[[], Any]] = {
    name: open_device
    for name, open_device, available in (
        ("dawn", _dawn, _ASSETS is not None),
        ("cuda", _cuda, cuda_runtime_available()),
    )
    if available
}


@unittest.skipUnless(_DEVICES, "Set DAWN_ORT_NATIVE_ASSETS or provide a CUDA device")
class ModelPKernelParityTest(unittest.TestCase):
    @contextmanager
    def _device(self, name: str) -> Iterator[tuple[Any, ExitStack]]:
        """Open one device; buffers and kernels registered on the stack close first."""
        with self.subTest(device=name), closing(_DEVICES[name]()) as device, ExitStack() as owned:
            yield device, owned

    @staticmethod
    def _upload(device: Any, owned: ExitStack, values: np.ndarray) -> Any:
        buffer = device.empty(values.shape, values.dtype)
        owned.callback(device.release, buffer)
        device.upload(buffer, values)
        device.synchronize()
        return buffer

    @staticmethod
    def _empty(device: Any, owned: ExitStack, shape: tuple[int, ...], dtype: Any) -> Any:
        buffer = device.empty(shape, dtype)
        owned.callback(device.release, buffer)
        return buffer

    def test_context_crop_equals_reference(self) -> None:
        rng = np.random.default_rng(11)
        volume = (rng.standard_normal((9, 10, 11)) * 800).astype(np.float32)
        volume[0, 0, 0], volume[-1, -1, -1] = -1024, 3071
        shape = (8, 12, 20)
        for name in _DEVICES:
            with self._device(name) as (device, owned):
                ct = self._upload(device, owned, volume)
                context = self._empty(device, owned, (1, 1, *shape), np.float32)
                for budget in _BUDGETS:
                    kernel = ContextCropKernel(
                        device, ct, volume.shape, context, shape, max_workgroups=budget
                    )
                    owned.callback(kernel.close)
                    # Both ends leave the CT; the second crop reuses the kernel.
                    for lower in ((-3, 2, -6), (4, -5, 0)):
                        # The record stays alive until the read synchronizes.
                        record = kernel.dispatch(lower)
                        actual = device.read(context, np.float32)
                        expected = crop_context(volume, lower, shape).reshape(-1)
                        if name == "cuda":
                            np.testing.assert_array_equal(actual, expected)
                        else:
                            np.testing.assert_array_max_ulp(actual, expected, _WGSL_DIVISION_ULPS)
                        self.assertLessEqual(int(record["invocations"][0]), budget * 64)

    def test_atlas_store_equals_reference(self) -> None:
        rng = np.random.default_rng(14)
        lattice = np.array([[0, 0, 0, 0, 0, 3 * FIXED_POINT_SCALE // 2]], np.int64)
        layout = plan_tiles(
            lattice[:, :3],
            lattice[:, 3:],
            np.array([6]),
            core=4,
            halo=4,
            spatial_strides=((1, 2, 2), (2, 2, 2)),
            channels=3,
        )
        encoded = [
            [
                rng.standard_normal((1, 3, *shape)).astype(np.float32)
                for shape in layout.level_shapes
            ]
            for _ in range(layout.slots)
        ]
        expected = build_atlas(layout, encoded)
        for name in _DEVICES:
            with self._device(name) as (device, owned):
                buffers = {
                    **{
                        level: self._empty(device, owned, (1, 3, *shape), np.float32)
                        for level, shape in zip(LEVELS, layout.level_shapes, strict=True)
                    },
                    **{
                        atlas: self._empty(device, owned, layout.atlas_shape(index), np.float32)
                        for index, atlas in enumerate(ATLAS)
                    },
                }
                for budget in _BUDGETS:
                    kernel = AtlasStoreKernel(device, buffers, layout, max_workgroups=budget)
                    owned.callback(kernel.close)
                    # Later slots first: each store touches its own slot only.
                    for slot in reversed(range(layout.slots)):
                        for level, values in zip(LEVELS, encoded[slot], strict=True):
                            device.upload(buffers[level], values)
                        records = kernel.dispatch(slot)
                        device.synchronize()
                        self.assertTrue(all(r["invocations"][0] <= budget * 64 for r in records))
                    for index, atlas in enumerate(ATLAS):
                        actual = device.read(buffers[atlas], np.float32)
                        np.testing.assert_array_equal(actual, expected[index].reshape(-1))

    def test_context_sampling_equals_reference(self) -> None:
        rng = np.random.default_rng(15)
        rays, chunk, channels = 150, 64, 2
        origins = rng.integers(-3 * FIXED_POINT_SCALE, 14 * FIXED_POINT_SCALE, (rays, 3))
        steps = rng.integers(-FIXED_POINT_SCALE // 4, FIXED_POINT_SCALE // 4, (rays, 3))
        lattice = np.column_stack([origins, steps]).astype(np.int32)
        lengths = rng.integers(0, RAY_LENGTH + 1, rays)
        lengths[0] = RAY_LENGTH
        planned = plan_tiles(
            lattice[:, :3],
            lattice[:, 3:],
            lengths,
            core=4,
            halo=4,
            spatial_strides=((1, 2, 2), (2, 2, 2)),
            channels=channels,
        )
        # Dropping the tile holding most samples leaves corners without a tile in the region.
        rows, samples = np.nonzero(np.arange(RAY_LENGTH) < lengths[:, None])
        voxels = (lattice[rows, :3] + (samples[:, None] + 1) * lattice[rows, 3:]) >> 16
        tiles, counts = np.unique(
            (voxels - planned.region_lower) // planned.core, axis=0, return_counts=True
        )
        dropped = np.flatnonzero(np.all(planned.tiles == tiles[np.argmax(counts)], axis=1))
        layout = replace(planned, tiles=np.delete(planned.tiles, dropped, axis=0))
        atlas = tuple(
            (rng.standard_normal(layout.atlas_shape(level)) * 3).astype(np.float32)
            for level in range(len(ATLAS))
        )
        # The last chunk's padding rows are invalid everywhere.
        padding = -rays % chunk
        lattice = np.concatenate([lattice, np.zeros((padding, 6), np.int32)])
        mask = np.arange(RAY_LENGTH) < np.concatenate([lengths, np.zeros(padding, int)])[:, None]
        expected = sample_atlas(atlas, layout, lattice, mask)
        # Trilinear sums of eight weighted values round within eight ulps of the atlas.
        atol = 8 * np.spacing(max(np.abs(cells).max() for cells in atlas))
        origin_hu = np.ones(len(lattice), np.float32)
        for name in _DEVICES:
            with self._device(name) as (device, owned):
                buffers = {
                    "ray_geometry": self._upload(
                        device, owned, pack_ray_geometry(lattice, origin_hu)
                    ),
                    "ray_mask": self._empty(device, owned, (chunk, RAY_LENGTH), np.bool_),
                    TILE_SLOTS: self._upload(device, owned, layout.slot_grid()),
                    **{
                        level: self._upload(device, owned, cells)
                        for level, cells in zip(ATLAS, atlas, strict=True)
                    },
                    CONTEXT_FEATURES: self._empty(
                        device, owned, (chunk, len(ATLAS) * channels, RAY_LENGTH), np.float32
                    ),
                }
                for budget in _BUDGETS:
                    kernel = ContextSampleKernel(
                        device, buffers, layout, chunk, max_workgroups=budget
                    )
                    owned.callback(kernel.close)
                    for start in range(0, len(lattice), chunk):
                        rows = slice(start, start + chunk)
                        chunk_mask = np.ascontiguousarray(mask[rows])
                        device.upload(buffers["ray_mask"], chunk_mask)
                        record = kernel.dispatch(start)
                        actual = device.read(buffers[CONTEXT_FEATURES], np.float32).reshape(
                            expected[rows].shape
                        )
                        message = f"{name} chunk at {start}, budget {budget}"
                        masked = np.broadcast_to(~chunk_mask[:, None], actual.shape)
                        np.testing.assert_array_equal(actual[masked], 0, err_msg=message)
                        np.testing.assert_allclose(
                            actual, expected[rows], rtol=0, atol=atol, err_msg=message
                        )
                        self.assertLessEqual(int(record["invocations"][0]), budget * 64)

    def test_merge_equals_reference(self) -> None:
        rng = np.random.default_rng(12)
        voxels, hidden = 300, 16
        chunks = []
        for _ in range(3):
            maximum = rng.standard_normal((voxels, hidden)).astype(np.float32)
            maximum[rng.random((voxels, hidden)) < 0.4] = -np.inf
            total = rng.standard_normal((voxels, hidden)).astype(np.float32)
            chunks.append(Deposits(total, maximum, rng.integers(0, 5, voxels).astype(np.float32)))
        expected = None
        for chunk in chunks:
            expected = merge_partials(expected, chunk)
        assert expected is not None
        shapes = {name: (voxels, hidden) for name in (*CHUNK_OUTPUTS[:2], *DECODER_INPUTS[:2])}
        shapes |= {CHUNK_OUTPUTS[2]: (voxels,), DECODER_INPUTS[2]: (voxels,)}
        for name in _DEVICES:
            with self._device(name) as (device, owned):
                buffers = {
                    tensor: self._empty(device, owned, shape, np.float32)
                    for tensor, shape in shapes.items()
                }
                for budget in _BUDGETS:
                    kernel = MergeKernel(device, buffers, voxels, hidden, max_workgroups=budget)
                    owned.callback(kernel.close)
                    # Uploaded arrays and records stay alive until the reads synchronize.
                    records = []
                    for index, chunk in enumerate(chunks):
                        partials = (chunk.total, chunk.maximum, chunk.count)
                        for tensor, values in zip(CHUNK_OUTPUTS, partials, strict=True):
                            device.upload(buffers[tensor], values)
                        # The first chunk overwrites the previous budget's accumulators.
                        records.append(kernel.dispatch(first_chunk=index == 0))
                    merged = (expected.total, expected.maximum, expected.count)
                    for tensor, values in zip(DECODER_INPUTS, merged, strict=True):
                        actual = device.read(buffers[tensor], np.float32)
                        np.testing.assert_array_equal(actual, values.reshape(-1), err_msg=tensor)

    def test_ray_chunks_share_one_geometry_upload(self) -> None:
        rng = np.random.default_rng(13)
        volume_shape = (30, 34, 38)
        volume = (rng.standard_normal(volume_shape) * 300 + 100).astype(np.float32)
        rays, chunk = 150, 64
        origins = rng.uniform(-0.5, np.array(volume_shape) - 0.5, (rays, 3))
        steps = rng.uniform(-0.6, 0.6, (rays, 3))
        lattice = np.rint(np.column_stack((origins, steps)) * FIXED_POINT_SCALE).astype(np.int32)
        origin_hu = rng.uniform(-300, 600, rays).astype(np.float32)
        # The last chunk's padding rows are stationary rays before the grid.
        padding = -rays % chunk
        stationary = np.tile([-2 * FIXED_POINT_SCALE] * 3 + [0] * 3, (padding, 1))
        lattice = np.concatenate([lattice, stationary.astype(np.int32)])
        origin_hu = np.concatenate([origin_hu, np.ones(padding, np.float32)])
        center, h0 = np.array([15, 17, 19]), 250.0
        corner_z, corner_y, corner_x = (int(value) for value in center - PATCH_SIZE // 2)
        specs = output_specs(chunk)
        untouched = np.full((1, *(PATCH_SIZE,) * 3), -7.0, np.float32)
        for name in _DEVICES:
            with self._device(name) as (device, owned):
                storage = {
                    "volume_zyx": self._upload(device, owned, volume),
                    "ray_geometry": self._upload(
                        device, owned, pack_ray_geometry(lattice, origin_hu)
                    ),
                    "config": self._empty(device, owned, (config_dtype().itemsize,), np.uint8),
                    **{
                        spec.name: self._empty(device, owned, spec.shape, spec.dtype)
                        for spec in specs
                    },
                }
                kernel = device.kernel(patch_shader(device.shader_target), storage)
                owned.callback(kernel.close)
                for start in range(0, len(lattice), chunk):
                    rows = slice(start, start + chunk)
                    config = config_record(
                        volume_shape, chunk, h0, (corner_z, corner_y, corner_x), ray_start=start
                    )
                    device.upload(storage["config"], config)
                    expected = reference_patch_inputs(
                        volume, lattice[rows], origin_hu[rows], center, h0
                    )
                    if start:
                        # Later chunks dispatch only their rays and leave ct_patch alone.
                        device.upload(storage["ct_patch"], untouched)
                        expected["ct_patch"] = untouched
                    kernel.dispatch(chunk + (0 if start else PATCH_SIZE**3))
                    for spec in specs:
                        actual = device.read(storage[spec.name], spec.dtype).reshape(spec.shape)
                        message = f"{spec.name} of the chunk at {start}"
                        if spec.dtype.kind in "biu":
                            np.testing.assert_array_equal(
                                actual, expected[spec.name], err_msg=message
                            )
                        else:
                            atol = 0.0003 if spec.name == "ray_features" else 0.0001
                            np.testing.assert_allclose(
                                actual, expected[spec.name], atol=atol, rtol=3e-5, err_msg=message
                            )
                mask = device.read(storage["ray_mask"], np.bool_).reshape(chunk, RAY_LENGTH)
                self.assertFalse(mask[chunk - padding :].any())


if __name__ == "__main__":
    unittest.main()
