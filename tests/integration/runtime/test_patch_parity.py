"""ModelO's patch kernel equals the raw-profile kernel with patch index masking.

Runs on Dawn when DAWN_ORT_NATIVE_ASSETS names an extracted native asset set.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
from model_o import generate
from ray_patch_inference.constants import PATCH_SIZE, RAY_LENGTH
from ray_patch_inference.inputs import PackedRayCase
from vessel_rays.geometry import FIXED_POINT_SCALE

_ASSETS = os.environ.get("DAWN_ORT_NATIVE_ASSETS")


def mask_to_patch(
    indices: np.ndarray, lengths: np.ndarray, shape: tuple[int, ...], corner: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ModelO validity and patch-local indices, -1 off-patch, from raw samples."""
    valid = np.arange(RAY_LENGTH) < lengths[:, None]
    local = np.stack(np.unravel_index(np.maximum(indices, 0), shape), axis=-1) - corner
    inside = valid & np.all((local >= 0) & (local < PATCH_SIZE), axis=-1)
    patch = np.ravel_multi_index(
        tuple(np.moveaxis(np.where(inside[..., None], local, 0), -1, 0)), (PATCH_SIZE,) * 3
    )
    return valid, np.where(inside, patch, -1)


@unittest.skipIf(_ASSETS is None, "Set DAWN_ORT_NATIVE_ASSETS to run GPU kernel parity")
class PatchKernelParityTest(unittest.TestCase):
    def test_patch_inputs_equal_masked_raw_profiles(self) -> None:
        from dawn_ort import DawnHost
        from ray_patch_inference.dawn_inputs import DawnPatchInputs
        from vessel_rays.gpu_sampling import GpuRawProfileSampler

        assert _ASSETS is not None
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as resources:
            directory = Path(temporary)
            generate(directory)
            manifest = json.loads((directory / "model_o.json").read_text())
            geometry = np.fromfile(directory / manifest["geometry"], np.uint32).reshape(-1, 7)
            # The raw contract excludes stationary rays; ModelO also samples those.
            moving = np.any(geometry[:, 4:] != 0, axis=1)
            padding = np.all(
                geometry[:, 1:].view(np.int32) == [-2 * FIXED_POINT_SCALE] * 3 + [0] * 3, axis=1
            )
            lattice = geometry[moving, 1:].view(np.int32)
            shape = tuple(manifest["volume_shape"])
            host = DawnHost(Path(_ASSETS).resolve() / "webgpu.py")
            resources.callback(host.close)
            ct = host.empty(shape, np.float32)
            resources.callback(ct.close)
            scattered = unscattered = 0
            for spec in manifest["cases"]:
                volume = np.fromfile(directory / spec["volume"], np.float32).reshape(shape)
                center = np.array(spec["center"])
                host.upload(ct, volume)
                case = PackedRayCase(volume, (1, 1, 1), geometry, center, spec["h0"])
                with closing(DawnPatchInputs(host, case, ct_buffer=ct, initialize=False)) as patch:
                    patch.write_geometry(geometry)
                    patch.generate(center, spec["h0"])
                    buffers = patch.input_buffers
                    hu, mask, indices = (
                        host.read(buffers[name], dtype).reshape(-1, RAY_LENGTH)
                        for name, dtype in (
                            ("ray_hu", np.float32),
                            ("ray_mask", np.bool_),
                            ("voxel_indices", np.int64),
                        )
                    )
                sampler = GpuRawProfileSampler(host, volume, len(lattice), scale=FIXED_POINT_SCALE)
                with closing(sampler):
                    raw = sampler.sample(lattice, RAY_LENGTH)
                corner = center - PATCH_SIZE // 2
                valid, patch_indices = mask_to_patch(
                    raw.voxel_indices, raw.valid_lengths, shape, corner
                )
                with self.subTest(case=spec["name"]):
                    np.testing.assert_array_equal(mask[moving], valid)
                    np.testing.assert_array_equal(indices[moving], patch_indices)
                    # Both kernels call the same sampleHU on the same device.
                    np.testing.assert_array_equal(hu[moving], raw.hu)
                    # Capacity padding never becomes valid and never scatters.
                    self.assertFalse(mask[padding].any())
                    np.testing.assert_array_equal(indices[padding], -1)
                scattered += int((patch_indices >= 0).sum())
                unscattered += int((valid & (patch_indices < 0)).sum())
            # The fixtures exercise scattered samples and physical samples beyond the patch.
            self.assertTrue(padding.any())
            self.assertGreater(scattered, 0)
            self.assertGreater(unscattered, 0)


if __name__ == "__main__":
    unittest.main()
