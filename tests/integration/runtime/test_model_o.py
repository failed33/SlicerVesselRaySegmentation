"""The patch-input reference keeps Q16 fractions, ties and full physical rays, and
ModelO's Dawn runtime equals its CPU runtime on a whole request.

Dawn runs when DAWN_ORT_NATIVE_ASSETS names a native asset set, CUDA when a device
is present; the CPU always runs.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
import SimpleITK as sitk
from cuda_ort import cuda_runtime_available
from model_o import synthetic_model
from model_o_inference import cpu_runtime, cuda_runtime, dawn_runtime
from model_o_inference.runtime import MODEL_FILE, predict_model_o_image
from ray_patch_inference.constants import PATCH_SIZE, RAY_LENGTH
from ray_patch_inference.inputs import reference_patch_inputs
from ray_patch_inference.patch_execution import (
    CpuExecution,
    CudaExecution,
    DawnExecution,
    Execution,
)
from ray_patch_inference.schemas import RayPatchParameters
from ray_patch_inference.stitching import mask_from_logits
from vessel_rays.geometry import FIXED_POINT_SCALE

_ASSETS = os.environ.get("DAWN_ORT_NATIVE_ASSETS")
# The trained-model fixtures' end-to-end logit tolerance; masks compare exactly.
_ATOL, _RTOL = 0.0005, 0.003
_POLYLINES = RayPatchParameters(
    polylines_zyx=[
        [[16.0, 16.0, 10.0], [16.0, 16.0, 13.0]],
        [[1.5, 5.0, 20.0], [1.5, 7.0, 20.0]],
        [[28.0, 29.5, 4.0], [30.0, 29.5, 4.0]],
    ]
)


def stationary(coordinates: list[float], center: int) -> dict[str, np.ndarray]:
    z = np.arange(4096)[:, None, None]
    volume = np.broadcast_to(np.where(z % 2 == 0, 32768, -32768), (4096, 3, 3)).astype(np.float32)
    lattice = np.zeros((len(coordinates), 6), np.int32)
    lattice[:, 0] = np.rint(np.array(coordinates) * FIXED_POINT_SCALE).astype(np.int32)
    lattice[:, 1:3] = FIXED_POINT_SCALE
    hu = np.ones(len(coordinates), np.float32)
    return reference_patch_inputs(volume, lattice, hu, np.array([center, 1, 1]), 1.0)


class Q16ReferenceTest(unittest.TestCase):
    def test_interpolation_retains_one_q16_unit_at_large_coordinates(self):
        quantum = 1 / FIXED_POINT_SCALE
        for base in (300, 3072):
            outputs = stationary([base + 0.5 - quantum, base + 0.5 + quantum], base)
            np.testing.assert_array_equal(outputs["ray_hu"][:, 0], [1, -1])
            np.testing.assert_array_equal(outputs["ray_mask"], True)
            self.assertNotEqual(outputs["origin_zyx_norm"][0, 0], outputs["origin_zyx_norm"][1, 0])

    def test_negative_half_voxel_border_and_even_ties(self):
        quantum = 1 / FIXED_POINT_SCALE
        outputs = stationary([-0.5 - quantum, -0.5, -0.5 + quantum, 0.5, 1.5], 0)
        np.testing.assert_array_equal(outputs["ray_mask"][:, 0], [False, True, True, True, True])
        indices = outputs["voxel_indices"][:, 0]
        np.testing.assert_array_equal(indices[0], -1)
        # The even rounded absolute Z coordinates are 0, 0, 0 and 2.
        np.testing.assert_array_equal(
            indices[1:], [24 * 48**2 + 24 * 48 + 24] * 3 + [26 * 48**2 + 24 * 48 + 24]
        )
        np.testing.assert_array_equal(outputs["ray_hu"][0], 0)
        np.testing.assert_array_equal(outputs["ray_features"][0], 0)


class FullPhysicalReferenceTest(unittest.TestCase):
    def test_rays_continue_beyond_the_patch_with_unscattered_samples(self):
        volume = np.arange(80, dtype=np.float32)[:, None, None] * np.ones((1, 3, 3), np.float32)
        # One voxel per sample along +Z from z = 0; the patch [-14, 34) ends after 33 samples.
        lattice = np.array([[0, 65536, 65536, 65536, 0, 0]], np.int32)
        outputs = reference_patch_inputs(
            volume, lattice, np.array([-4.0], np.float32), np.array([10, 1, 1]), 2.0
        )
        mask = outputs["ray_mask"][0]
        np.testing.assert_array_equal(mask, np.arange(RAY_LENGTH) < 79)
        indices = outputs["voxel_indices"][0]
        local = np.arange(1, 34) + 14
        np.testing.assert_array_equal(indices[:33], local * 48**2 + 24 * 48 + 24)
        np.testing.assert_array_equal(indices[33:], -1)
        np.testing.assert_array_equal(outputs["ray_hu"][0, :79], np.arange(1, 80))
        np.testing.assert_array_equal(outputs["ray_hu"][0, 79:], 0)
        features = outputs["ray_features"][0]
        np.testing.assert_array_equal(features[:79, 0], np.arange(1, 80, dtype=np.float32) / 4)
        np.testing.assert_array_equal(
            features[:79, 1], np.arange(79, dtype=np.float32) / np.float32(78)
        )
        np.testing.assert_array_equal(features[79:], 0)
        np.testing.assert_array_equal(
            outputs["origin_zyx_norm"][0], np.array([14, 24, 24], np.float32) / 48
        )
        np.testing.assert_array_equal(
            outputs["direction_zyx_norm"][0], np.array([1, 0, 0], np.float32) / 48
        )
        patch = outputs["ct_patch"][0]
        np.testing.assert_array_equal(patch[14:, 24, 24], np.arange(34, dtype=np.float32) / 2)
        np.testing.assert_array_equal(patch[:14], 0)

    def test_capacity_padding_rays_stay_inert(self):
        volume = np.ones((4, 4, 4), np.float32)
        lattice = np.array([[-2 * FIXED_POINT_SCALE] * 3 + [0, 0, 0]], np.int32)
        outputs = reference_patch_inputs(
            volume, lattice, np.ones(1, np.float32), np.array([2, 2, 2]), 1.0
        )
        np.testing.assert_array_equal(outputs["ray_mask"], False)
        np.testing.assert_array_equal(outputs["voxel_indices"], -1)
        np.testing.assert_array_equal(outputs["ray_hu"], 0)
        np.testing.assert_array_equal(outputs["ray_features"], 0)
        self.assertEqual(outputs["ct_patch"].shape, (1,) + (PATCH_SIZE,) * 3)


class ModelORuntimeTest(unittest.TestCase):
    directory: Path
    image: sitk.Image

    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls._temporary.name)
        onnx.save(synthetic_model(), cls.directory / MODEL_FILE)
        rng = np.random.default_rng(31)
        volume = rng.normal(40, 60, (32, 32, 32)).astype(np.float32)
        z, y, _ = np.indices(volume.shape)
        volume[(z - 16) ** 2 + (y - 16) ** 2 < 9] += 400
        cls.image = sitk.GetImageFromArray(volume)
        cls.image.SetSpacing((1.1, 0.9, 1.0))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def _infer(self, execution: Execution) -> tuple[np.ndarray, list[np.ndarray], dict]:
        logits: list[np.ndarray] = []

        def record(values: np.ndarray) -> np.ndarray:
            logits.append(values.copy())
            return mask_from_logits(values)

        with (
            mock.patch.object(dawn_runtime, "mask_from_logits", record),
            mock.patch.object(cuda_runtime, "mask_from_logits", record),
            mock.patch.object(cpu_runtime, "mask_from_logits", record),
        ):
            mask, metadata = predict_model_o_image(
                self.image, self.directory, _POLYLINES, execution
            )
        return sitk.GetArrayFromImage(mask).astype(bool), logits, metadata

    def test_cpu_masks_the_synthetic_deposits(self) -> None:
        mask, logits, metadata = self._infer(CpuExecution(queue_depth=2))
        self.assertEqual(len(logits), metadata["patches"])
        self.assertGreater(len(metadata["capacity_groups"]), 1)
        self.assertTrue(mask.any() and not mask.all())
        self.assertEqual(
            (metadata["backend"], metadata["provider"]), ("CPU", "CPUExecutionProvider")
        )

    @unittest.skipIf(_ASSETS is None, "Set DAWN_ORT_NATIVE_ASSETS to run Dawn ModelO inference")
    def test_dawn_equals_the_cpu(self) -> None:
        assert _ASSETS is not None
        self._accept(DawnExecution(assets=Path(_ASSETS).resolve(), queue_depth=2))

    @unittest.skipUnless(
        cuda_runtime_available(), "No CUDA device with ONNX Runtime's CUDA provider"
    )
    def test_cuda_equals_the_cpu(self) -> None:
        self._accept(CudaExecution(queue_depth=2))

    def _accept(self, execution: Execution) -> None:
        expected_mask, expected, _ = self._infer(CpuExecution())
        mask, logits, metadata = self._infer(execution)
        np.testing.assert_array_equal(mask, expected_mask)
        self.assertEqual(len(logits), len(expected))
        deviations = []
        for index, (actual, reference) in enumerate(zip(logits, expected, strict=True)):
            np.testing.assert_allclose(
                actual, reference, atol=_ATOL, rtol=_RTOL, err_msg=f"patch {index}"
            )
            deviations.append(float(np.abs(actual - reference).max()))
        print(f"{metadata['backend']}: max |logit - CPU| per patch {deviations}")


if __name__ == "__main__":
    unittest.main()
