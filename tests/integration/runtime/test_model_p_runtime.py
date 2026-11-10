"""ModelP's device runtime equals the CPU reference of a whole request.

The request covers three patches near the CT faces, several ray chunks per patch with
a padded last chunk, and most tiles of a small region. CPU checks always run; Dawn
runs when DAWN_ORT_NATIVE_ASSETS names a native asset set, CUDA when a device is
present. Sizes are tiny: 48-ray chunks, 8-voxel tile cores and a 32-voxel CT.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
import onnxruntime as ort
import SimpleITK as sitk
from cuda_ort import cuda_device_available
from model_p_bundle import EMBEDDING, Reference, reference_request, run, write_bundle
from model_p_inference import pipeline
from model_p_inference.accumulation import deposit
from model_p_inference.constants import CHUNK_OUTPUTS, CONTEXT_FEATURES, VOXELS
from model_p_inference.runtime import ModelPExecution, predict_model_p_image
from onnx import TensorProto, helper
from ray_patch_inference.constants import RAY_LENGTH
from ray_patch_inference.inputs import reference_patch_inputs
from ray_patch_inference.schemas import RayPatchParameters
from ray_patch_inference.stitching import mask_from_logits

_ASSETS = os.environ.get("DAWN_ORT_NATIVE_ASSETS")
CHUNK, CORE = 48, 8
# Device logits against the CPU reference: scatter sums differ in float32 order,
# sampled context features by at most eight ulps of the atlas.
RTOL, ATOL = 1e-5, 1e-5
SPACING_ZYX = (1.0, 0.9, 1.1)
PARAMETERS = RayPatchParameters(
    polylines_zyx=[
        [[16.0, 16.0, 10.0], [16.0, 16.0, 13.0]],
        [[1.5, 5.0, 20.0], [1.5, 7.0, 20.0]],
        [[28.0, 29.5, 4.0], [30.0, 29.5, 4.0]],
    ]
)


def _volume() -> np.ndarray:
    rng = np.random.default_rng(31)
    volume = rng.normal(40, 60, (32, 32, 32)).astype(np.float32)
    z, y, x = np.indices(volume.shape)
    volume[(z - 16) ** 2 + (y - 16) ** 2 < 9] += 400
    return volume


class ModelPRuntimeTest(unittest.TestCase):
    directory: Path
    image: sitk.Image
    reference: Reference

    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls._temporary.name)
        write_bundle(cls.directory)
        volume = _volume()
        cls.image = sitk.GetImageFromArray(volume)
        cls.image.SetSpacing(SPACING_ZYX[::-1])
        cls.reference = reference_request(
            volume, SPACING_ZYX, PARAMETERS, cls.directory, ray_chunk=CHUNK, tile_core=CORE
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_request_covers_patches_chunks_tiles_and_faces(self) -> None:
        rays = [len(plan.ray_indices) for plan in self.reference.plans]
        self.assertEqual(len(rays), 3)
        self.assertTrue(all(count > 2 * CHUNK for count in rays))
        self.assertTrue(any(count % CHUNK for count in rays), "No patch pads its last chunk")
        self.assertGreater(self.reference.layout.slots, 8)
        # Rays that leave the CT before their last sample.
        self.assertGreater(int((self.reference.lengths < RAY_LENGTH).sum()), 1000)
        self.assertTrue(self.reference.mask.any() and not self.reference.mask.all())

    def test_rays_graph_deposits_its_embeddings_as_specified(self) -> None:
        model = onnx.load(self.directory / "rays.onnx")
        embedding = helper.make_tensor_value_info(EMBEDDING, TensorProto.FLOAT, None)
        model.graph.output.append(embedding)
        session = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        rays, plan = self.reference.context, self.reference.plans[1]
        chunk_rays = plan.ray_indices[:CHUNK]
        inputs = reference_patch_inputs(
            sitk.GetArrayFromImage(self.image),
            rays.ray_lattice_fp[chunk_rays],
            rays.ray_origin_hu[chunk_rays],
            plan.center_zyx,
            plan.h0,
        )
        del inputs["ct_patch"]
        rng = np.random.default_rng(32)
        inputs[CONTEXT_FEATURES] = rng.standard_normal((CHUNK, 6, RAY_LENGTH)).astype(np.float32)
        *chunk, embeddings = run(session, [*CHUNK_OUTPUTS, EMBEDDING], inputs)
        expected = deposit(embeddings, inputs["voxel_indices"], inputs["ray_mask"], VOXELS)
        np.testing.assert_allclose(chunk[0], expected.total, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(chunk[1], expected.maximum)
        np.testing.assert_array_equal(chunk[2], expected.count)
        self.assertGreater(int(expected.count.sum()), 0)

    def test_reference_is_independent_of_ray_chunk_and_tile_core(self) -> None:
        volume = sitk.GetArrayFromImage(self.image)
        other = reference_request(
            volume, SPACING_ZYX, PARAMETERS, self.directory, ray_chunk=64, tile_core=12
        )
        np.testing.assert_array_equal(other.mask, self.reference.mask)
        for actual, expected in zip(other.logits, self.reference.logits, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)

    @unittest.skipIf(_ASSETS is None, "Set DAWN_ORT_NATIVE_ASSETS to run Dawn ModelP inference")
    def test_dawn_equals_the_cpu_reference(self) -> None:
        assert _ASSETS is not None
        self._accept(
            ModelPExecution(
                backend="dawn",
                assets=Path(_ASSETS).resolve(),
                queue_depth=2,
                ray_chunk_size=CHUNK,
                tile_core=CORE,
            )
        )

    @unittest.skipUnless(cuda_device_available(), "No CUDA device")
    def test_cuda_equals_the_cpu_reference(self) -> None:
        self._accept(
            ModelPExecution(backend="cuda", queue_depth=2, ray_chunk_size=CHUNK, tile_core=CORE)
        )

    def _accept(self, execution: ModelPExecution) -> None:
        logits: list[np.ndarray] = []

        def record(values: np.ndarray) -> np.ndarray:
            logits.append(values.copy())
            return mask_from_logits(values)

        with mock.patch.object(pipeline, "mask_from_logits", record):
            mask, metadata = predict_model_p_image(
                self.image, self.directory, PARAMETERS, execution
            )
        reference = self.reference
        np.testing.assert_array_equal(sitk.GetArrayFromImage(mask).astype(bool), reference.mask)
        self.assertEqual(len(logits), len(reference.logits))
        deviations = []
        for index, (actual, expected) in enumerate(zip(logits, reference.logits, strict=True)):
            np.testing.assert_allclose(
                actual, expected, rtol=RTOL, atol=ATOL, err_msg=f"patch {index}"
            )
            deviations.append(float(np.abs(actual - expected).max()))
        padded = sum(-(-len(plan.ray_indices) // CHUNK) for plan in reference.plans)
        self.assertEqual(metadata["context_tiles"], reference.layout.slots)
        self.assertEqual(metadata["ray_chunks"], padded)
        print(f"{execution.backend}: max |logit - reference| per patch {deviations}")


if __name__ == "__main__":
    unittest.main()
