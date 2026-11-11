"""ModelP's device runtimes equal its CPU runtime on a whole request.

The request covers three patches near the CT faces, several ray chunks per patch with
a padded last chunk, and most tiles of a small region. CPU checks always run; Dawn
runs when DAWN_ORT_NATIVE_ASSETS names a native asset set, CUDA when a device is
present. Sizes are tiny: 48-ray chunks, 8-voxel tile cores and a 32-voxel CT.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
import SimpleITK as sitk
from cuda_ort import cuda_runtime_available
from model_p_bundle import EMBEDDING, write_bundle
from model_p_inference import cpu_runtime, pipeline
from model_p_inference.accumulation import deposit
from model_p_inference.constants import CHUNK_OUTPUTS, CONTEXT_FEATURES, VOXELS
from model_p_inference.runtime import ModelPExecution, predict_model_p_image
from onnx import TensorProto, helper
from ray_patch_inference.constants import RAY_LENGTH, V6_RAY_GEOMETRY
from ray_patch_inference.cpu import open_cpu_session, run_dense
from ray_patch_inference.inputs import reference_patch_inputs
from ray_patch_inference.patch_execution import (
    CpuExecution,
    CudaExecution,
    DawnExecution,
    Execution,
)
from ray_patch_inference.planning import V6_PATCH_SETTINGS, build_patch_plans
from ray_patch_inference.preparation import prepare_ray_context
from ray_patch_inference.schemas import RayPatchParameters
from ray_patch_inference.stitching import mask_from_logits
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.sampling import physical_lengths

_ASSETS = os.environ.get("DAWN_ORT_NATIVE_ASSETS")
CHUNK, CORE = 48, 8
# Device logits against the CPU: scatter sums differ in float32 order, sampled
# context features by at most eight ulps of the atlas.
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


@dataclass(frozen=True)
class Inference:
    """A request's merged mask, each patch's logits in plan order and the metadata."""

    mask: np.ndarray
    logits: list[np.ndarray]
    metadata: dict[str, object]


class ModelPRuntimeTest(unittest.TestCase):
    directory: Path
    volume: np.ndarray
    image: sitk.Image
    cpu: Inference

    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls._temporary.name)
        write_bundle(cls.directory)
        cls.volume = _volume()
        cls.image = sitk.GetImageFromArray(cls.volume)
        cls.image.SetSpacing(SPACING_ZYX[::-1])
        cls.cpu = cls._infer(CpuExecution())

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    @classmethod
    def _infer(cls, device: Execution, chunk: int = CHUNK, core: int = CORE) -> Inference:
        logits: list[np.ndarray] = []

        def record(values: np.ndarray) -> np.ndarray:
            logits.append(values.copy())
            return mask_from_logits(values)

        execution = ModelPExecution(device, chunk, core)
        with (
            mock.patch.object(pipeline, "mask_from_logits", record),
            mock.patch.object(cpu_runtime, "mask_from_logits", record),
        ):
            mask, metadata = predict_model_p_image(cls.image, cls.directory, PARAMETERS, execution)
        return Inference(sitk.GetArrayFromImage(mask).astype(bool), logits, metadata)

    def test_request_covers_patches_chunks_tiles_and_faces(self) -> None:
        metadata = self.cpu.metadata
        self.assertEqual(metadata["capacity_groups"], [{"capacity": CHUNK, "patches": 3}])
        self.assertEqual(len(self.cpu.logits), 3)
        gathered, padded = metadata["gathered_ray_slots"], metadata["padded_ray_slots"]
        assert isinstance(gathered, int) and isinstance(padded, int)
        self.assertGreater(gathered, 3 * 2 * CHUNK)
        self.assertGreater(padded, gathered, "No patch pads its last chunk")
        self.assertEqual(metadata["ray_chunks"], padded // CHUNK)
        assert isinstance(metadata["context_tiles"], int)
        self.assertGreater(metadata["context_tiles"], 8)
        self.assertEqual(
            (metadata["backend"], metadata["provider"]), ("CPU", "CPUExecutionProvider")
        )
        # Rays that leave the CT before their last sample.
        lattice = self._rays().ray_lattice_fp
        lengths = physical_lengths(lattice, self.volume.shape, RAY_LENGTH, FIXED_POINT_SCALE)
        self.assertGreater(int((lengths < RAY_LENGTH).sum()), 1000)
        self.assertTrue(self.cpu.mask.any() and not self.cpu.mask.all())

    def test_rays_graph_deposits_its_embeddings_as_specified(self) -> None:
        model = onnx.load(self.directory / "rays.onnx")
        embedding = helper.make_tensor_value_info(EMBEDDING, TensorProto.FLOAT, None)
        model.graph.output.append(embedding)
        session = open_cpu_session(model.SerializeToString(), "rays.onnx with embeddings")
        rays = self._rays()
        settings = replace(V6_PATCH_SETTINGS, overlap=PARAMETERS.overlap)
        plan = build_patch_plans(rays, settings, polylines_zyx=PARAMETERS.polylines_zyx)[1]
        chunk_rays = plan.ray_indices[:CHUNK]
        inputs = reference_patch_inputs(
            self.volume,
            rays.ray_lattice_fp[chunk_rays],
            rays.ray_origin_hu[chunk_rays],
            plan.center_zyx,
            plan.h0,
        )
        del inputs["ct_patch"]
        rng = np.random.default_rng(32)
        inputs[CONTEXT_FEATURES] = rng.standard_normal((CHUNK, 6, RAY_LENGTH)).astype(np.float32)
        *chunk, embeddings = run_dense(session, [*CHUNK_OUTPUTS, EMBEDDING], inputs)
        expected = deposit(embeddings, inputs["voxel_indices"], inputs["ray_mask"], VOXELS)
        np.testing.assert_allclose(chunk[0], expected.total, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(chunk[1], expected.maximum)
        np.testing.assert_array_equal(chunk[2], expected.count)
        self.assertGreater(int(expected.count.sum()), 0)

    def test_cpu_is_independent_of_ray_chunk_and_tile_core(self) -> None:
        other = self._infer(CpuExecution(), chunk=64, core=12)
        np.testing.assert_array_equal(other.mask, self.cpu.mask)
        for actual, expected in zip(other.logits, self.cpu.logits, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)

    @unittest.skipIf(_ASSETS is None, "Set DAWN_ORT_NATIVE_ASSETS to run Dawn ModelP inference")
    def test_dawn_equals_the_cpu(self) -> None:
        assert _ASSETS is not None
        self._accept(DawnExecution(assets=Path(_ASSETS).resolve(), queue_depth=2))

    @unittest.skipUnless(
        cuda_runtime_available(), "No CUDA device with ONNX Runtime's CUDA provider"
    )
    def test_cuda_equals_the_cpu(self) -> None:
        self._accept(CudaExecution(queue_depth=2))

    def _rays(self):
        return prepare_ray_context(
            polylines_zyx=PARAMETERS.polylines_zyx,
            volume=self.volume,
            geometry=V6_RAY_GEOMETRY,
            spacing_zyx=SPACING_ZYX,
        )

    def _accept(self, device: Execution) -> None:
        actual = self._infer(device)
        np.testing.assert_array_equal(actual.mask, self.cpu.mask)
        self.assertEqual(len(actual.logits), len(self.cpu.logits))
        deviations = []
        for index, (logits, expected) in enumerate(
            zip(actual.logits, self.cpu.logits, strict=True)
        ):
            np.testing.assert_allclose(
                logits, expected, rtol=RTOL, atol=ATOL, err_msg=f"patch {index}"
            )
            deviations.append(float(np.abs(logits - expected).max()))
        for fact in ("ray_chunks", "context_tiles", "padded_ray_slots"):
            self.assertEqual(actual.metadata[fact], self.cpu.metadata[fact], fact)
        backend = actual.metadata["backend"]
        print(f"{backend}: max |logit - CPU| per patch {deviations}")


if __name__ == "__main__":
    unittest.main()
