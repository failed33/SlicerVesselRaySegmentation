"""Compare overlapping CUDA slabs with the host reference, including padded axes."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np
from cuda_ort import cuda_runtime_available


@skipUnless(find_spec("cupy") and cuda_runtime_available(), "CUDA TA36 runtime required")
class CudaRestorationTest(TestCase):
    def test_sliding_and_resampling(self):
        import onnx
        import onnxruntime as ort
        from nnunet_onnx.plans import Plan
        from nnunet_onnx.providers import create_session
        from nnunet_onnx.sliding_window import resample, sliding_logits
        from onnx import TensorProto, helper
        from ta36_inference import cuda
        from ta36_inference.runtime import probability_slabs

        patch = (8, 8, 8)
        plan = Plan((1, 1, 1), patch, (0, 1, 2), (0, 1, 2), "", 3)
        graph = helper.make_graph(
            [
                helper.make_node("Neg", ["image"], ["neg"]),
                helper.make_node("Concat", ["image", "neg"], ["logits"], axis=1),
            ],
            "paired logits",
            [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, *patch])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, *patch])],
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            onnx.save(
                helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
                ),
                path,
            )
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = create_session(path, device="gpu", options=options)
            for shape in [(21, 5, 11), (4, 12, 9)]:
                data = np.random.default_rng(42).standard_normal((1, *shape), dtype=np.float32)
                reference = sliding_logits(data, plan, session, classes=2)
                for nearest in [None, 0, 1, 2]:
                    target = (31, 9, 17)
                    host = np.concatenate(
                        [p for _, p in probability_slabs(reference, target, nearest)], axis=1
                    )
                    result = np.concatenate(
                        [
                            p.get()
                            for _, p in cuda.probability_slabs(
                                data, plan, session, target, nearest, 2
                            )
                        ],
                        axis=1,
                    )
                    np.testing.assert_allclose(result, host, rtol=0, atol=5e-4)
                    np.testing.assert_array_equal(result.argmax(0), host.argmax(0))
                    points = np.arange(0, np.prod(target), 13)
                    compact = np.concatenate(
                        [
                            p.get()
                            for _, p in cuda.probability_slabs(
                                data, plan, session, target, nearest, 2, points=points
                            )
                        ],
                        axis=1,
                    )
                    expected_points = result.reshape(2, -1)[:, points]
                    np.testing.assert_allclose(compact, expected_points, rtol=0, atol=5e-4)
                    np.testing.assert_array_equal(compact.argmax(0), expected_points.argmax(0))
                expected = resample(data, target, (1, 1, 1), (1, 1, 1), order=3)
                actual = cuda.resample_image(data, target, (1, 1, 1), (1, 1, 1), 3)
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_single_plane_patch_with_repeated_starts(self):
        from types import SimpleNamespace

        from cuda_ort import initialize_cuda
        from scipy.special import softmax

        initialize_cuda()
        from ta36_inference import cuda

        plan = SimpleNamespace(patch=(1, 2, 2))
        data = np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2)

        def bind(session, image, logits):
            def run():
                logits[:, 0] = image[:, 0]
                logits[:, 1] = -image[:, 0]

            return run

        restored = np.concatenate(
            [
                p.get()
                for _, p in cuda.probability_slabs(
                    data, plan, None, data.shape[1:], None, 2, bind=bind
                )
            ],
            axis=1,
        )
        np.testing.assert_allclose(
            restored, softmax(np.stack((data[0], -data[0])), axis=0), atol=5e-4
        )

    @skipUnless(find_spec("tensorrt"), "TensorRT localized worker required")
    def test_compiled_engine_matches_the_exported_graph(self):
        import os
        from unittest.mock import patch

        import onnx
        from cuda_ort import initialize_cuda
        from nnunet_onnx.providers import create_session
        from onnx import TensorProto, helper, numpy_helper

        initialize_cuda()
        from ta36_inference import cuda
        from ta36_inference.engines import Engines, bind_engine

        shape = [1, 1, 16, 16, 16]
        random = np.random.default_rng(36)
        weights = {
            "kernel": random.normal(0, 0.2, (2, 1, 3, 3, 3)),
            "scale": np.ones(2),
            "bias": np.zeros(2),
        }
        graph = helper.make_graph(
            [
                helper.make_node("Conv", ["image", "kernel"], ["features"], pads=[1] * 6),
                helper.make_node(
                    "InstanceNormalization", ["features", "scale", "bias"], ["logits"]
                ),
            ],
            "convolution",
            [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, *shape[2:]])],
            [
                numpy_helper.from_array(value.astype(np.float32), name)
                for name, value in weights.items()
            ],
        )
        image = random.standard_normal(shape, dtype=np.float32)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, XDG_CACHE_HOME=tmp):
            path = Path(tmp) / "plain.onnx"
            onnx.save(
                helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
                ),
                path,
            )
            (expected,) = create_session(path, device="cpu").run(None, {"image": image})
            logits = cuda.cp.empty((1, 2, *shape[2:]), dtype=cuda.cp.float32)
            engine = Engines(Path(tmp)).open("plain")
            bind_engine(engine, cuda.cp.asarray(image), logits)()
            np.testing.assert_allclose(logits.get(), np.asarray(expected), rtol=0, atol=0.02)
            with patch("ta36_inference.engines._compile", side_effect=AssertionError):
                Engines(Path(tmp)).open("plain")

    @skipUnless(find_spec("tensorrt"), "TensorRT localized worker required")
    def test_device_score_exhaustion_restarts_ensemble_on_host(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from cuda_ort import initialize_cuda
        from ta36_inference import LABELS, MEMBERS

        initialize_cuda()
        from ta36_inference import cuda, localized

        prepared = SimpleNamespace(
            data=np.ones((1, 3, 3, 3)), shape_cropped=(3, 3, 3), original_spacing=(1, 1, 1)
        )
        plan = SimpleNamespace(spacing=(1, 1, 1), patch=(3, 3, 3))
        result = np.zeros(prepared.shape_cropped, np.uint8)
        attempts = []

        def probabilities(data, plan, name, shape, axis, classes, *, points=None, **options):
            if points is None:
                scout = cuda.cp.ones((classes, *shape), dtype=cuda.cp.float16)
                yield slice(None), scout
                return
            attempts.append(name)
            if attempts == list(MEMBERS[:2]):
                raise cuda.cp.cuda.memory.OutOfMemoryError(1024, 1024)
            slab = cuda.cp.zeros((len(LABELS), points.size), dtype=cuda.cp.float16)
            slab[3 if name == MEMBERS[-1] else 2] = 1
            yield slice(0, points.size), slab

        with TemporaryDirectory() as tmp, patch.object(localized, "Engines") as engines:
            engines.return_value.open.side_effect = lambda name: name
            with patch.object(cuda, "probability_slabs", probabilities):
                metadata = localized.predict(prepared, plan, Path(tmp), result, Path(tmp))
        assert metadata is not None
        self.assertEqual(metadata["score_storage"], "host")
        self.assertEqual(attempts, [*MEMBERS[:2], *MEMBERS])
        np.testing.assert_array_equal(result, 2)
