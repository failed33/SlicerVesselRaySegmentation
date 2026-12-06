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
