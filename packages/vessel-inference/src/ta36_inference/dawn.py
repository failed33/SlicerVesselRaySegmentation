"""Run TA36 tiles on reusable, caller-owned Dawn buffers."""

from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
from dawn_ort import DawnHost, DeviceTensor, GpuSession
from nnunet_onnx.plans import Plan
from nnunet_onnx.sliding_window import Array, blend_patches

from ta36_inference import LABELS


def sliding_logits(host: DawnHost, graph: Path, data: Array, plan: Plan) -> Array:
    image_shape = (1, 1, *plan.patch)
    logits_shape = (1, len(LABELS), *plan.patch)
    with ExitStack() as stack:
        image = stack.enter_context(closing(host.empty(image_shape, np.float32)))
        logits = stack.enter_context(closing(host.empty(logits_shape, np.float32)))
        session = stack.enter_context(
            closing(
                GpuSession(
                    host,
                    graph,
                    {"image": DeviceTensor(image, image_shape, np.float32)},
                    {"logits": DeviceTensor(logits, logits_shape, np.float32)},
                )
            )
        )

        def predict_patch(patch: Array) -> Array:
            host.upload(image, patch)
            session.submit()
            return host.read(logits).reshape(logits_shape)

        return blend_patches(data, plan, predict_patch, classes=len(LABELS))
