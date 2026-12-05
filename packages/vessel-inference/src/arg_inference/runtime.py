"""Shared ONNX serving for the inspected scalar binary ARG native-plans model.

The image pipeline preserves nnU-Net 2.8.1 resampling and FP16 accumulation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import numpy as np
import onnxruntime as ort
import SimpleITK as sitk
from nnunet_onnx.sliding_window import (
    Array,
    Prepared,
    preprocess,
    resample,
    sliding_logits,
)
from nnunet_onnx.sliding_window import (
    gaussian as gaussian,
)
from nnunet_onnx.sliding_window import (
    separate_axis as separate_axis,
)
from nnunet_onnx.sliding_window import (
    steps as steps,
)
from numpy.typing import NDArray

from arg_inference.plans import Plan, load_plan
from arg_inference.providers import Device, provider_node_counts
from arg_inference.providers import create_session as create_provider_session


def restore(logits: Array, prepared: Prepared, plan: Plan) -> NDArray[np.uint8]:
    """Restore ARG logits through the recorded transforms to a native label volume."""
    restored_logits = resample(
        logits, prepared.shape_cropped, plan.spacing, prepared.original_spacing
    )
    result = np.zeros(prepared.shape_before, dtype=np.uint8)
    result[prepared.bbox] = restored_logits.argmax(axis=0).astype(np.uint8)
    return result.transpose(plan.inverse)


def _validate_session(session: ort.InferenceSession, plan: Plan) -> None:
    metadata = session.get_modelmeta().custom_metadata_map
    expected = metadata.get("plans_sha256")
    if expected != json.dumps(plan.sha256):
        raise ValueError("ONNX model and preprocessing plans hashes disagree")
    for name, expected in (
        ("preprocessing", "native-plans"),
        ("configuration", "3d_fullres"),
    ):
        if metadata.get(name) != json.dumps(expected):
            raise ValueError(f"ONNX model {name} metadata differs from the ARG contract")
    for nodes, name, channels in (
        (session.get_inputs(), "image", 1),
        (session.get_outputs(), "logits", 2),
    ):
        if len(nodes) != 1 or nodes[0].name != name or nodes[0].type != "tensor(float)":
            raise ValueError(f"ARG ONNX requires one FP32 {name} tensor")
        shape = nodes[0].shape
        if len(shape) != 5 or any(
            isinstance(actual, int) and actual != expected
            for actual, expected in zip(shape, (1, channels, *plan.patch))
        ):
            raise ValueError(f"ARG ONNX {name} shape differs from the planned patch")


def _model_precision(session: ort.InferenceSession) -> str:
    precision = session.get_modelmeta().custom_metadata_map.get("precision")
    if precision is None:
        return "unspecified"
    try:
        value = json.loads(precision)
    except json.JSONDecodeError as error:
        raise ValueError("ONNX model precision metadata must be a JSON string") from error
    if not isinstance(value, str):
        raise ValueError("ONNX model precision metadata must be a JSON string")
    return value


def create_session(
    model: Path, plan: Plan, threads: int = 4, *, device: Device = "auto"
) -> ort.InferenceSession:
    """Open the exported ARG model with the requested native execution devices."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = create_provider_session(str(model), device=device, options=options)
    _validate_session(session, plan)
    # Reject malformed precision metadata with the other session checks.
    _model_precision(session)
    return session


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def predict_file(
    input_path: Path, output: Path, model: Path, plan: Plan, *, device: Device = "auto"
) -> dict[str, object]:
    """Run ARG on an image file and write the resulting native-grid segmentation."""
    reference = sitk.ReadImage(str(input_path))
    if reference.GetDimension() != 3 or reference.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("ARG input must be a scalar 3D CT")
    reference = sitk.Cast(reference, sitk.sitkFloat32)
    oriented = sitk.DICOMOrient(reference, "LPS")
    data = sitk.GetArrayFromImage(oriented)[None]
    if not np.isfinite(data).all():
        raise ValueError("ARG input contains non-finite intensities")
    session = create_session(model, plan, device=device)
    precision = _model_precision(session)
    prepared = preprocess(data, tuple(oriented.GetSpacing()[::-1]), plan)
    mask = sitk.GetImageFromArray(
        restore(sliding_logits(prepared.data, plan, session), prepared, plan)
    )
    mask.CopyInformation(oriented)
    original_orientation = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
        reference.GetDirection()
    )
    mask = sitk.DICOMOrient(mask, original_orientation)
    if mask.GetSize() != reference.GetSize() or any(
        not np.allclose(actual, expected, rtol=0, atol=1e-6)
        for actual, expected in [
            (mask.GetSpacing(), reference.GetSpacing()),
            (mask.GetOrigin(), reference.GetOrigin()),
            (mask.GetDirection(), reference.GetDirection()),
        ]
    ):
        raise ValueError("ARG output physical grid differs from input")
    mask.CopyInformation(reference)
    sitk.WriteImage(mask, str(output), useCompression=True)
    return {
        "shape": list(reference.GetSize()),
        "preprocessed_shape": list(prepared.data.shape),
        "providers": session.get_providers(),
        "provider_node_counts": provider_node_counts(session),
        "accumulation": "native-fp16",
        "inference_runtime": "onnxruntime",
        "available_devices": [
            {
                "provider": ep.ep_name,
                "type": ep.device.type.name,
                "id": ep.device.device_id,
            }
            for ep in ort.get_ep_devices()
        ],
        "device_preference": device,
        "model_precision": precision,
        "model_sha256": _sha256(model),
        "plans_sha256": plan.sha256,
    }


def main() -> None:
    """Run the ARG file-inference command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "npu", "gpu", "cpu"), default="auto")
    args = parser.parse_args()
    start = time.perf_counter()
    result = predict_file(
        args.input, args.output, args.model, load_plan(args.plans), device=args.device
    )
    result["seconds"] = time.perf_counter() - start
    print(json.dumps(result))


if __name__ == "__main__":
    main()
