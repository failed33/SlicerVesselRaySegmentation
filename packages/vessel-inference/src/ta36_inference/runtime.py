"""TA36 fold-4 sliding-window ensemble on the submitted CTA grid."""

from __future__ import annotations

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import SimpleITK as sitk
from nnunet_onnx.plans import load_plan
from nnunet_onnx.providers import Device, create_session, provider_node_counts
from nnunet_onnx.sliding_window import preprocess, resample, separate_axis, sliding_logits
from scipy.ndimage import map_coordinates
from scipy.special import softmax
from skimage.measure import label

from ta36_inference import LABELS, MEMBERS


def probability_slabs(logits, shape, nearest_axis):
    """Restore voxel-centred logits, then normalize across classes on the target grid."""
    axes = [(np.arange(n) + 0.5) * old / n - 0.5 for old, n in zip(logits.shape[1:], shape)]
    if nearest_axis is not None:
        axes[nearest_axis] = np.floor(axes[nearest_axis] + 0.5)
    step = max(1, (128 << 20) // (4 * len(LABELS) * shape[1] * shape[2]))
    for z in range(0, shape[0], step):
        slab = slice(z, min(z + step, shape[0]))
        depth = axes[0][slab].clip(0, logits.shape[1] - 1)
        first = int(np.floor(depth[0]))
        last = int(np.ceil(depth[-1])) + 1
        coords = np.array(np.meshgrid(depth - first, axes[1], axes[2], indexing="ij"))
        restored = np.stack(
            [
                map_coordinates(
                    channel[first:last].astype(np.float32), coords, order=1, mode="nearest"
                )
                for channel in logits
            ]
        )
        yield slab, softmax(restored, axis=0).astype(np.float16)


def predict_file(image: Path, bundle: Path, output: Path, device: Device = "auto") -> dict:
    if json.loads((bundle / "labels.json").read_text()) != LABELS:
        raise ValueError("TA36 bundle label order differs from the published classes")
    plan = load_plan(bundle / "plans.json", image_order=3, model="TA36")

    def open_member(name):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        return create_session(bundle / f"{name}.onnx", device=device, options=options)

    session = open_member(MEMBERS[0])
    providers = {MEMBERS[0]: provider_node_counts(session)}
    cuda = None
    if providers[MEMBERS[0]].get("CUDAExecutionProvider") and find_spec("cupy") is not None:
        from ta36_inference import cuda

    reference = sitk.ReadImage(str(image))
    if reference.GetDimension() != 3 or reference.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("TA36 requires a scalar 3D CTA")
    oriented = sitk.DICOMOrient(reference, "LPS")
    data = sitk.GetArrayFromImage(oriented)[None]
    if not np.isfinite(data).all():
        raise ValueError("Non-finite CTA intensities")
    prepared = preprocess(
        data,
        oriented.GetSpacing()[::-1],
        plan,
        image_order=3,
        resampler=cuda.resample_image if cuda else resample,
    )
    del data
    shape = prepared.shape_cropped
    mask = np.zeros(prepared.shape_before, dtype=np.uint8)
    cropped = mask[prepared.bbox]
    axis = separate_axis(plan.spacing, prepared.original_spacing)
    with TemporaryDirectory(dir=output.parent) as tmp:
        # The full native-grid 37-class accumulator can exceed physical RAM.
        summed = np.memmap(
            Path(tmp) / "scores",
            mode="w+",
            dtype=np.float16,
            shape=(shape[0], len(LABELS), *shape[1:]),
        )
        for name in MEMBERS:
            if name != MEMBERS[0]:
                session = open_member(name)
                providers[name] = provider_node_counts(session)
            if cuda is not None and providers[name].get("CUDAExecutionProvider"):
                for slab, probabilities in cuda.probability_slabs(
                    prepared.data, plan, session, shape, axis, len(LABELS)
                ):
                    cuda.accumulate(
                        summed,
                        slab,
                        probabilities,
                        first=name == MEMBERS[0],
                        last=name == MEMBERS[-1],
                        mask=cropped,
                    )
            else:
                logits = sliding_logits(prepared.data, plan, session, classes=len(LABELS))
                for slab, probabilities in probability_slabs(logits, shape, axis):
                    summed[slab] += probabilities.swapaxes(0, 1)
                    if name == MEMBERS[-1]:
                        cropped[slab] = summed[slab].argmax(axis=1)
                del logits
            del session
        del summed

    components = label(cropped, background=0, connectivity=3)
    small = np.bincount(components.ravel()) <= 10
    cropped[small[components]] = 0
    result = sitk.GetImageFromArray(mask.transpose(plan.inverse))
    result.CopyInformation(oriented)
    orientation = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
        reference.GetDirection()
    )
    result = sitk.DICOMOrient(result, orientation)
    if not result.IsSameImageGeometryAs(reference):
        raise ValueError("Restored TA36 mask differs from the submitted grid")
    result.CopyInformation(reference)
    sitk.WriteImage(result, str(output), True)
    return {
        "worker": "ta36",
        "inference_runtime": "onnxruntime",
        "device_preference": device,
        "provider_node_counts": providers,
        "plans_sha256": plan.sha256,
    }
