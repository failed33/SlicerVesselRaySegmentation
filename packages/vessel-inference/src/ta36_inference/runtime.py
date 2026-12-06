"""TA36 fold-4 sliding-window ensemble on the submitted CTA grid."""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
from cuda_ort import cuda_runtime_available, initialize_cuda
from nnunet_onnx.images import read_ct, write_mask
from nnunet_onnx.plans import load_plan
from nnunet_onnx.providers import Device, create_session, provider_node_counts
from nnunet_onnx.sliding_window import resample, separate_axis, sliding_logits
from scipy.ndimage import map_coordinates
from scipy.special import softmax
from skimage.measure import label

from ta36_inference import LABELS, MEMBERS, Mode


def probability_slabs(logits, shape, nearest_axis, *, start=0):
    """Restore voxel-centred logits, then normalize across classes on the target grid."""
    axes = [(np.arange(n) + 0.5) * old / n - 0.5 for old, n in zip(logits.shape[1:], shape)]
    if nearest_axis is not None:
        axes[nearest_axis] = np.floor(axes[nearest_axis] + 0.5)
    step = max(1, (128 << 20) // (4 * logits.shape[0] * shape[1] * shape[2]))
    for z in range(start, shape[0], step):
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


def remove_small_components(cropped):
    components = label(cropped, background=0, connectivity=3)
    small = np.bincount(components.ravel()) <= 10
    cropped[small[components]] = 0


def _full_grid(prepared, plan, bundle, device, cropped, scratch, cuda, dawn_host=None):
    def open_member(name):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        return create_session(bundle / f"{name}.onnx", device=device, options=options)

    providers = {}
    cuda_slices = {}
    shape = prepared.shape_cropped
    axis = separate_axis(plan.spacing, prepared.original_spacing)
    with TemporaryDirectory(dir=scratch) as tmp:
        # The full native-grid 37-class accumulator can exceed physical RAM.
        summed = np.memmap(
            Path(tmp) / "scores",
            mode="w+",
            dtype=np.float16,
            shape=(shape[0], len(LABELS), *shape[1:]),
        )
        for name in MEMBERS:
            completed = 0
            if dawn_host is not None:
                from ta36_inference import dawn

                logits = dawn.sliding_logits(
                    dawn_host, bundle / f"{name}.onnx", prepared.data, plan
                )
            else:
                session = open_member(name)
                providers[name] = provider_node_counts(session)
                if cuda is not None and providers[name].get("CUDAExecutionProvider"):
                    completed = cuda.accumulate_member(
                        prepared.data,
                        plan,
                        session,
                        shape,
                        axis,
                        summed,
                        cropped,
                        first=name == MEMBERS[0],
                        last=name == MEMBERS[-1],
                    )
                cuda_slices[name] = completed
                if completed == shape[0]:
                    del session
                    continue
                logits = sliding_logits(prepared.data, plan, session, classes=len(LABELS))
                del session
            for slab, probabilities in probability_slabs(logits, shape, axis, start=completed):
                summed[slab] += probabilities.swapaxes(0, 1)
                if name == MEMBERS[-1]:
                    cropped[slab] = summed[slab].argmax(axis=1)
            del logits
        del summed

    return {
        "inference_runtime": "webgpu" if dawn_host is not None else "onnxruntime",
        "provider_node_counts": providers,
        "cuda_restored_slices": cuda_slices,
    }


def predict_file(
    image: Path,
    bundle: Path,
    output: Path,
    device: Device = "auto",
    *,
    mode: Mode = "auto",
    assets: Path | None = None,
) -> dict:
    if json.loads((bundle / "labels.json").read_text()) != LABELS:
        raise ValueError("TA36 bundle label order differs from the published classes")
    plan = load_plan(bundle / "plans.json", image_order=3, model="TA36")
    if mode == "webgpu" and (assets is None or device not in ("auto", "gpu")):
        raise ValueError("TA36 webgpu mode requires native Dawn assets and a GPU device preference")
    cuda = None
    if (
        mode != "webgpu"
        and device in ("auto", "gpu")
        and find_spec("cupy")
        and cuda_runtime_available()
    ):
        initialize_cuda()
        from ta36_inference import cuda

    reference, oriented, prepared = read_ct(
        image, plan, resampler=cuda.resample_image if cuda else resample
    )
    mask = np.zeros(prepared.shape_before, dtype=np.uint8)
    cropped = mask[prepared.bbox]
    metadata = None
    fallback = None
    if mode == "auto" and cuda is not None and find_spec("tensorrt"):
        try:
            from ta36_inference import localized

            with cuda.cp.cuda.Stream(non_blocking=True):
                metadata = localized.predict(prepared, plan, bundle, cropped, output.parent)
            if metadata is None:
                fallback = "Empty scout foreground"
        except (ImportError, OSError, RuntimeError, MemoryError) as error:
            fallback = str(error)
        if fallback:
            logging.getLogger(__name__).warning("Using full-grid TA36: %s", fallback)
    if metadata is None:
        cropped.fill(0)
        from dawn_ort import hardware_adapter_available, open_host

        use_dawn = assets is not None and (
            mode == "webgpu"
            or (
                mode == "auto"
                and cuda is None
                and device in ("auto", "gpu")
                and hardware_adapter_available(assets)
            )
        )
        with open_host(assets) if use_dawn and assets is not None else nullcontext() as host:
            metadata = _full_grid(
                prepared, plan, bundle, device, cropped, output.parent, cuda, host
            )
        if fallback:
            metadata["fallback_reason"] = fallback
    remove_small_components(cropped)
    write_mask(mask.transpose(plan.inverse), oriented, reference, output)
    return {"worker": "ta36", "device_preference": device, "plans_sha256": plan.sha256, **metadata}
