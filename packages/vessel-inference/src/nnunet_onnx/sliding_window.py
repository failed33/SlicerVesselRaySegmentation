"""Sliding-window inference and native-grid transforms shared by ARG and TA36."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from scipy.ndimage import find_objects, gaussian_filter, map_coordinates
from skimage.transform import resize

from nnunet_onnx.plans import Plan

Array = NDArray[np.floating]


@dataclass(frozen=True)
class Prepared:
    """Retain preprocessed data and the geometry required for native restoration."""

    data: Array
    bbox: tuple[slice, ...]
    shape_before: tuple[int, ...]
    shape_cropped: tuple[int, ...]
    original_spacing: tuple[float, ...]


def separate_axis(current: tuple[float, ...], target: tuple[float, ...]) -> int | None:
    """Select an axis requiring separate resampling under the spacing policy."""
    for spacing in [current, target]:
        if max(spacing) / min(spacing) > 3:
            axes = np.flatnonzero(np.asarray(spacing) == max(spacing))
            return int(axes[0]) if len(axes) == 1 else None
    return None


def resample(
    data: Array,
    shape: tuple[int, ...],
    current: tuple[float, ...],
    target: tuple[float, ...],
    order: int = 1,
) -> Array:
    """Resample a scalar volume between the supplied voxel spacings."""
    if data.shape[1:] == shape:
        return data
    result = np.zeros((data.shape[0], *shape), dtype=data.dtype)
    old_shape = data.shape[1:]
    axis = separate_axis(current, target)
    for channel, source in enumerate(data.astype(float, copy=False)):
        if axis is None:
            result[channel] = resize(source, shape, order=order, mode="edge", anti_aliasing=False)
            continue
        intermediate_shape = list(shape)
        intermediate_shape[axis] = old_shape[axis]
        intermediate = np.zeros(intermediate_shape, dtype=float)
        plane_shape = tuple(size for index, size in enumerate(shape) if index != axis)
        for index in range(old_shape[axis]):
            plane: list[slice | int] = [slice(None)] * 3
            plane[axis] = index
            intermediate[tuple(plane)] = resize(
                source[tuple(plane)],
                plane_shape,
                order=order,
                mode="edge",
                anti_aliasing=False,
            )
        if old_shape[axis] == shape[axis]:
            result[channel] = intermediate
        else:
            coordinates = np.mgrid[tuple(slice(size) for size in shape)].astype(float)
            for dim in range(3):
                coordinates[dim] = (
                    intermediate.shape[dim] / shape[dim] * (coordinates[dim] + 0.5) - 0.5
                )
            result[channel] = map_coordinates(intermediate, coordinates, order=0, mode="nearest")
    return result


def preprocess(
    data: Array, spacing: tuple[float, ...], plan: Plan, *, image_order: int = 1, resampler=resample
) -> Prepared:
    """Prepare a CT for the exported plan and retain native restoration metadata."""
    data = data.astype(np.float32).transpose((0, *(index + 1 for index in plan.transpose)))
    spacing = tuple(spacing[index] for index in plan.transpose)
    before = data.shape[1:]
    # Filling enclosed holes does not change the outer nonzero bounding box.
    nonzero = data[0] != 0
    bbox = find_objects(nonzero.view(np.uint8), max_label=1)[0]
    if bbox is None:
        raise ValueError("Input has no nonzero crop")
    cropped = data[(slice(None), *bbox)].copy()
    cropped_shape = cropped.shape[1:]
    # Native float32 reductions, cropped data, all voxels including internal zero.
    mean, std = cropped[0].mean(), cropped[0].std()
    cropped[0] -= mean
    cropped[0] /= max(std, 1e-8)
    new_shape = tuple(
        round(old / new * size) for old, new, size in zip(spacing, plan.spacing, cropped_shape)
    )
    return Prepared(
        resampler(cropped, new_shape, spacing, plan.spacing, image_order),
        bbox,
        before,
        cropped_shape,
        spacing,
    )


def gaussian(patch: tuple[int, ...]) -> Array:
    """Create Gaussian patch weights for blending overlapping patch logits."""
    impulse = np.zeros(patch)
    impulse[tuple(size // 2 for size in patch)] = 1
    weight = gaussian_filter(impulse, [size / 8 for size in patch], mode="constant", cval=0)
    weight /= weight.max() / 10
    weight = weight.astype(np.float16)
    weight[weight == 0] = weight[weight != 0].min()
    return weight


def steps(size: int, patch: int) -> list[int]:
    """Choose sliding-window starts covering one volume axis."""
    count = int(np.ceil((size - patch) / (patch * 0.5))) + 1
    interval = (size - patch) / (count - 1) if count > 1 else 0
    return [int(np.round(interval * index)) for index in range(count)]


def sliding_logits(
    data: Array,
    plan: Plan,
    session: ort.InferenceSession,
    precision: Literal["native", "fp32"] = "native",
    *,
    classes: int = 2,
) -> Array:
    """Blend session patch logits over a volume using Gaussian overlap weights."""
    padding = [max(0, patch - size) for size, patch in zip(data.shape[1:], plan.patch)]
    offsets = [value // 2 for value in padding]
    padded = np.pad(data, [(0, 0), *((value // 2, value - value // 2) for value in padding)])
    accumulation_dtype = np.float16 if precision == "native" else np.float32
    logits = np.zeros((classes, *padded.shape[1:]), dtype=accumulation_dtype)
    counts = np.zeros(padded.shape[1:], dtype=accumulation_dtype)
    weight = gaussian(plan.patch)
    positions = [steps(size, patch) for size, patch in zip(padded.shape[1:], plan.patch)]
    for start in itertools.product(*positions):
        slices = tuple(slice(index, index + size) for index, size in zip(start, plan.patch))
        patch = np.ascontiguousarray(padded[(slice(None), *slices)][None])
        output = cast(Array, session.run(["logits"], {"image": patch})[0])
        if output.shape != (1, classes, *plan.patch):
            raise ValueError("ONNX prediction shape differs from the planned patch")
        prediction = output[0]
        prediction *= weight
        # Explicitly match torch.half += float32 prediction and half count arithmetic.
        target = logits[(slice(None), *slices)]
        np.add(target, prediction, out=target, dtype=np.float32)
        counts[slices] += weight
    np.divide(logits, counts, out=logits)
    if not all(np.isfinite(channel).all() for channel in logits):
        raise ValueError("Non-finite sliding-window logits")
    return logits[
        (
            slice(None),
            *(slice(offset, offset + size) for offset, size in zip(offsets, data.shape[1:])),
        )
    ]
