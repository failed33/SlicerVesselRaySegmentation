"""Blend CUDA patch outputs in depth order and restore completed planes immediately."""

import itertools
import warnings
from importlib import import_module

import numpy as np
from nnunet_onnx.sliding_window import gaussian, resample, separate_axis, steps

# CUDA wheels are available only in the accelerator worker environment.
cp = import_module("cupy")
ndimage = import_module("cupyx.scipy.ndimage")
softmax = import_module("cupyx.scipy.special").softmax
_copy_planes = cp.ElementwiseKernel("T src", "T dst", "dst = src", "ta36_copy_disjoint_planes")


def resample_image(data, shape, current, target, order):
    """Match skimage's voxel-centred cubic interpolation and input-range clipping."""
    if shape == data.shape[1:] or separate_axis(current, target) is not None:
        return resample(data, shape, current, target, order)
    try:
        # Release cubic interpolation scratch before cuDNN chooses its workspace.
        with cp.cuda.using_allocator(cp.cuda.MemoryPool().malloc):
            return _zoom(data, shape, order)
    except cp.cuda.memory.OutOfMemoryError:
        warnings.warn("CUDA memory exhausted during CT resampling; using CPU", RuntimeWarning)
    return resample(data, shape, current, target, order)


def _zoom(data, shape, order):
    source = cp.asarray(data[0], dtype=cp.float64)
    factors = np.asarray(shape) / source.shape
    image = ndimage.zoom(source, factors, order=order, mode="nearest", grid_mode=True)
    return cp.clip(image, source.min(), source.max()).astype(cp.float32).get()[None]


def _restore_points(logits, counts, coordinates):
    """Trilinearly interpolate only requested voxels, rounding normalized logits to half."""
    low = [cp.floor(axis).astype(cp.int32) for axis in coordinates]
    high = [cp.minimum(index + 1, n - 1) for index, n in zip(low, counts.shape)]
    fraction = [axis - lower for axis, lower in zip(coordinates, low)]
    restored = cp.zeros((logits.shape[0], coordinates[0].size), cp.float64)
    for corner in itertools.product((0, 1), repeat=3):
        at = tuple((high if bit else low)[dim] for dim, bit in enumerate(corner))
        weight = 1.0
        for bit, part in zip(corner, fraction):
            weight = weight * (part if bit else 1.0 - part)
        denominator = counts[at]
        value = logits[(slice(None), *at)] / cp.where(denominator == 0, cp.float16(1), denominator)
        restored += value * weight
    if not bool(cp.all(cp.isfinite(restored))):
        raise ValueError("Non-finite sliding-window logits")
    return softmax(restored.astype(cp.float32), axis=0).astype(cp.float16)


def bind_ort(session, image, output):
    binding = session.io_binding()
    binding.bind_input("image", "cuda", 0, np.float32, image.shape, image.data.ptr)
    binding.bind_output("logits", "cuda", 0, np.float32, output.shape, output.data.ptr)

    def run():
        # ORT and CuPy own separate streams. Finish filling the input and
        # reading the preceding output before submitting the next tile.
        cp.cuda.get_current_stream().synchronize()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()

    return run


def probability_slabs(
    data,
    plan,
    session,
    shape,
    nearest_axis,
    classes,
    *,
    selected=None,
    points=None,
    fraction=0.5,
    bind=bind_ort,
):
    selection = None if selected is None else iter(selected)
    spatial = data.shape[1:]
    padding = [max(0, patch - size) for patch, size in zip(plan.patch, spatial)]
    offsets = [pad // 2 for pad in padding]
    if any(padding):
        data = np.pad(data, [(0, 0), *((pad // 2, pad - pad // 2) for pad in padding)])
    starts = [steps(size, patch, fraction) for size, patch in zip(data.shape[1:], plan.patch)]
    axes = [(np.arange(n) + 0.5) * old / n - 0.5 for old, n in zip(spatial, shape)]
    if nearest_axis is not None:
        axes[nearest_axis] = np.floor(axes[nearest_axis] + 0.5)
    z_axis, y_axis, x_axis = [
        axis.clip(0, old - 1) + offset for axis, old, offset in zip(axes, spatial, offsets)
    ]
    y_axis, x_axis = cp.asarray(y_axis), cp.asarray(x_axis)
    depth, height, width = plan.patch
    # Plane zero carries the last preceding plane for interpolation across tile groups.
    plane_shape = (depth + 1, *data.shape[2:])
    logits = cp.zeros((classes, *plane_shape), cp.float16)
    counts = cp.zeros(plane_shape, cp.float16)
    weight = cp.asarray(gaussian(plan.patch))
    image = cp.empty((1, 1, *plan.patch), cp.float32)
    output = cp.empty((1, classes, *plan.patch), cp.float32)
    run_tile = bind(session, image, output)
    next_native = 0
    slab_depth = max(1, (128 << 20) // (4 * classes * shape[1] * shape[2]))
    try:
        for z, next_z in zip(starts[0], [*starts[0][1:], data.shape[1]]):
            source = cp.asarray(data[0, z : z + depth])
            for y, x in itertools.product(*starts[1:]):
                if selection is not None and not next(selection):
                    continue
                image[0, 0] = source[:, y : y + height, x : x + width]
                run_tile()
                region = (slice(1, None), slice(y, y + height), slice(x, x + width))
                output[0] *= weight
                target = logits[(slice(None), *region)]
                cp.add(target, output[0], out=target, dtype=cp.float32)
                counts[region] += weight

            stop = int(np.searchsorted(z_axis, next_z - 1, side="right"))
            if points is not None:
                plane = shape[1] * shape[2]
                begin, end = np.searchsorted(points, [next_native * plane, stop * plane])
                for start in range(begin, end, 65536):
                    slab = slice(start, min(start + 65536, end))
                    iz, iy, ix = np.unravel_index(points[slab], shape)
                    coords = (
                        cp.asarray(z_axis[iz] - z + 1),
                        y_axis[cp.asarray(iy)],
                        x_axis[cp.asarray(ix)],
                    )
                    yield slab, _restore_points(logits, counts, coords)
            else:
                for start in range(next_native, stop, slab_depth):
                    slab = slice(start, min(start + slab_depth, stop))
                    local_z = z_axis[slab] - z + 1
                    first, last = int(np.floor(local_z[0])), int(np.ceil(local_z[-1])) + 1
                    grid = cp.stack(
                        cp.meshgrid(cp.asarray(local_z - first), y_axis, x_axis, indexing="ij")
                    )
                    divisor = counts[first:last]
                    if selection is not None:
                        divisor = cp.where(divisor == 0, cp.float16(1), divisor)
                    normalized = logits[:, first:last] / divisor
                    restored = cp.stack(
                        [
                            ndimage.map_coordinates(
                                channel.astype(cp.float32), grid, order=1, mode="nearest"
                            )
                            for channel in normalized
                        ]
                    )
                    if not bool(cp.all(cp.isfinite(restored))):
                        raise ValueError("Non-finite sliding-window logits")
                    yield slab, softmax(restored, axis=0).astype(cp.float16)
            next_native = stop
            if z < next_z < data.shape[1]:
                delta = next_z - z
                keep = depth + 1 - delta
                # Moving disjoint depth ranges in order makes in-place writes safe.
                # A CuPy array assignment would copy the entire aliased input.
                for start in range(0, keep, delta):
                    stop = min(start + delta, keep)
                    src = slice(start + delta, stop + delta)
                    dst = slice(start, stop)
                    _copy_planes(logits[:, src], logits[:, dst])
                    cp.copyto(counts[dst], counts[src])
                logits[:, keep:] = 0
                counts[keep:] = 0
    finally:
        # Keep bound buffers and the execution context alive through the final queued tile.
        cp.cuda.get_current_stream().synchronize()


def accumulate_member(
    data,
    plan,
    session,
    shape,
    axis,
    summed,
    mask,
    *,
    first,
    last,
    selected=None,
    points=None,
    bind=bind_ort,
):
    """Return the committed depth so a memory-limited GPU can continue on the CPU."""
    completed = 0
    try:
        with cp.cuda.using_allocator(cp.cuda.MemoryPool().malloc):
            for slab, probabilities in probability_slabs(
                data,
                plan,
                session,
                shape,
                axis,
                summed.shape[1],
                selected=selected,
                points=points,
                bind=bind,
            ):
                scores = probabilities.swapaxes(0, 1)
                if not first:
                    scores += cp.asarray(summed[slab])
                if last:
                    mask[slab] = scores.argmax(axis=1).astype(cp.uint8).get()
                else:
                    summed[slab] = scores if isinstance(summed, cp.ndarray) else scores.get()
                completed = slab.stop
    except cp.cuda.memory.OutOfMemoryError:
        if points is not None:
            raise
        warnings.warn(
            "CUDA memory exhausted during TA36 stitching; continuing on CPU", RuntimeWarning
        )
    return completed
