"""Locate plausible foreground, then run all three networks on original grid positions."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from nnunet_onnx.sliding_window import separate_axis, steps
from scipy.ndimage import maximum_filter

from ta36_inference import LABELS, MEMBERS, cuda
from ta36_inference.engines import Engines, bind_engine
from ta36_inference.runtime import remove_small_components

MARGIN_MM = 12.0
TILE_CORE = 0.52
SCOUT_PROBABILITY = 0.12


def select_tiles(locator, prepared, plan):
    # The locator sees only the input scan. Pool by occupancy so a single thin vessel
    # survives, and enlarge each tile query by the requested physical margin.
    block = 4
    shape = np.array(locator.shape)
    occupancy = np.zeros((shape + block - 1) // block, bool)
    occupancy[tuple(v // block for v in np.nonzero(locator))] = True
    spatial = np.array(prepared.data.shape[1:])
    patch = np.array(plan.patch)
    padding = np.maximum(0, patch - spatial)
    starts = [steps(size, p) for size, p in zip(spatial + padding, patch)]
    margin = MARGIN_MM / np.asarray(prepared.original_spacing) + 1
    selected = []
    trim = patch * (1 - TILE_CORE) / 2
    for position in product(*starts):
        start = np.array(position) - padding // 2
        low_edge = start + np.where(np.asarray(position) == 0, 0, trim)
        high_edge = (
            start + patch - np.where(np.asarray(position) + patch == spatial + padding, 0, trim)
        )
        low = np.maximum(0, np.floor((low_edge * shape / spatial - margin) / block).astype(int))
        high = np.minimum(
            occupancy.shape,
            np.ceil((high_edge * shape / spatial + margin) / block).astype(int),
        )
        selected.append(bool(occupancy[tuple(slice(i, j) for i, j in zip(low, high))].any()))
    radius = np.ceil(margin / block).astype(int)
    support = maximum_filter(occupancy, size=tuple(2 * radius + 1), mode="constant")
    for axis in range(3):
        support = np.repeat(support, block, axis=axis)
    return selected, np.flatnonzero(support[tuple(slice(0, int(n)) for n in shape)])


def predict(prepared, plan, bundle, cropped, scratch):
    engines = Engines(bundle)
    axis = separate_axis(plan.spacing, prepared.original_spacing)
    shape = prepared.shape_cropped
    model = engines.open("plain")
    with cuda.cp.cuda.using_allocator(cuda.cp.cuda.MemoryPool().malloc):
        for slab, probability in cuda.probability_slabs(
            prepared.data, plan, model, shape, axis, len(LABELS), fraction=1.0, bind=bind_engine
        ):
            cropped[slab] = (probability[1:].max(axis=0) >= SCOUT_PROBABILITY).get()
    del model
    remove_small_components(cropped)
    if not cropped.any():
        return None

    selected, points = select_tiles(cropped, prepared, plan)
    result = np.empty(points.size, np.uint8)

    def accumulate(scores):
        for name in MEMBERS:
            model = engines.open(name)
            completed = cuda.accumulate_member(
                prepared.data,
                plan,
                model,
                shape,
                axis,
                scores,
                result,
                selected=selected,
                points=points,
                bind=bind_engine,
                first=name == MEMBERS[0],
                last=name == MEMBERS[-1],
            )
            del model
            if completed != points.size:
                raise RuntimeError(f"CUDA memory exhausted during {name} restoration")

    score_shape = (points.size, len(LABELS))
    try:
        # A private pool releases the table before a low-memory host retry.
        with cuda.cp.cuda.using_allocator(cuda.cp.cuda.MemoryPool().malloc):
            accumulate(cuda.cp.empty(score_shape, dtype=cuda.cp.float16))
        storage = "gpu"
    except MemoryError:
        storage = "host"

    if storage == "host":
        # Restart at the first member so partially accumulated slabs are never added twice.
        with TemporaryDirectory(dir=scratch) as tmp:
            scores = np.memmap(Path(tmp) / "scores", mode="w+", dtype=np.float16, shape=score_shape)
            accumulate(scores)
            del scores
    cropped.fill(0)
    cropped.flat[points] = result
    return {
        "inference_runtime": "tensorrt",
        "score_storage": storage,
        "target": engines.target,
        "engines": engines.receipts,
        "selected_tiles_per_model": sum(selected),
        "total_tiles_per_model": len(selected),
        "native_roi_voxels": int(points.size),
        "margin_mm": MARGIN_MM,
        "tile_core": TILE_CORE,
        "scout_probability": SCOUT_PROBABILITY,
    }
