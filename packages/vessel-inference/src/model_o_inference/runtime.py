"""Native shared-device ModelO inference from CT and ordered ZYX polylines."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, ExitStack, closing
from dataclasses import dataclass, replace
from itertools import chain, islice
from pathlib import Path
from typing import Literal

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from vessel_rays.lattice import FIXED_POINT_SCALE

from .constants import LOGIT_THRESHOLD, PATCH_SIZE, SAMPLE_SPACING_MM, model_o_geometry
from .inputs import PackedRayCase, pack_ray_geometry
from .patch_execution import PatchBackend, PatchPipeline, SupportsClose
from .planning import V6_PATCH_SETTINGS, PatchPlan, build_patch_plans
from .preparation import RayContext, prepare_ray_context, require_polylines_inside
from .preview import PatchProgress, ProgressObserver
from .schemas import ModelOParameters
from .stitching import MaskMerger

logger = logging.getLogger(__name__)

MODEL_FILE = "modelo.onnx"
_PROGRESS_LOG_INTERVAL_SECONDS = 10.0
# Padded ray slots are stationary rays two voxels before the grid with unit origin
# HU: never valid, so their samples carry index -1 and zero features.
_PADDING_ORIGIN_FP = -2 * FIXED_POINT_SCALE
_PADDING_ORIGIN_HU = 1.0


def _timed[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Log a phase's wall time at DEBUG; skip the clock otherwise."""

    @functools.wraps(function)
    def timed(*args: P.args, **kwargs: P.kwargs) -> R:
        if not logger.isEnabledFor(logging.DEBUG):
            return function(*args, **kwargs)
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - started
            logger.debug("ModelO %s took %.3f s", function.__qualname__, elapsed)

    return timed


@dataclass(frozen=True)
class ModelOExecution:
    """Caller-owned device policy and optional progress observer."""

    backend: Literal["dawn", "cuda"]
    assets: Path | None = None
    queue_depth: Literal[1, 2, 4] = 1
    observer: ProgressObserver | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("dawn", "cuda"):
            raise ValueError(f"Unknown ModelO backend: {self.backend}")
        if self.backend == "dawn" and self.assets is None:
            raise ValueError("ModelO Dawn backend requires native assets")
        if self.queue_depth not in (1, 2, 4):
            raise ValueError("ModelO queue depth must be 1, 2 or 4")


@dataclass(frozen=True)
class _Volume:
    reference: sitk.Image
    array: NDArray[np.float32]
    spacing: tuple[float, float, float]


@dataclass(frozen=True)
class _PatchRun:
    """Immutable inputs shared by every capacity group."""

    volume: _Volume
    context: RayContext
    groups: dict[int, list[PatchPlan]]
    queue_depth: int

    @property
    def patch_count(self) -> int:
        return sum(len(plans) for plans in self.groups.values())


@dataclass(frozen=True)
class _Inference:
    mask: NDArray[np.bool_]
    provider: str
    backend: str


class _ProgressReporter:
    """Count completed patches, notify the observer and throttle INFO logs."""

    def __init__(self, total: int, observer: ProgressObserver | None) -> None:
        self._total = total
        self._observer = observer
        self._completed = 0
        self._started = time.perf_counter()
        self._last_log = 0.0

    def advance(self) -> None:
        self._completed += 1
        elapsed = time.perf_counter() - self._started
        progress = PatchProgress(self._completed, self._total, elapsed)
        if self._observer is not None:
            self._observer(progress)
        if self._should_log(elapsed):
            logger.info(
                "ModelO patches %s/%s completed in %.2f s", self._completed, self._total, elapsed
            )
            self._last_log = elapsed

    def _should_log(self, elapsed: float) -> bool:
        boundary = self._completed in (1, self._total)
        interval_passed = elapsed - self._last_log >= _PROGRESS_LOG_INTERVAL_SECONDS
        return boundary or interval_passed


@_timed
def predict_model_o(
    input_path: Path,
    model_directory: Path,
    output_path: Path,
    parameters: ModelOParameters,
    execution: ModelOExecution,
) -> dict[str, object]:
    """Read a CT, run image inference and write its mask on the original grid."""
    logger.info("ModelO reading submitted CT")
    image = sitk.ReadImage(str(input_path))
    mask, metadata = predict_model_o_image(image, model_directory, parameters, execution)
    sitk.WriteImage(mask, str(output_path), useCompression=True)
    logger.info("ModelO finished %s patches", metadata["patches"])
    return metadata


@_timed
def predict_model_o_image(
    image: sitk.Image,
    model_directory: Path,
    parameters: ModelOParameters,
    execution: ModelOExecution,
) -> tuple[sitk.Image, dict[str, object]]:
    """Infer an in-memory CT without file I/O or input mutation.

    Polylines use continuous ZYX voxel coordinates on the supplied image grid;
    vertices outside it raise ``PolylineOutsideVolume``.
    The returned binary image retains its spacing, origin and direction. Device
    resources are invocation-local and released before returning or raising.
    """
    volume = _volume_from_image(image)
    context = _prepare_rays(volume, parameters)
    groups = _capacity_groups(_plan_patches(context, parameters))
    run = _PatchRun(volume, context, groups, execution.queue_depth)
    inference = _infer(run, execution, model_directory / MODEL_FILE)
    mask = _mask_image(inference.mask, volume.reference)
    return mask, _metadata(run, parameters, inference)


def _volume_from_image(image: sitk.Image) -> _Volume:
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("ModelO input must be a scalar 3D CT")
    array = sitk.GetArrayFromImage(sitk.Cast(image, sitk.sitkFloat32))
    if not np.isfinite(array).all():
        raise ValueError("ModelO input contains non-finite intensities")
    x, y, z = image.GetSpacing()
    return _Volume(image, array, (float(z), float(y), float(x)))


def _mask_image(mask: NDArray[np.bool_], reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(reference)
    return image


@_timed
def _prepare_rays(volume: _Volume, parameters: ModelOParameters) -> RayContext:
    geometry = model_o_geometry()
    polylines = parameters.polylines_zyx
    require_polylines_inside(polylines, volume.array.shape)
    logger.info(
        "ModelO preparing rays for %s polylines at %g mm",
        len(polylines),
        geometry.sample_spacing_mm,
    )
    return prepare_ray_context(
        polylines_zyx=polylines, volume=volume.array, geometry=geometry, spacing_zyx=volume.spacing
    )


@_timed
def _plan_patches(context: RayContext, parameters: ModelOParameters) -> list[PatchPlan]:
    settings = replace(V6_PATCH_SETTINGS, overlap=parameters.overlap)
    plans = build_patch_plans(context, settings, polylines_zyx=parameters.polylines_zyx)
    if not plans:
        raise ValueError("ModelO polylines produced no patches")
    logger.info(
        "ModelO prepared %s origins (%s rays); planned %s patches, overlap=%s",
        len(context.sample_positions),
        context.n_rays,
        len(plans),
        parameters.overlap,
    )
    return plans


def _capacity_groups(plans: list[PatchPlan]) -> dict[int, list[PatchPlan]]:
    """Reduce invalid-ray padding with at most three sequential session sizes."""
    maximum = max(len(plan.ray_indices) for plan in plans)
    power_of_two = 1 << (maximum - 1).bit_length()
    # Coarse bounds limit model reloads; cap the last group at its actual maximum.
    limits = (max(1, power_of_two // 4), max(1, power_of_two // 2), maximum)
    groups: dict[int, list[PatchPlan]] = {}
    for plan in plans:
        capacity = next(limit for limit in limits if len(plan.ray_indices) <= limit)
        groups.setdefault(capacity, []).append(plan)
    return dict(sorted(groups.items()))


def _open_backend(
    execution: ModelOExecution, model_path: Path, volume: NDArray[np.float32]
) -> AbstractContextManager[PatchBackend]:
    if execution.backend == "cuda":
        from .cuda_runtime import open_cuda

        return open_cuda(model_path, volume)
    from .dawn_runtime import open_dawn

    assert execution.assets is not None  # Enforced by ModelOExecution.
    return open_dawn(execution.assets, model_path, volume)


@_timed
def _infer(run: _PatchRun, execution: ModelOExecution, model_path: Path) -> _Inference:
    depth, height, width = run.volume.array.shape
    merger = MaskMerger((depth, height, width))
    with _open_backend(execution, model_path, run.volume.array) as backend:
        progress = _ProgressReporter(run.patch_count, execution.observer)
        for index, (capacity, plans) in enumerate(run.groups.items(), start=1):
            logger.info(
                "ModelO GPU group %s/%s: %s patches, %s-ray capacity",
                index,
                len(run.groups),
                len(plans),
                capacity,
            )
            _infer_group(backend, run, capacity, plans, merger, progress)
    return _Inference(merger.finalize(), backend.provider, backend.name)


@_timed
def _infer_group(
    backend: PatchBackend,
    run: _PatchRun,
    capacity: int,
    plans: list[PatchPlan],
    merger: MaskMerger,
    progress: _ProgressReporter,
) -> None:
    """Merge one capacity group's predictions through its own pipeline."""
    cases = (_ray_case(run.volume, run.context, plan, capacity) for plan in plans)
    first_case = next(cases)
    with closing(backend.open_pipeline(first_case)) as pipeline:
        patches = zip(plans, chain([first_case], cases), strict=True)
        with closing(_predict_windows(pipeline, patches, run.queue_depth)) as predictions:
            for plan, patch_mask in predictions:
                merger.aggregate(patch_mask, plan.center_zyx)
                progress.advance()


def _ray_case(
    volume: _Volume, context: RayContext, plan: PatchPlan, capacity: int
) -> PackedRayCase:
    """Gather a plan's Q16 rays and pad them to the group capacity."""
    count = len(plan.ray_indices)
    lattice = np.zeros((capacity, 6), dtype=np.int32)
    lattice[:, :3] = _PADDING_ORIGIN_FP
    lattice[:count] = context.ray_lattice_fp[plan.ray_indices]
    origin_hu = np.full(capacity, _PADDING_ORIGIN_HU, dtype=np.float32)
    origin_hu[:count] = context.ray_origin_hu[plan.ray_indices]
    geometry = pack_ray_geometry(lattice, origin_hu)
    return PackedRayCase(volume.array, volume.spacing, geometry, plan.center_zyx, plan.h0)


def _predict_windows[Pending: SupportsClose](
    pipeline: PatchPipeline[Pending],
    patches: Iterator[tuple[PatchPlan, PackedRayCase]],
    queue_depth: int,
) -> Generator[tuple[PatchPlan, NDArray[np.bool_]], None, None]:
    """Keep up to ``queue_depth`` submissions in flight; the caller must close this iterator."""
    while window := list(islice(patches, queue_depth)):
        with ExitStack() as submissions:
            submitted = []
            for plan, case in window:
                pending = pipeline.submit(case)
                submissions.callback(pending.close)
                submitted.append((plan, pending))
            for plan, pending in submitted:
                yield plan, pipeline.collect(pending)


def _metadata(
    run: _PatchRun, parameters: ModelOParameters, inference: _Inference
) -> dict[str, object]:
    groups = run.groups
    return {
        "worker": "model_o",
        "model_file": MODEL_FILE,
        "provider": inference.provider,
        "backend": inference.backend,
        "input_space": "input-voxel-zyx",
        "input_shape_zyx": list(run.volume.array.shape),
        "spacing_zyx": list(run.volume.spacing),
        "patches": run.patch_count,
        "patch_size": PATCH_SIZE,
        "sample_spacing_mm": SAMPLE_SPACING_MM,
        "ray_samples": len(run.context.sample_positions),
        "rays": run.context.n_rays,
        "encoded_rays": max(groups),
        "queue_depth": run.queue_depth,
        "capacity_groups": [
            {"capacity": capacity, "patches": len(plans)} for capacity, plans in groups.items()
        ],
        "gathered_ray_slots": sum(
            len(plan.ray_indices) for plans in groups.values() for plan in plans
        ),
        "padded_ray_slots": sum(capacity * len(plans) for capacity, plans in groups.items()),
        "overlap": parameters.overlap,
        "logit_threshold": LOGIT_THRESHOLD,
        "steps": ["gpu_ray_inputs", "gpu_model_o", "logit_threshold", "binary_union"],
    }
