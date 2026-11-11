"""Ray-patch inference on one device from CT and ordered ZYX polylines.

The caller opens the model's device backend; this driver prepares rays, plans
patches, keeps a bounded submission window and merges binary patch masks.
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, closing
from dataclasses import dataclass, field, replace
from itertools import chain, islice

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from vessel_rays.geometry import FIXED_POINT_SCALE

from .constants import LOGIT_THRESHOLD, PATCH_SIZE, SAMPLE_SPACING_MM, V6_RAY_GEOMETRY
from .inputs import PackedRayCase, pack_ray_geometry
from .patch_execution import PatchBackend, PatchPipeline, RayRequest, SupportsClose
from .planning import V6_PATCH_SETTINGS, PatchPlan, build_patch_plans
from .preparation import RayContext, prepare_ray_context, require_polylines_inside
from .progress import PatchProgress, ProgressObserver
from .schemas import RayPatchParameters
from .stitching import MaskMerger

logger = logging.getLogger(__name__)

_PROGRESS_LOG_INTERVAL_SECONDS = 10.0
# Padded ray slots are stationary rays two voxels before the grid with unit origin
# HU: never valid, so their samples carry index -1 and zero features.
_PADDING_ORIGIN_FP = -2 * FIXED_POINT_SCALE
_PADDING_ORIGIN_HU = 1.0

type BackendOpener = Callable[
    [NDArray[np.float32]], AbstractContextManager[PatchBackend[PackedRayCase]]
]


def timed[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Log a phase's wall time at DEBUG; skip the clock otherwise."""

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if not logger.isEnabledFor(logging.DEBUG):
            return function(*args, **kwargs)
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - started
            logger.debug("%s took %.3f s", function.__qualname__, elapsed)

    return wrapper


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

    @property
    def patch_rays(self) -> tuple[int, ...]:
        """Each patch's ray slots after padding, in submission order."""
        return tuple(
            _padded(len(plan.ray_indices), capacity)
            for capacity, plans in self.groups.items()
            for plan in plans
        )


@dataclass(frozen=True)
class _Inference:
    mask: NDArray[np.bool_]
    provider: str
    backend: str
    prepared: Mapping[str, object] = field(default_factory=dict)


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
                "Ray patches %s/%s completed in %.2f s", self._completed, self._total, elapsed
            )
            self._last_log = elapsed

    def _should_log(self, elapsed: float) -> bool:
        boundary = self._completed in (1, self._total)
        interval_passed = elapsed - self._last_log >= _PROGRESS_LOG_INTERVAL_SECONDS
        return boundary or interval_passed


def predict_image(
    image: sitk.Image,
    parameters: RayPatchParameters,
    open_backend: BackendOpener,
    queue_depth: int,
    observer: ProgressObserver | None,
    *,
    ray_chunk: int | None = None,
) -> tuple[sitk.Image, dict[str, object]]:
    """Infer an in-memory CT on the backend that ``open_backend`` opens for its volume.

    Polylines use continuous ZYX voxel coordinates on the supplied image grid;
    vertices outside it raise ``PolylineOutsideVolume``.
    The returned binary image retains its spacing, origin and direction. Device
    resources are invocation-local and released before returning or raising.
    Without ``ray_chunk``, patches run in capacity groups of fixed session size;
    with it, one pipeline runs every patch padded to whole chunks of that size.
    """
    volume = _volume_from_image(image)
    context = _prepare_rays(volume, parameters)
    plans = _plan_patches(context, parameters)
    groups = _capacity_groups(plans) if ray_chunk is None else {ray_chunk: plans}
    run = _PatchRun(volume, context, groups, queue_depth)
    inference = _infer(run, open_backend, observer)
    mask = _mask_image(inference.mask, volume.reference)
    return mask, _metadata(run, parameters, inference)


def _volume_from_image(image: sitk.Image) -> _Volume:
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Ray-patch input must be a scalar 3D CT")
    array = sitk.GetArrayFromImage(sitk.Cast(image, sitk.sitkFloat32))
    if not np.isfinite(array).all():
        raise ValueError("Ray-patch input contains non-finite intensities")
    x, y, z = image.GetSpacing()
    return _Volume(image, array, (float(z), float(y), float(x)))


def _mask_image(mask: NDArray[np.bool_], reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(reference)
    return image


@timed
def _prepare_rays(volume: _Volume, parameters: RayPatchParameters) -> RayContext:
    geometry = V6_RAY_GEOMETRY
    polylines = parameters.polylines_zyx
    require_polylines_inside(polylines, volume.array.shape)
    logger.info(
        "Ray-patch inference preparing rays for %s polylines at %g mm",
        len(polylines),
        geometry.sample_spacing_mm,
    )
    return prepare_ray_context(
        polylines_zyx=polylines, volume=volume.array, geometry=geometry, spacing_zyx=volume.spacing
    )


@timed
def _plan_patches(context: RayContext, parameters: RayPatchParameters) -> list[PatchPlan]:
    settings = replace(V6_PATCH_SETTINGS, overlap=parameters.overlap)
    plans = build_patch_plans(context, settings, polylines_zyx=parameters.polylines_zyx)
    if not plans:
        raise ValueError("Ray-patch polylines produced no patches")
    logger.info(
        "Ray-patch inference prepared %s origins (%s rays); planned %s patches, overlap=%s",
        len(context.sample_positions),
        context.n_rays,
        len(plans),
        parameters.overlap,
    )
    return plans


def _padded(rays: int, capacity: int) -> int:
    """Round up to whole multiples of the capacity; capacity groups hold at most one."""
    return -(-rays // capacity) * capacity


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


@timed
def _infer(
    run: _PatchRun, open_backend: BackendOpener, observer: ProgressObserver | None
) -> _Inference:
    depth, height, width = run.volume.array.shape
    merger = MaskMerger((depth, height, width))
    with open_backend(run.volume.array) as backend:
        prepared: Mapping[str, object] = {}
        if backend.prepare is not None:
            prepared = backend.prepare(RayRequest(run.context, run.patch_rays))
        progress = _ProgressReporter(run.patch_count, observer)
        for index, (capacity, plans) in enumerate(run.groups.items(), start=1):
            logger.info(
                "Ray-patch %s group %s/%s: %s patches, %s-ray capacity",
                backend.name,
                index,
                len(run.groups),
                len(plans),
                capacity,
            )
            _infer_group(backend, run, capacity, plans, merger, progress)
    return _Inference(merger.finalize(), backend.provider, backend.name, prepared)


@timed
def _infer_group(
    backend: PatchBackend[PackedRayCase],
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
    """Gather a plan's Q16 rays and pad them to whole multiples of the capacity."""
    count = len(plan.ray_indices)
    slots = _padded(count, capacity)
    lattice = np.zeros((slots, 6), dtype=np.int32)
    lattice[:, :3] = _PADDING_ORIGIN_FP
    lattice[:count] = context.ray_lattice_fp[plan.ray_indices]
    origin_hu = np.full(slots, _PADDING_ORIGIN_HU, dtype=np.float32)
    origin_hu[:count] = context.ray_origin_hu[plan.ray_indices]
    geometry = pack_ray_geometry(lattice, origin_hu)
    return PackedRayCase(volume.array, volume.spacing, geometry, plan.center_zyx, plan.h0)


def _predict_windows[Case, Pending: SupportsClose](
    pipeline: PatchPipeline[Case, Pending],
    patches: Iterator[tuple[PatchPlan, Case]],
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
    run: _PatchRun, parameters: RayPatchParameters, inference: _Inference
) -> dict[str, object]:
    groups = run.groups
    return {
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
        "padded_ray_slots": sum(run.patch_rays),
        "overlap": parameters.overlap,
        "logit_threshold": LOGIT_THRESHOLD,
        **inference.prepared,
    }
