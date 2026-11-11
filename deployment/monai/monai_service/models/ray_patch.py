"""The workflow, worker CLI and progress records shared by the ray-patch tasks.

A task module supplies its descriptor, settings and predictor; ModelO and ModelP
import this module and neither imports the other.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from label_inference.control import ProgressSink, check_cancelled, current_progress
from pydantic import BeforeValidator, TypeAdapter, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from ray_patch_inference.patch_execution import (
    CpuExecution,
    CudaExecution,
    DawnExecution,
    Execution,
)
from ray_patch_inference.progress import PatchProgress, ProgressObserver
from ray_patch_inference.schemas import RayPatchParameters

from monai_service.contracts import (
    FileArgument,
    FileBinding,
    InferenceRequest,
    InferenceResult,
    InvalidRequest,
    Invocation,
    ModelDescriptor,
    ResolvedArtifact,
)
from monai_service.worker_io import (
    policy_arguments,
    prepare_worker_files,
    read_worker_result,
    worker_parser,
    worker_policy,
    write_worker_metadata,
)


class RayPatchSettings(BaseSettings):
    """Server-owned backend, assets and queue policy of a ray-patch worker.

    ``auto`` selects CUDA, a hardware Dawn adapter of ``assets`` or the CPU when the
    worker runs; ``dawn``, ``cuda`` and ``cpu`` require their device. Each task sets
    its own ``env_prefix``.
    """

    model_config = SettingsConfigDict(frozen=True, extra="forbid")
    backend: Literal["auto", "dawn", "cuda", "cpu"] = "auto"
    assets: Path | None = None
    queue_depth: Annotated[Literal[1, 2, 4], BeforeValidator(TypeAdapter(int).validate_python)] = 1

    @model_validator(mode="after")
    def native_assets_are_explicit(self):
        if self.backend == "dawn" and self.assets is None:
            raise ValueError("Dawn backend requires native assets")
        return self

    def execution(self, observer: ProgressObserver | None) -> Execution:
        """Return the device policy these settings select, reporting to ``observer``.

        Call it in the process that runs inference: ``auto`` probes the devices here.
        """
        depth = self.queue_depth
        match self.backend:
            case "auto":
                from ray_patch_inference.device_selection import select_execution

                return select_execution(self.assets, queue_depth=depth, observer=observer)
            case "dawn":
                assert self.assets is not None  # Enforced by native_assets_are_explicit.
                return DawnExecution(assets=self.assets, queue_depth=depth, observer=observer)
            case "cuda":
                return CudaExecution(queue_depth=depth, observer=observer)
            case "cpu":
                return CpuExecution(queue_depth=depth, observer=observer)


# Settings fields that reach the worker as file bindings rather than policy options.
_FILE_FIELDS = ("assets",)


# Runs one request: CT, model artifact and output paths, polylines, settings, observer.
type Predict[S: RayPatchSettings] = Callable[
    [Path, Path, Path, RayPatchParameters, S, ProgressObserver | None], dict[str, object]
]


def _require_polylines_inside(request: InferenceRequest[RayPatchParameters], model: str) -> None:
    """Reject vertices outside the submitted CT before any worker or device starts."""
    import SimpleITK as sitk
    from ray_patch_inference.preparation import PolylineOutsideVolume, require_polylines_inside

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(request.image))
    reader.ReadImageInformation()
    if reader.GetDimension() != 3:
        raise InvalidRequest(f"{model} input must be a 3D CT")
    width, height, depth = reader.GetSize()
    try:
        require_polylines_inside(request.parameters.polylines_zyx, (depth, height, width))
    except PolylineOutsideVolume as error:
        raise InvalidRequest(str(error)) from error


def _report_patch(sink: ProgressSink, progress: PatchProgress) -> None:
    check_cancelled()  # Direct execution stops at patch boundaries.
    sink.publish(progress.completed, progress.total)


@dataclass(frozen=True)
class RayPatchWorkflow[S: RayPatchSettings]:
    """A ray-patch task: what it advertises, its server settings and its predictor."""

    descriptor: ModelDescriptor
    settings: S
    predict: Predict[S]

    def prepare(
        self,
        request: InferenceRequest[RayPatchParameters],
        artifact: ResolvedArtifact,
        workspace: Path,
    ) -> Invocation:
        """Stage the polylines and bind the CT, model artifact and native assets."""
        _require_polylines_inside(request, self.descriptor.title)
        files = prepare_worker_files(request.image, workspace)
        parameters_path = workspace / "parameters.json"
        parameters_path.write_text(request.parameters.model_dump_json())
        assets = self.settings.assets
        return Invocation(
            arguments=(
                *files.arguments,
                "--model",
                FileArgument("model"),
                *policy_arguments(self.settings, files=_FILE_FIELDS),
                *(("--assets", FileArgument("assets")) if assets else ()),
                "--parameters",
                FileArgument("parameters"),
                *(("--progress",) if current_progress.get() is not None else ()),
            ),
            bindings=(
                *files.bindings,
                FileBinding("model", artifact.path),
                *((FileBinding("assets", assets),) if assets else ()),
                FileBinding("parameters", parameters_path),
            ),
        )

    def read_result(
        self, request: InferenceRequest[RayPatchParameters], workspace: Path
    ) -> InferenceResult:
        return read_worker_result(workspace)

    def infer(
        self,
        request: InferenceRequest[RayPatchParameters],
        artifact: ResolvedArtifact,
        workspace: Path,
    ) -> InferenceResult:
        _require_polylines_inside(request, self.descriptor.title)
        sink = current_progress.get()
        observer = None if sink is None else partial(_report_patch, sink)
        output = workspace / "mask.nii.gz"
        metadata = self.predict(
            request.image, artifact.path, output, request.parameters, self.settings, observer
        )
        return InferenceResult(output, metadata)


class _ProgressLines:
    """Write each patch progress record as one JSON line on stdout."""

    def __init__(self) -> None:
        import jsonlines

        self._writer = jsonlines.Writer(sys.stdout)

    def __call__(self, progress: PatchProgress) -> None:
        self._writer.write(asdict(progress))
        sys.stdout.flush()


def run_worker[S: RayPatchSettings](
    settings_type: type[S], predict: Predict[S], description: str | None
) -> None:
    """Run the worker CLI of the invocation that ``RayPatchWorkflow.prepare`` describes."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = worker_parser(settings_type, description, files=_FILE_FIELDS)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--parameters", required=True, type=Path)
    parser.add_argument("--progress", action="store_true")
    arguments = parser.parse_args()
    settings = worker_policy(settings_type, arguments)
    parameters = RayPatchParameters.model_validate_json(arguments.parameters.read_bytes())
    metadata = predict(
        arguments.input,
        arguments.model,
        arguments.output,
        parameters,
        settings,
        _ProgressLines() if arguments.progress else None,
    )
    # Stdout carries only progress records when they are requested.
    write_worker_metadata(arguments.metadata, metadata, echo=not arguments.progress)
