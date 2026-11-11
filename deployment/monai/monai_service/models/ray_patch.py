"""The workflow, worker CLI and progress records shared by the ray-patch tasks.

A task module supplies its descriptor, settings and predictor; ModelO and ModelP
import this module and neither imports the other.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, Self

from label_inference.control import ProgressSink, check_cancelled, current_progress
from pydantic import BeforeValidator, TypeAdapter, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from ray_patch_inference.patch_execution import CudaExecution, DawnExecution, Execution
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
from monai_service.worker_io import prepare_worker_files, read_worker_result


class RayPatchSettings(BaseSettings):
    """Server-owned backend, assets and queue policy of a ray-patch worker.

    Each task sets its own ``env_prefix``.
    """

    model_config = SettingsConfigDict(frozen=True, extra="forbid")
    backend: Literal["dawn", "cuda"] = "dawn"
    assets: Path | None = None
    queue_depth: Annotated[Literal[1, 2, 4], BeforeValidator(TypeAdapter(int).validate_python)] = 1

    @model_validator(mode="after")
    def native_assets_are_explicit(self):
        if self.backend == "dawn" and self.assets is None:
            raise ValueError("Dawn backend requires native assets")
        return self

    def execution(self, observer: ProgressObserver | None) -> Execution:
        """Return the device policy these settings select, reporting to ``observer``."""
        if self.backend == "cuda":
            return CudaExecution(queue_depth=self.queue_depth, observer=observer)
        assert self.assets is not None  # Enforced by native_assets_are_explicit.
        return DawnExecution(assets=self.assets, queue_depth=self.queue_depth, observer=observer)

    def worker_arguments(self) -> tuple[str, ...]:
        """Options passing this policy to the worker; the assets travel as a file binding."""
        return ("--backend", self.backend, "--queue-depth", str(self.queue_depth))

    @classmethod
    def add_worker_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Declare the options whose destinations are this model's field names."""
        parser.add_argument("--assets", type=Path)
        parser.add_argument("--backend", choices=("dawn", "cuda"), default="dawn")
        parser.add_argument("--queue-depth", type=int, choices=(1, 2, 4), default=1)

    @classmethod
    def from_worker_arguments(cls, arguments: argparse.Namespace) -> Self:
        """Read back the options that ``add_worker_arguments`` declared."""
        return cls(**{name: getattr(arguments, name) for name in cls.model_fields})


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
                *self.settings.worker_arguments(),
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
        result = read_worker_result(workspace)
        return InferenceResult(result.path, {**result.metadata, "test_only": False})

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
        return InferenceResult(output, {**metadata, "test_only": False})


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
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--parameters", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--progress", action="store_true")
    settings_type.add_worker_arguments(parser)
    arguments = parser.parse_args()
    settings = settings_type.from_worker_arguments(arguments)
    parameters = RayPatchParameters.model_validate_json(arguments.parameters.read_bytes())
    metadata = predict(
        arguments.input,
        arguments.model,
        arguments.output,
        parameters,
        settings,
        _ProgressLines() if arguments.progress else None,
    )
    serialized = json.dumps(metadata, allow_nan=False)
    if arguments.metadata is not None:
        arguments.metadata.write_text(serialized)
    if not arguments.progress:  # Stdout carries only progress records when requested.
        print(serialized)
