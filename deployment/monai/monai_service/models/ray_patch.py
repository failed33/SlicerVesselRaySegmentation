"""Polyline checks, patch progress and worker I/O shared by the ray-patch tasks.

The ModelO and ModelP tasks import this module; neither imports the other.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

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


def require_polylines_inside(request: InferenceRequest[RayPatchParameters], model: str) -> None:
    """Reject vertices outside the submitted CT before any worker starts."""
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


def report_patch(sink: ProgressSink, progress: PatchProgress) -> None:
    check_cancelled()  # Direct execution stops at patch boundaries.
    sink.publish(progress.completed, progress.total)


def worker_invocation(
    request: InferenceRequest[RayPatchParameters],
    artifact: ResolvedArtifact,
    workspace: Path,
    settings: RayPatchSettings,
) -> Invocation:
    """Stage the polylines and bind the CT, model artifact and native assets."""
    invocation = prepare_worker_files(request.image, workspace)
    parameters_path = workspace / "parameters.json"
    parameters_path.write_text(request.parameters.model_dump_json())
    return Invocation(
        arguments=(
            *invocation.arguments,
            "--model",
            FileArgument("model"),
            "--backend",
            settings.backend,
            *(("--assets", FileArgument("assets")) if settings.assets else ()),
            "--parameters",
            FileArgument("parameters"),
            "--queue-depth",
            str(settings.queue_depth),
            *(("--progress",) if current_progress.get() is not None else ()),
        ),
        bindings=(
            *invocation.bindings,
            FileBinding("model", artifact.path),
            *((FileBinding("assets", settings.assets),) if settings.assets else ()),
            FileBinding("parameters", parameters_path),
        ),
    )


def worker_result(workspace: Path) -> InferenceResult:
    result = read_worker_result(workspace)
    return InferenceResult(result.path, {**result.metadata, "test_only": False})


def worker_parser(description: str | None) -> argparse.ArgumentParser:
    """Parse the arguments that a ray-patch workflow's invocation passes."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--backend", choices=("dawn", "cuda"), default="dawn")
    parser.add_argument("--parameters", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--queue-depth", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--progress", action="store_true")
    return parser


class ProgressLines:
    """Write each patch progress record as one JSON line on stdout."""

    def __init__(self) -> None:
        import jsonlines

        self._writer = jsonlines.Writer(sys.stdout)

    def __call__(self, progress: PatchProgress) -> None:
        self._writer.write(asdict(progress))
        sys.stdout.flush()


def report_result(arguments: argparse.Namespace, metadata: dict[str, object]) -> None:
    """Write result metadata to its file; print it unless stdout carries progress."""
    serialized = json.dumps(metadata, allow_nan=False)
    if arguments.metadata is not None:
        arguments.metadata.write_text(serialized)
    if not arguments.progress:
        print(serialized)
