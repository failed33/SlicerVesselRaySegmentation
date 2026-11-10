"""ModelO polyline schema, workflow and GPU worker.

Callers supply ordered polylines in the submitted CT's ZYX voxel grid; vertices
outside it are rejected as invalid parameters. Shared preparation generates
fixed-point rays and selects patches. Dawn and CUDA generate
the seven ONNX inputs and consume logits on their shared device queue.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from label_inference.control import ProgressSink, check_cancelled, current_progress
from pydantic import BeforeValidator, TypeAdapter, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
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
    TaskDefinition,
)
from monai_service.worker_io import (
    prepare_worker_files,
    read_worker_result,
)


class ModelOSettings(BaseSettings):
    """Server-owned backend, assets and queue policy for the selected worker."""

    model_config = SettingsConfigDict(
        env_prefix="MONAI_SERVICE_MODEL_O_", frozen=True, extra="forbid"
    )
    backend: Literal["dawn", "cuda"] = "dawn"
    assets: Path | None = None
    queue_depth: Annotated[Literal[1, 2, 4], BeforeValidator(TypeAdapter(int).validate_python)] = 1

    @model_validator(mode="after")
    def native_assets_are_explicit(self):
        if self.backend == "dawn" and self.assets is None:
            raise ValueError("ModelO Dawn backend requires native assets")
        return self


def _require_polylines_inside(request: InferenceRequest[RayPatchParameters]) -> None:
    """Reject vertices outside the submitted CT before any worker starts."""
    import SimpleITK as sitk
    from ray_patch_inference.preparation import PolylineOutsideVolume, require_polylines_inside

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(request.image))
    reader.ReadImageInformation()
    if reader.GetDimension() != 3:
        raise InvalidRequest("ModelO input must be a 3D CT")
    width, height, depth = reader.GetSize()
    try:
        require_polylines_inside(request.parameters.polylines_zyx, (depth, height, width))
    except PolylineOutsideVolume as error:
        raise InvalidRequest(str(error)) from error


def _report_patch(sink: ProgressSink, progress: PatchProgress) -> None:
    check_cancelled()  # Direct execution stops at patch boundaries.
    sink.publish(progress.completed, progress.total)


@dataclass(frozen=True)
class ModelOWorkflow:
    settings: ModelOSettings = field(default_factory=ModelOSettings)
    descriptor = ModelDescriptor(
        title="ModelO",
        description="ModelO vessel segmentation from CT and ordered voxel polylines.",
        labels={"background": 0, "vessel": 1},
        dimension=3,
        input_profile="polylines",
        progress=True,
        cancellable=True,
    )

    def prepare(
        self,
        request: InferenceRequest[RayPatchParameters],
        artifact: ResolvedArtifact,
        workspace: Path,
    ) -> Invocation:
        _require_polylines_inside(request)
        invocation = prepare_worker_files(request.image, workspace)
        parameters_path = workspace / "parameters.json"
        parameters_path.write_text(request.parameters.model_dump_json())
        return Invocation(
            arguments=(
                *invocation.arguments,
                "--model",
                FileArgument("model"),
                "--backend",
                self.settings.backend,
                *(("--assets", FileArgument("assets")) if self.settings.assets else ()),
                "--parameters",
                FileArgument("parameters"),
                "--queue-depth",
                str(self.settings.queue_depth),
                *(("--progress",) if current_progress.get() is not None else ()),
            ),
            bindings=(
                *invocation.bindings,
                FileBinding("model", artifact.path),
                *((FileBinding("assets", self.settings.assets),) if self.settings.assets else ()),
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
        from model_o_inference.runtime import ModelOExecution, predict_model_o

        _require_polylines_inside(request)
        sink = current_progress.get()
        observer = None if sink is None else partial(_report_patch, sink)
        output = workspace / "mask.nii.gz"
        metadata = predict_model_o(
            request.image,
            artifact.path,
            output,
            request.parameters,
            ModelOExecution(
                assets=self.settings.assets,
                backend=self.settings.backend,
                queue_depth=self.settings.queue_depth,
                observer=observer,
            ),
        )
        return InferenceResult(output, {**metadata, "test_only": False})


def build_workflow() -> ModelOWorkflow:
    return ModelOWorkflow(settings=ModelOSettings())


TASK = TaskDefinition(
    identifier="model_o",
    key="MODEL_O",
    workflow_factory=build_workflow,
    parse_parameters=RayPatchParameters.model_validate,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--backend", choices=("dawn", "cuda"), default="dawn")
    parser.add_argument("--parameters", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--queue-depth", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--progress", action="store_true")
    arguments = parser.parse_args()
    parameters = RayPatchParameters.model_validate_json(arguments.parameters.read_bytes())
    from model_o_inference.runtime import ModelOExecution, predict_model_o

    observer: ProgressObserver | None = None
    if arguments.progress:
        import jsonlines

        writer = jsonlines.Writer(sys.stdout)

        def write_progress(progress: PatchProgress) -> None:
            writer.write(asdict(progress))
            sys.stdout.flush()

        observer = write_progress
    metadata = predict_model_o(
        arguments.input,
        arguments.model,
        arguments.output,
        parameters,
        ModelOExecution(
            assets=arguments.assets,
            backend=arguments.backend,
            queue_depth=arguments.queue_depth,
            observer=observer,
        ),
    )
    serialized = json.dumps(metadata, allow_nan=False)
    if arguments.metadata is not None:
        arguments.metadata.write_text(serialized)
    if not arguments.progress:
        print(serialized)


if __name__ == "__main__":
    main()
