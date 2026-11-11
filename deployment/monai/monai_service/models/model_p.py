"""ModelP polyline schema, workflow and GPU worker.

Callers supply ordered polylines in the submitted CT's ZYX voxel grid; vertices
outside it are rejected as invalid parameters. The model artifact is a bundle
directory: ``manifest.json`` and its three hash-bound graphs. Dawn and CUDA encode
the CT context once per request and run every patch in ray chunks on one device.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

from label_inference.control import current_progress
from model_p_inference.constants import RAY_CHUNK_SIZE, TILE_CORE
from pydantic import PositiveInt
from pydantic_settings import SettingsConfigDict
from ray_patch_inference.schemas import RayPatchParameters

from monai_service.contracts import (
    InferenceRequest,
    InferenceResult,
    Invocation,
    ModelDescriptor,
    ResolvedArtifact,
    TaskDefinition,
)
from monai_service.models.ray_patch import (
    ProgressLines,
    RayPatchSettings,
    report_patch,
    report_result,
    require_polylines_inside,
    worker_invocation,
    worker_parser,
    worker_result,
)


class ModelPSettings(RayPatchSettings):
    """Server-owned backend, assets, queue policy and session sizes for the selected worker."""

    model_config = SettingsConfigDict(
        env_prefix="MONAI_SERVICE_MODEL_P_", frozen=True, extra="forbid"
    )
    ray_chunk_size: PositiveInt = RAY_CHUNK_SIZE
    tile_core: PositiveInt = TILE_CORE


@dataclass(frozen=True)
class ModelPWorkflow:
    settings: ModelPSettings = field(default_factory=ModelPSettings)
    descriptor = ModelDescriptor(
        title="ModelP",
        description="ModelP vessel segmentation from CT and ordered voxel polylines.",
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
        require_polylines_inside(request, "ModelP")
        invocation = worker_invocation(request, artifact, workspace, self.settings)
        sizes = ("--ray-chunk-size", str(self.settings.ray_chunk_size))
        sizes += ("--tile-core", str(self.settings.tile_core))
        return replace(invocation, arguments=(*invocation.arguments, *sizes))

    def read_result(
        self, request: InferenceRequest[RayPatchParameters], workspace: Path
    ) -> InferenceResult:
        return worker_result(workspace)

    def infer(
        self,
        request: InferenceRequest[RayPatchParameters],
        artifact: ResolvedArtifact,
        workspace: Path,
    ) -> InferenceResult:
        from model_p_inference.runtime import ModelPExecution, predict_model_p

        require_polylines_inside(request, "ModelP")
        sink = current_progress.get()
        observer = None if sink is None else partial(report_patch, sink)
        output = workspace / "mask.nii.gz"
        metadata = predict_model_p(
            request.image,
            artifact.path,
            output,
            request.parameters,
            ModelPExecution(
                self.settings.execution(observer),
                self.settings.ray_chunk_size,
                self.settings.tile_core,
            ),
        )
        return InferenceResult(output, {**metadata, "test_only": False})


def build_workflow() -> ModelPWorkflow:
    return ModelPWorkflow(settings=ModelPSettings())


TASK = TaskDefinition(
    identifier="model_p",
    key="MODEL_P",
    workflow_factory=build_workflow,
    parse_parameters=RayPatchParameters.model_validate,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = worker_parser(__doc__)
    parser.add_argument("--ray-chunk-size", required=True, type=int)
    parser.add_argument("--tile-core", required=True, type=int)
    arguments = parser.parse_args()
    settings = ModelPSettings(
        backend=arguments.backend,
        assets=arguments.assets,
        queue_depth=arguments.queue_depth,
        ray_chunk_size=arguments.ray_chunk_size,
        tile_core=arguments.tile_core,
    )
    parameters = RayPatchParameters.model_validate_json(arguments.parameters.read_bytes())
    from model_p_inference.runtime import ModelPExecution, predict_model_p

    metadata = predict_model_p(
        arguments.input,
        arguments.model,
        arguments.output,
        parameters,
        ModelPExecution(
            settings.execution(ProgressLines() if arguments.progress else None),
            settings.ray_chunk_size,
            settings.tile_core,
        ),
    )
    report_result(arguments, metadata)


if __name__ == "__main__":
    main()
