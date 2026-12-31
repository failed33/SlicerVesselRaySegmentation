"""ModelO task and worker.

Callers supply ordered polylines in the submitted CT's ZYX voxel grid; vertices
outside it are rejected as invalid parameters. Shared preparation generates
fixed-point rays and selects patches. Dawn and CUDA generate the seven ONNX inputs
and consume logits on their shared device queue; the CPU computes the inputs'
NumPy specification and runs ONNX Runtime's CPU provider.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import SettingsConfigDict
from ray_patch_inference.progress import ProgressObserver
from ray_patch_inference.schemas import RayPatchParameters

from monai_service.contracts import ModelDescriptor, TaskDefinition
from monai_service.models.ray_patch import RayPatchSettings, RayPatchWorkflow, run_worker


class ModelOSettings(RayPatchSettings):
    model_config = SettingsConfigDict(
        env_prefix="MONAI_SERVICE_MODEL_O_", frozen=True, extra="forbid"
    )


DESCRIPTOR = ModelDescriptor(
    title="ModelO",
    description="ModelO vessel segmentation from CT and ordered voxel polylines.",
    labels={"background": 0, "vessel": 1},
    dimension=3,
    input_profile="polylines",
    progress=True,
    cancellable=True,
)


def predict(
    input_path: Path,
    model_path: Path,
    output_path: Path,
    parameters: RayPatchParameters,
    settings: ModelOSettings,
    observer: ProgressObserver | None,
) -> dict[str, object]:
    from model_o_inference.runtime import predict_model_o

    return predict_model_o(
        input_path, model_path, output_path, parameters, settings.execution(observer)
    )


def build_workflow() -> RayPatchWorkflow[ModelOSettings]:
    return RayPatchWorkflow(DESCRIPTOR, ModelOSettings(), predict)


TASK = TaskDefinition(
    identifier="model_o",
    key="MODEL_O",
    module=__name__,
    workflow_factory=build_workflow,
    parse_parameters=RayPatchParameters.model_validate,
)


def main() -> None:
    run_worker(ModelOSettings, predict, __doc__)


if __name__ == "__main__":
    main()
