"""ModelP task and GPU worker.

Callers supply ordered polylines in the submitted CT's ZYX voxel grid; vertices
outside it are rejected as invalid parameters. The model artifact is a bundle
directory: ``manifest.json`` and its three hash-bound graphs. Dawn and CUDA encode
the CT context once per request and run every patch in ray chunks on one device.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from model_p_inference.constants import RAY_CHUNK_SIZE, TILE_CORE
from pydantic import PositiveInt
from pydantic_settings import SettingsConfigDict
from ray_patch_inference.progress import ProgressObserver
from ray_patch_inference.schemas import RayPatchParameters

from monai_service.contracts import ModelDescriptor, TaskDefinition
from monai_service.models.ray_patch import RayPatchSettings, RayPatchWorkflow, run_worker


class ModelPSettings(RayPatchSettings):
    """Ray-patch policy plus the sizes of ModelP's static sessions."""

    model_config = SettingsConfigDict(
        env_prefix="MONAI_SERVICE_MODEL_P_", frozen=True, extra="forbid"
    )
    ray_chunk_size: PositiveInt = RAY_CHUNK_SIZE
    tile_core: PositiveInt = TILE_CORE

    def worker_arguments(self) -> tuple[str, ...]:
        sizes = ("--ray-chunk-size", str(self.ray_chunk_size), "--tile-core", str(self.tile_core))
        return (*super().worker_arguments(), *sizes)

    @classmethod
    def add_worker_arguments(cls, parser: argparse.ArgumentParser) -> None:
        super().add_worker_arguments(parser)
        parser.add_argument("--ray-chunk-size", required=True, type=int)
        parser.add_argument("--tile-core", required=True, type=int)


DESCRIPTOR = ModelDescriptor(
    title="ModelP",
    description="ModelP vessel segmentation from CT and ordered voxel polylines.",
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
    settings: ModelPSettings,
    observer: ProgressObserver | None,
) -> dict[str, object]:
    from model_p_inference.runtime import ModelPExecution, predict_model_p

    execution = ModelPExecution(
        settings.execution(observer), settings.ray_chunk_size, settings.tile_core
    )
    return predict_model_p(input_path, model_path, output_path, parameters, execution)


def build_workflow() -> RayPatchWorkflow[ModelPSettings]:
    return RayPatchWorkflow(DESCRIPTOR, ModelPSettings(), predict)


TASK = TaskDefinition(
    identifier="model_p",
    key="MODEL_P",
    workflow_factory=build_workflow,
    parse_parameters=RayPatchParameters.model_validate,
)


def main() -> None:
    run_worker(ModelPSettings, predict, __doc__)


if __name__ == "__main__":
    main()
