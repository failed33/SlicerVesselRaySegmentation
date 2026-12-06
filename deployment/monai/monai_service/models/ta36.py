"""TA36 named vessel ensemble task and process worker."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from ta36_inference import LABELS

from monai_service.contracts import ModelDescriptor, TaskDefinition
from monai_service.models.image import ImagePolicy, ImageWorkflow, run_worker
from monai_service.schemas.base import NoParameters


class Ta36Settings(BaseSettings, ImagePolicy):
    """Server-selected policy read from the TA36 environment prefix."""

    model_config = SettingsConfigDict(env_prefix="MONAI_SERVICE_TA36_", frozen=True, extra="forbid")


def predict_ta36(
    input_path: Path, model_path: Path, output_path: Path, policy: ImagePolicy
) -> dict:
    from ta36_inference.runtime import predict_file

    return predict_file(input_path, model_path, output_path, policy.device)


DESCRIPTOR = ModelDescriptor(
    title="TA36 named vessels",
    description="TA36 three-model ensemble for 36 named cerebral artery segments.",
    labels=LABELS,
    dimension=3,
    input_profile="image",
)


class Ta36Workflow(ImageWorkflow[ImagePolicy]):
    def __init__(self, policy: ImagePolicy = ImagePolicy()) -> None:
        super().__init__(policy, DESCRIPTOR, predict_ta36)


def build_workflow() -> Ta36Workflow:
    return Ta36Workflow(policy=Ta36Settings())


TASK = TaskDefinition(
    identifier="ta36",
    key="TA36",
    workflow_factory=build_workflow,
    parse_parameters=NoParameters.model_validate,
)


def main() -> None:
    run_worker(ImagePolicy, predict_ta36, __doc__)


if __name__ == "__main__":
    main()
