"""ARG ONNX task, native-plans policy, workflow and worker CLI.

The shared image pipeline preserves the inspected fine-tuning plans. The graph
is exported separately; serving does not load checkpoints or training code.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import Field, StrictStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from monai_service.contracts import ModelDescriptor, TaskDefinition
from monai_service.models.image import ImagePolicy, ImageWorkflow, run_worker
from monai_service.schemas.base import NoParameters


class ArgPolicy(ImagePolicy):
    """Worker policy, independent of process launch and artifact lookup."""

    model_file: Annotated[StrictStr, Field(min_length=1)] = "model.onnx"

    @field_validator("model_file")
    @classmethod
    def model_is_filename(cls, value: str) -> str:
        if (
            value in {".", ".."}
            or PurePosixPath(value).name != value
            or "\\" in value
            or "\0" in value
            or not value.endswith(".onnx")
        ):
            raise ValueError("model_file must be an ONNX filename inside the model directory")
        return value


class ArgSettings(BaseSettings, ArgPolicy):
    """Server-selected policy read from the ARG environment prefix."""

    model_config = SettingsConfigDict(env_prefix="MONAI_SERVICE_ARG_", frozen=True, extra="forbid")


def _validate_dataset(path: Path) -> None:
    """The exported graph serves only a single-channel binary segmentation."""
    dataset = json.loads(path.read_text())
    if (
        not isinstance(dataset, dict)
        or not isinstance(dataset.get("channel_names"), dict)
        or set(dataset["channel_names"]) != {"0"}
        or not isinstance(dataset.get("labels"), dict)
        or set(dataset["labels"].values()) != {0, 1}
    ):
        raise ValueError("ARG dataset requires one input channel and binary labels")


def predict_arg(
    input_path: Path, model_path: Path, output_path: Path, policy: ArgPolicy
) -> dict[str, object]:
    """Run the shared ONNX pipeline with one immutable artifact directory."""
    from arg_inference.plans import load_plan
    from arg_inference.runtime import predict_file

    _validate_dataset(model_path / "dataset.json")
    plan = load_plan(model_path / "plans.json")
    result = predict_file(
        input_path,
        output_path,
        model_path / policy.model_file,
        plan,
        device=policy.device,
    )
    return {
        **result,
        "worker": "arg",
        "preprocessing": "native-plans",
        "orientation": "LPS",
        "model_file": policy.model_file,
    }


DESCRIPTOR = ModelDescriptor(
    title="ARG stage 1",
    description="ARG binary vessel segmentation using ONNX and native nnU-Net plans.",
    labels={"background": 0, "vessel": 1},
    dimension=3,
    input_profile="image",
)


class ArgWorkflow(ImageWorkflow[ArgPolicy]):
    def __init__(self, policy: ArgPolicy = ArgPolicy()) -> None:
        super().__init__(policy, DESCRIPTOR, predict_arg)


def build_workflow() -> ArgWorkflow:
    return ArgWorkflow(policy=ArgSettings())


TASK = TaskDefinition(
    identifier="arg_vessel",
    key="ARG",
    module=__name__,
    workflow_factory=build_workflow,
    parse_parameters=NoParameters.model_validate,
)


def main() -> None:
    run_worker(ArgPolicy, predict_arg, __doc__)


if __name__ == "__main__":
    main()
