"""TA36 named vessel ensemble task and process worker."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from ta36_inference import LABELS

from monai_service.contracts import (
    InferenceRequest,
    InferenceResult,
    Invocation,
    ModelDescriptor,
    ProgressReport,
    ResolvedArtifact,
    TaskDefinition,
)
from monai_service.schemas.base import FrozenParameters, NoParameters
from monai_service.worker_io import (
    prepare_model_worker,
    read_worker_result,
    worker_parser,
    worker_policy,
    write_worker_metadata,
)


class Ta36Policy(FrozenParameters):
    """Worker policy, independent of process launch and artifact lookup."""

    device: Literal["auto", "cpu", "gpu", "npu"] = "auto"


class Ta36Settings(BaseSettings, Ta36Policy):
    """Server-selected policy read from the TA36 environment prefix."""

    model_config = SettingsConfigDict(env_prefix="MONAI_SERVICE_TA36_", frozen=True, extra="forbid")


@dataclass(frozen=True)
class Ta36Workflow:
    policy: Ta36Policy = field(default_factory=Ta36Policy)
    descriptor = ModelDescriptor(
        title="TA36 named vessels",
        description="TA36 three-model ensemble for 36 named cerebral artery segments.",
        labels=LABELS,
        dimension=3,
        input_profile="image",
    )
    read_result = staticmethod(read_worker_result)

    def prepare(
        self,
        request: InferenceRequest[NoParameters],
        artifact: ResolvedArtifact,
        workspace: Path,
        report_progress: bool,
    ) -> Invocation:
        """Bind the CT and model; the TA36 worker reports no progress."""
        return prepare_model_worker(request.image, artifact.path, workspace, self.policy)

    def infer(
        self,
        request: InferenceRequest[NoParameters],
        artifact: ResolvedArtifact,
        workspace: Path,
        progress: ProgressReport | None,
    ) -> InferenceResult:
        """Run TA36 in this process; it reports no progress."""
        output = workspace / "mask.nii.gz"
        metadata = predict_ta36(request.image, artifact.path, output, self.policy)
        return InferenceResult(output, metadata)


def build_workflow() -> Ta36Workflow:
    return Ta36Workflow(policy=Ta36Settings())


TASK = TaskDefinition(
    identifier="ta36",
    key="TA36",
    workflow_factory=build_workflow,
    parse_parameters=NoParameters.model_validate,
)


def predict_ta36(input_path: Path, model_path: Path, output_path: Path, policy: Ta36Policy) -> dict:
    from ta36_inference.runtime import predict_file

    return predict_file(input_path, model_path, output_path, policy.device)


def main() -> None:
    parser = worker_parser(Ta36Policy, __doc__)
    parser.add_argument("--model", required=True, type=Path)
    arguments = parser.parse_args()
    metadata = predict_ta36(
        arguments.input, arguments.model, arguments.output, worker_policy(Ta36Policy, arguments)
    )
    write_worker_metadata(arguments.metadata, metadata, echo=True)


if __name__ == "__main__":
    main()
