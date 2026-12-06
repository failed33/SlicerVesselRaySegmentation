"""Direct and isolated execution for CT-to-labelmap tasks."""

from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path

from nnunet_onnx import Device

from monai_service.contracts import (
    InferenceRequest,
    InferenceResult,
    Invocation,
    ModelDescriptor,
    ProgressReport,
    ResolvedArtifact,
)
from monai_service.schemas.base import FrozenParameters, NoParameters
from monai_service.worker_io import (
    prepare_model_worker,
    read_worker_result,
    worker_parser,
    worker_policy,
    write_worker_metadata,
)


class ImagePolicy(FrozenParameters):
    device: Device = "auto"


type Predict[P: ImagePolicy] = Callable[[Path, Path, Path, P], dict[str, object]]


@dataclass(frozen=True)
class ImageWorkflow[P: ImagePolicy]:
    policy: P
    descriptor: ModelDescriptor
    predict: Predict[P]
    files: tuple[str, ...] = ()
    read_result = staticmethod(read_worker_result)

    def prepare(
        self,
        request: InferenceRequest[NoParameters],
        artifact: ResolvedArtifact,
        workspace: Path,
        report_progress: bool,
    ) -> Invocation:
        return prepare_model_worker(
            request.image, artifact.path, workspace, self.policy, files=self.files
        )

    def infer(
        self,
        request: InferenceRequest[NoParameters],
        artifact: ResolvedArtifact,
        workspace: Path,
        progress: ProgressReport | None,
    ) -> InferenceResult:
        output = workspace / "mask.nii.gz"
        return InferenceResult(
            output, self.predict(request.image, artifact.path, output, self.policy)
        )


def run_worker[P: ImagePolicy](
    policy: type[P], predict: Predict[P], description: str | None, *, optional: Collection[str] = ()
) -> None:
    args = worker_parser(policy, description, optional=optional).parse_args()
    metadata = predict(args.input, args.model, args.output, worker_policy(policy, args))
    write_worker_metadata(args.metadata, metadata, echo=True)
