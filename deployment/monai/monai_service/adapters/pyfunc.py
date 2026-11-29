"""MLflow's in-process adapter for the existing file-based inference workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from monai_service.contracts import (
    ArtifactIdentity,
    InferenceRequest,
    ResolvedArtifact,
    TaskDefinition,
)

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class ServingModel:
    task: TaskDefinition
    bundle: Path

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        import pandas as pd

        workflow = self.task.workflow_factory()
        artifact = ResolvedArtifact(
            ArtifactIdentity(self.task.identifier, "", self.bundle.as_uri()), self.bundle
        )
        masks = []
        for case in data.to_dict(orient="records"):
            with TemporaryDirectory(prefix="vessel-pyfunc-") as directory:
                workspace = Path(directory)
                image = workspace / "image.nii.gz"
                image.write_bytes(case.pop("image"))
                if pd.isna(case.get("overlap")):
                    case.pop("overlap", None)
                request = InferenceRequest(image, self.task.parse_parameters(case))
                result = workflow.infer(request, artifact, workspace, None)
                masks.append(result.path.read_bytes())
        return pd.DataFrame({"mask": masks}, index=data.index)


def _load_pyfunc(data_path: str, model_config: dict[str, str]) -> ServingModel:
    from monai_service.models import arg, model_o, model_p

    tasks = {"arg": arg.TASK, "model_o": model_o.TASK, "model_p": model_p.TASK}
    return ServingModel(tasks[model_config["task"]], Path(data_path).resolve())
